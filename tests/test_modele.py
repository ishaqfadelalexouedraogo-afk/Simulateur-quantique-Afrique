"""Tests de la phase 2 : transformations, BVAR, simulation, validation et chaîne complète."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from simulateur.config import PAYS_PILOTES
from simulateur import prevision
from simulateur.modele import demo, donnees, simulation, validation
from simulateur.modele.bvar import BVARHierarchique
from simulateur.modele.preparation import ajuster


def test_transformation_inflation_reversible():
    x = np.array([-5.0, 0.0, 3.0, 250.0, 950.0])  # réversible sous la borne de 1 000 %
    np.testing.assert_allclose(donnees.inverser("inflation", donnees.transformer("inflation", x)), x)
    np.testing.assert_array_equal(donnees.transformer("croissance", x), x)


def test_paires_consecutives_ignorent_les_trous():
    serie = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0]}, index=[2000, 2001, 2002, 2003, 2004, 2006])
    Y, Y_prec, annees = donnees.paires_consecutives(serie)
    # 2001←2000 et 2004←2003 seulement : 2002 manque, 2006 ne suit pas 2004.
    np.testing.assert_array_equal(Y.ravel(), [2.0, 5.0])
    np.testing.assert_array_equal(Y_prec.ravel(), [1.0, 4.0])
    np.testing.assert_array_equal(annees, [2001, 2004])


def _simuler_var(c, A, Sigma, T, rng):
    k = len(c)
    y = np.zeros((T + 1, k))
    y[0] = np.linalg.solve(np.eye(k) - A, c)
    L = np.linalg.cholesky(Sigma)
    for t in range(1, T + 1):
        y[t] = c + A @ y[t - 1] + L @ rng.standard_normal(k)
    return y


def test_bvar_retrouve_la_dynamique_sur_des_series_longues():
    rng = np.random.default_rng(1)
    c, A, Sigma = np.array([2.0, 1.0]), np.array([[0.5, 0.1], [0.0, 0.7]]), np.diag([1.0, 0.5])
    entrees = {}
    for p in range(4):
        y = _simuler_var(c, A, Sigma, 400, rng)
        entrees[f"P{p}"] = (y[1:], y[:-1], None, y[-1], 2000)
    modele = BVARHierarchique().ajuster(entrees)
    B = modele.pays["P0"].B_n
    np.testing.assert_allclose(B[1:].T, A, atol=0.12)
    Bs, Sigmas = modele.tirer_parametres("P0", 50, rng)
    assert Bs.shape == (50, 3, 2) and Sigmas.shape == (50, 2, 2)
    assert all(np.max(np.abs(np.linalg.eigvals(b[1:]))) < 1 for b in Bs)


def test_mise_en_commun_rapproche_un_pays_court_de_la_moyenne():
    rng = np.random.default_rng(2)
    c, A, Sigma = np.array([3.0]), np.array([[0.6]]), np.array([[1.0]])
    entrees = {f"L{p}": (y[1:], y[:-1], None, y[-1], 2000) for p in range(5) for y in [_simuler_var(c, A, Sigma, 200, rng)]}
    court = _simuler_var(np.array([3.0]), np.array([[-0.3]]), Sigma, 9, rng)
    entrees["COURT"] = (court[1:], court[:-1], None, court[-1], 2000)
    fort = BVARHierarchique(lambda_lags=0.05).ajuster(entrees).pays["COURT"].B_n[1, 0]
    faible = BVARHierarchique(lambda_lags=5.0).ajuster(entrees).pays["COURT"].B_n[1, 0]
    # Plus la mise en commun est forte, plus le coefficient du pays court se rapproche de 0,6.
    assert abs(fort - 0.6) < abs(faible - 0.6)


def test_crps():
    assert validation.crps_echantillon(np.full(100, 3.0), 5.0) == pytest.approx(2.0)
    # CRPS d'une N(0,1) en 0 : 2φ(0) − 1/√π ≈ 0,2337
    ech = np.random.default_rng(0).standard_normal(200_000)
    attendu = 2 * stats.norm.pdf(0) - 1 / np.sqrt(np.pi)
    assert validation.crps_echantillon(ech, 0.0) == pytest.approx(attendu, abs=0.005)


def test_simulation_formes_quantiles_et_probabilites():
    panel = donnees.charger_panel(_dossier_demo())
    modele = ajuster(panel)
    traj = simulation.simuler(modele, "CIV", horizon=3, nb_trajectoires=2000, graine=0)
    assert traj.shape == (2000, 3, len(donnees.NOMS))
    assert np.isfinite(traj).all()
    assert (traj[:, :, donnees.NOMS.index("inflation")] > -100).all()
    resume = simulation.resumer(traj, "CIV", 2026)
    assert (resume["q05"] <= resume["q25"]).all() and (resume["q75"] <= resume["q95"]).all()
    probas = simulation.probabilites(traj, "CIV", 2026)
    assert probas["probabilite"].between(0, 1).all()


def test_backtest_calibre_sur_donnees_issues_d_un_var():
    """Si les données suivent vraiment un VAR, les intervalles à 90 % doivent couvrir ~90 %."""
    rng = np.random.default_rng(3)
    lignes = []
    for p in range(6):
        y = _simuler_var(np.array([4.0, 2.0, -3.0]), np.diag([0.4, 0.6, 0.5]), np.diag([4.0, 9.0, 2.0]), 45, rng)
        for t, v in enumerate(y[1:]):
            lignes.append({"iso3": f"P{p}", "annee": 1980 + t, **dict(zip(donnees.NOMS, v))})
    panel = pd.DataFrame(lignes).set_index(["iso3", "annee"])
    panel["inflation"] = donnees.inverser("inflation", panel["inflation"])
    resultats = validation.backtester(panel, 2010, horizon=1, nb_trajectoires=1000)
    couverture = resultats["dans_90"].mean()
    assert len(resultats) > 200
    assert 0.83 <= couverture <= 0.97


def _dossier_demo(tmp=None):
    import tempfile
    from pathlib import Path

    dossier = Path(tmp or tempfile.mkdtemp())
    demo.ecrire(dossier, pays=list(PAYS_PILOTES))
    return dossier


def test_charger_panel_priorite_bm_et_repli_fmi(tmp_path):
    pd.DataFrame(
        [{"iso3": "CIV", "indicateur": "NY.GDP.MKTP.KD.ZG", "annee": 2020, "valeur": 2.0, "source": "banque_mondiale"}]
    ).to_parquet(tmp_path / "banque_mondiale.parquet")
    pd.DataFrame(
        [
            {"iso3": "CIV", "indicateur": "NGDP_RPCH", "annee": 2020, "valeur": 9.9, "est_prevision": False},
            {"iso3": "CIV", "indicateur": "NGDP_RPCH", "annee": 2021, "valeur": 7.0, "est_prevision": False},
            {"iso3": "CIV", "indicateur": "NGDP_RPCH", "annee": 2027, "valeur": 6.5, "est_prevision": True},
        ]
    ).assign(source="fmi_weo", millesime="2026-10-01").to_parquet(tmp_path / "fmi_weo_2026-10-01.parquet")

    panel = donnees.charger_panel(tmp_path)
    assert panel.loc[("CIV", 2020), "croissance"] == 2.0  # Banque mondiale prioritaire
    assert panel.loc[("CIV", 2021), "croissance"] == 7.0  # trou comblé par le FMI
    assert ("CIV", 2027) not in panel.index  # les prévisions ne sont pas des observations
    assert donnees.previsions_fmi(tmp_path)["annee"].tolist() == [2027]


def test_charger_panel_sans_donnees(tmp_path):
    with pytest.raises(FileNotFoundError):
        donnees.charger_panel(tmp_path)


def test_chaine_complete(tmp_path):
    dossier = _dossier_demo(tmp_path / "propre")
    resultats = tmp_path / "resultats"
    sorties = prevision.executer(
        dossier, resultats, horizon=3, nb_trajectoires=500, pays=["CIV", "NGA"], backtest_depuis=2020, est_demo=True
    )
    assert set(sorties["previsions"]["iso3"]) == {"CIV", "NGA"}
    for nom in ["previsions.csv", "probabilites.csv", "backtest.csv", "graphiques/CIV.png", "graphiques/NGA.png"]:
        assert (resultats / nom).exists(), nom
