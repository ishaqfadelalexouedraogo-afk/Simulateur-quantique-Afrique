"""Phase 8 : forme empirique des chocs et recalibration des probabilités d'événements."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from simulateur.modele import evaluation, simulation
from simulateur.modele.bvar import BVARHierarchique


def _panel_asymetrique(nb_pays=20, nb_annees=30, graine=0):
    """Chocs d'inflation (2e variable) asymétriques : rares flambées, jamais de chute équivalente."""
    rng = np.random.default_rng(graine)
    entrees = {}
    for i in range(nb_pays):
        y = np.zeros((nb_annees + 1, 3))
        for t in range(1, nb_annees + 1):
            choc = rng.normal(0, 1, 3)
            choc[1] = rng.exponential(1.0) - 1.0  # asymétrie à droite, moyenne nulle
            y[t] = 0.5 * y[t - 1] + choc
        entrees[f"P{i:02d}"] = (y[1:], y[:-1], None, y[-1], 2000 + nb_annees)
    return entrees


def test_chocs_empiriques_standardises_et_asymetrie_conservee():
    entrees = _panel_asymetrique()
    modele = BVARHierarchique().ajuster(entrees)
    z = modele.chocs_standardises
    assert z is not None and z.shape[1] == 3
    np.testing.assert_allclose(z.std(axis=0), 1.0, atol=1e-9)
    np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=1e-9)
    traj = simulation.simuler(modele, "P00", 1, 20_000, graine=1)
    # La variable 2 est transformée (log-inflation) avant d'être restituée : on mesure l'asymétrie
    # sur les chocs simulés de la croissance (symétrique) et de l'inflation (asymétrique).
    assert stats.skew(traj[:, 0, 1]) > 0.5
    assert abs(stats.skew(traj[:, 0, 0])) < 0.3

    student = BVARHierarchique(forme_chocs="student").ajuster(entrees)
    assert student.chocs_standardises is None
    assert abs(stats.skew(simulation.simuler(student, "P00", 1, 20_000, graine=1)[:, 0, 1])) < 0.3


def test_trop_peu_de_surprises_repli_sur_student():
    entrees = dict(list(_panel_asymetrique(nb_pays=3, nb_annees=10).items()))
    assert BVARHierarchique().ajuster(entrees).chocs_standardises is None


def _probas(trop_sur: bool, n=4000, graine=0):
    rng = np.random.default_rng(graine)
    q = rng.beta(1, 3, n)  # vraie probabilité
    y = rng.random(n) < q
    p = evaluation.appliquer_platt(q, 0.0, 2.0) if trop_sur else q  # trop tranchée si b = 2
    return pd.Series(p), pd.Series(y)


def test_platt_corrige_un_modele_trop_sur_de_lui():
    p, y = _probas(trop_sur=True)
    a, b = evaluation.ajuster_platt(p, y)
    assert 0.4 < b < 0.65  # inverse de 2, tiré vers 1 par l'a priori
    corrigee = evaluation.appliquer_platt(p, a, b)
    assert ((corrigee - y) ** 2).mean() < ((p - y) ** 2).mean()
    assert evaluation.ecart_fiabilite(pd.Series(corrigee), y) < evaluation.ecart_fiabilite(p, y)

    p, y = _probas(trop_sur=False)
    a, b = evaluation.ajuster_platt(p, y)
    assert abs(b - 1) < 0.15 and abs(a) < 0.15


def test_correction_appliquee_seulement_si_utile_hors_echantillon():
    facteurs = pd.DataFrame({
        "variable": ["croissance", "inflation"], "horizon": [1, 1], "nb": [100, 100], "facteur": [1.0, 1.0],
        "evenement": ["Récession (croissance < 0 %)", "Inflation > 10 %"], "proba_a": [0.1, 0.2], "proba_b": [0.6, 0.7],
    })
    test = pd.DataFrame({
        "evenement": ["Récession (croissance < 0 %)", "Inflation > 10 %"], "horizon": [1, 1],
        "brier_avant": [0.15, 0.15], "brier_apres": [0.14, 0.16],
    })
    f = evaluation.filtrer_platt(facteurs, test)
    assert f.loc[0, "proba_b"] == 0.6
    assert f["proba_b"].isna().tolist() == [False, True]


def test_application_aux_probabilites_annuelles_et_de_periode():
    rec = "Récession (croissance < 0 %)"
    brutes = pd.DataFrame({
        "iso3": "CIV", "annee": [2026, 2027, "2026-2027", 2026],
        "evenement": [rec, rec, f"{rec}, au moins une année", "Inflation > 50 % (crise)"],
        "probabilite": [0.02, 0.6, 0.61, 0.3],
    })
    elargies = brutes.assign(probabilite=[0.03, 0.55, 0.58, 0.35])
    facteurs = pd.DataFrame({"variable": ["croissance"] * 2, "horizon": [1, 2], "facteur": [1.0, 1.0],
                             "evenement": [rec, rec], "proba_a": [0.0, 0.0], "proba_b": [0.5, 0.5]})
    out = evaluation.appliquer_recalibration_probabilites(brutes, elargies, facteurs, 2026)
    p = out["probabilite"].tolist()
    assert p[0] > 0.02 and p[1] < 0.6  # moins tranchées
    assert p[2] >= max(p[0], p[1])  # « au moins une année » jamais en dessous d'une année isolée
    assert p[3] == 0.35  # événement non mesuré au backtest : trajectoires élargies
    # Sans correction utile (NaN partout) : probabilités des trajectoires élargies.
    neutre = evaluation.appliquer_recalibration_probabilites(
        brutes, elargies, facteurs.assign(proba_a=np.nan, proba_b=np.nan), 2026
    )
    pd.testing.assert_frame_equal(neutre, elargies)


@pytest.mark.parametrize("colonnes", [["variable", "horizon", "facteur"]])
def test_anciens_fichiers_de_facteurs_toujours_acceptes(colonnes):
    brutes = pd.DataFrame({"iso3": "CIV", "annee": [2026], "evenement": ["Inflation > 10 %"], "probabilite": [0.2]})
    out = evaluation.appliquer_recalibration_probabilites(
        brutes, brutes, pd.DataFrame({"variable": ["inflation"], "horizon": [1], "facteur": [1.1]}), 2026
    )
    assert out["probabilite"].item() == 0.2


def test_resserrement_avec_marge():
    """Des intervalles deux fois trop larges sont resserrés, mais en visant 93 % et non 90 %."""
    from simulateur.modele import evaluation as ev

    rng = np.random.default_rng(3)
    obs = rng.standard_normal(2000)
    detail = pd.DataFrame({
        "variable": "croissance", "horizon": 1, "observe": obs,
        "mediane": 0.0, "q05": -2 * 1.645, "q95": 2 * 1.645,
    })
    f = ev.facteurs_recalibration(detail)["facteur"].iloc[0]
    assert 0.5 < f < 1.0
    couverture = (np.abs(obs) <= f * 2 * 1.645).mean()
    assert couverture == pytest.approx(0.93, abs=0.015)


def test_inflation_bornee():
    from simulateur.modele import donnees

    x = donnees.transformer("inflation", [2.3e8, -80.0, 5.0])
    assert np.allclose(donnees.inverser("inflation", x), [1000.0, -50.0, 5.0])
    assert donnees.inverser("inflation", [1e6])[0] == 1000.0  # pas de débordement numérique


def test_fenetre_glissante(monkeypatch):
    """Seules les 15 dernières années de chaque pays servent à l'estimation."""
    from simulateur.modele import preparation

    index = pd.MultiIndex.from_product([["AAA", "BBB"], range(1980, 2026)], names=["iso3", "annee"])
    panel = pd.DataFrame({"croissance": 3.0, "inflation": 5.0, "compte_courant": -2.0}, index=index)
    panel.loc[("BBB", slice(2021, 2025)), :] = np.nan  # BBB s'arrête en 2020
    monkeypatch.setattr(preparation, "FENETRE_ANNEES", 15)
    entrees, annees = preparation.preparer_avec_annees(panel)
    assert annees["AAA"].min() == 2012 and annees["AAA"].max() == 2025  # paires 2011→2012 … 2024→2025
    assert annees["BBB"].min() == 2007 and entrees["BBB"][4] == 2020
