"""Tests de la phase 4 : métriques de calibration, recalibration, comparaisons et rapport."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from simulateur.config import PAYS_PILOTES
from simulateur import valider
from simulateur.modele import demo, evaluation


def detail_synthetique(ecart_type_reel: float, n: int = 2000, graine: int = 0) -> pd.DataFrame:
    """Prévisions N(0, 1) alors que la réalité suit N(0, ecart_type_reel)."""
    rng = np.random.default_rng(graine)
    observe = rng.normal(0, ecart_type_reel, n)
    q = stats.norm.ppf([0.05, 0.25, 0.5, 0.75, 0.95])
    return pd.DataFrame(
        {
            "origine": np.repeat(np.arange(2000, 2000 + n // 100), 100)[:n],
            "iso3": "AAA",
            "horizon": 1,
            "variable": "croissance",
            "observe": observe,
            "q05": q[0], "q25": q[1], "mediane": q[2], "q75": q[3], "q95": q[4],
            "pit": stats.norm.cdf(observe),
            "dans_90": (observe >= q[0]) & (observe <= q[4]),
            "dans_50": (observe >= q[1]) & (observe <= q[3]),
            "crps": 0.0, "erreur_mediane": np.abs(observe), "erreur_naif": 1.0, "erreur_moyenne_hist": 1.0,
        }
    )


def test_test_binomial():
    assert evaluation.tester_couverture(pd.Series([True] * 90 + [False] * 10))[1] > 0.5
    couverture, p = evaluation.tester_couverture(pd.Series([True] * 70 + [False] * 30))
    assert couverture == 0.7 and p < 0.05


def test_calibration_parfaite_et_verdicts():
    bien = evaluation.tableau_calibration(detail_synthetique(1.0), ["variable"])
    assert bien["verdict"].item() == "conforme"
    etroit = evaluation.tableau_calibration(detail_synthetique(2.0), ["variable"])
    assert etroit["verdict"].item() == "trop étroit"
    large = evaluation.tableau_calibration(detail_synthetique(0.5), ["variable"])
    assert large["verdict"].item() == "trop large"
    niveaux = evaluation.couverture_par_niveau(detail_synthetique(1.0, n=20_000))
    np.testing.assert_allclose(niveaux["couverture"], niveaux["niveau"], atol=0.02)


def test_histogramme_pit_en_u_si_trop_etroit():
    h = evaluation.histogramme_pit(detail_synthetique(2.0)).set_index("classe")["part"]
    assert h[0] > 0.15 and h[9] > 0.15 and h[5] < 0.1
    assert h.sum() == pytest.approx(1.0)


def test_recalibration_conforme():
    detail = detail_synthetique(2.0, n=4000)
    f = evaluation.facteurs_recalibration(detail)["facteur"].item()
    assert f == pytest.approx(2.0, rel=0.1)  # il faut élargir d'un facteur 2
    test = evaluation.evaluer_recalibration(detail, 2020)
    assert test["couverture_avant"].item() < 0.75
    assert test["couverture_apres"].item() == pytest.approx(0.9, abs=0.03)


def test_appliquer_recalibration():
    traj = np.random.default_rng(0).normal(5, 1, (20_000, 2, 1))
    facteurs = pd.DataFrame({"variable": ["x"], "horizon": [1], "facteur": [2.0]})
    sortie = evaluation.appliquer_recalibration(traj, facteurs, ["x"])
    assert np.median(sortie[:, 0, 0]) == pytest.approx(5, abs=0.05)
    assert sortie[:, 0, 0].std() == pytest.approx(2, rel=0.03)
    assert sortie[:, 1, 0].std() == pytest.approx(2, rel=0.03)  # horizon 2 : facteur du dernier horizon connu


def test_score_brier():
    rng = np.random.default_rng(1)
    p = rng.random(5000)
    d = pd.DataFrame(
        {"evenement": "E", "horizon": 1, "p_evenement": p, "p_climatologie": 0.5, "obs_evenement": rng.random(5000) < p}
    )
    b = evaluation.score_brier(d)
    assert b["competence"].item() > 0.2
    fiab = evaluation.fiabilite(d)
    np.testing.assert_allclose(fiab["frequence"], fiab["probabilite_annoncee"], atol=0.05)


def test_previsions_fmi_historiques_et_comparaison(tmp_path):
    def millesime(date, valeur):
        pd.DataFrame(
            [{"iso3": "CIV", "indicateur": "NGDP_RPCH", "annee": 2021, "valeur": valeur, "source": "fmi_weo",
              "est_prevision": True, "millesime": date}]
        ).to_parquet(tmp_path / f"fmi_weo_{date}.parquet")

    millesime("2020-10-01", 5.0)  # publié l'année précédente : le plus ancien → retenu
    millesime("2021-04-01", 6.0)
    millesime("2022-04-01", 7.0)  # postérieur à l'année cible : jamais utilisé
    fmi = evaluation.charger_previsions_fmi_historiques(tmp_path)
    assert fmi["prevision_fmi"].tolist() == [5.0]

    detail = pd.DataFrame(
        {"origine": [2020], "iso3": ["CIV"], "horizon": [1], "variable": ["croissance"], "observe": [7.0],
         "erreur_mediane": [0.5], "crps": [0.4]}
    )
    comparaison = evaluation.comparer_fmi(detail, fmi)
    assert comparaison["erreur_fmi"].item() == 2.0
    assert comparaison["gain_vs_fmi"].item() == pytest.approx(0.8)


def test_comparer_variantes_sur_les_memes_previsions():
    a = detail_synthetique(1.0, n=300)
    b = detail_synthetique(2.0, n=200)
    t = evaluation.comparer_variantes({"A": a, "B": b})
    assert set(t["nb_previsions"]) == {200}


def test_rapport_complet(tmp_path):
    dossier = tmp_path / "propre"
    demo.ecrire(dossier, pays=list(PAYS_PILOTES))
    sortie = tmp_path / "validation"
    sections = valider.executer(dossier, sortie, depuis=2016, horizon=2, nb_trajectoires=300, est_demo=True)
    assert {"calibration", "precision", "brier", "recalibration_test", "variantes"} <= set(sections)
    assert set(sections["variantes"]["variante"]) == {
        "phase 2 (macro seule)", "phase 3 (avec contexte)", "avec contexte et chocs communs"
    }
    assert {"annees", "annees_sans_chocs_communs"} <= set(sections)
    texte = (sortie / "rapport.md").read_text(encoding="utf-8")
    assert "DONNÉES FICTIVES" in texte and "La promesse « 90 % » est-elle tenue ?" in texte
    for image in ["calibration.png", "pit.png", "couverture_pays.png", "fiabilite.png"]:
        assert (sortie / image).exists() and f"({image})" in texte
    assert (sortie / "facteurs_recalibration.csv").exists()
