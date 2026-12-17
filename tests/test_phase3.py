"""Tests de la phase 3 : ressources, géopolitique, scénarios et chaîne complète."""

import numpy as np
import pandas as pd
import pytest

from simulateur.config import PAYS_PILOTES
from simulateur import collecte, prevision
from simulateur.ingestion import coups
from simulateur.modele import demo, geopolitique, ressources
from simulateur.modele.bvar import AprioriExogenes, BVARHierarchique
from simulateur.modele.exogenes import Contexte, Scenario

from tests.test_collecte import FausseReponse, FausseSession

TEXTE_COUPS = (
    "country\tccode\tyear\tmonth\tday\tcoup\tversion\n"
    "Burkina Faso\t439\t2022\t1\t24\t2\t1\n"
    "Burkina Faso\t439\t2022\t9\t30\t2\t1\n"
    "Burkina Faso\t439\t2015\t9\t16\t1\t1\n"
    "Guinea\t438\t2021\t9\t5\t2\t1\n"
    "Thailand\t800\t2014\t5\t22\t2\t1\n"
)


# --- Coups d'État --------------------------------------------------------------------------


def test_lecture_coups():
    table = coups.lire(TEXTE_COUPS).set_index(["iso3", "annee"])["crise_politique"]
    assert table[("BFA", 2022)] == 1.0  # deux coups réussis la même année → une ligne
    assert table[("BFA", 2015)] == 0.5  # tentative
    assert table[("GIN", 2021)] == 1.0
    assert "THA" not in table.index.get_level_values("iso3")  # hors Afrique
    assert len(coups.COW_VERS_ISO3) == 54


def test_collecte_coups(tmp_path):
    session = FausseSession({"powell_thyne": FausseReponse(None)})
    session.routes["powell_thyne"].text = TEXTE_COUPS
    erreurs = collecte.executer(["coups"], ["BFA"], 2000, 2024, tmp_path, session)
    assert erreurs == {"coups": {}}
    assert len(pd.read_parquet(tmp_path / "propre" / "coups.parquet")) == 3


# --- Ressources ----------------------------------------------------------------------------


def test_indice_termes_echange():
    log_prix = np.log(pd.DataFrame({"cobalt": [100.0, 70.0], "cuivre": [100.0, 110.0]}, index=[2020, 2021]))
    te = ressources.indice_termes_echange(log_prix, {"COD": {"cobalt": 0.25, "cuivre": 0.6}, "MAR": {"phosphate": 0.2}})
    attendu = 100 * (0.25 * np.log(0.7) + 0.6 * np.log(1.1))
    assert te.loc[te["iso3"] == "COD", "termes_echange"].item() == pytest.approx(attendu)
    assert "MAR" not in set(te["iso3"])  # pas de prix du phosphate → pas d'indice


def test_scenario_de_prix_deplace_la_premiere_annee():
    rng = np.random.default_rng(0)
    base = ressources.simuler_indice({"cobalt": 0.25}, None, 2, 50_000, rng)
    choc = ressources.simuler_indice({"cobalt": 0.25}, None, 2, 50_000, np.random.default_rng(0), {"cobalt": -30})
    assert (choc - base)[:, 0].mean() == pytest.approx(100 * 0.25 * np.log(0.7), abs=1e-9)
    assert np.allclose(choc[:, 1], base[:, 1])  # le choc est un saut de niveau : pas d'effet sur Δ l'an 2
    assert abs(base[:, 0].mean()) < 0.2


def test_volatilite_historique_si_assez_de_donnees():
    annees = np.arange(2000, 2021)
    log_prix = pd.DataFrame({"or": np.cumsum(np.tile([0.5, -0.5], 11)[: len(annees)])}, index=annees)
    vols, corr = ressources.parametres_prix(log_prix, ["or", "cobalt"])
    assert vols[0] == pytest.approx(log_prix["or"].diff().std())
    assert vols[1] == ressources.MATIERES["cobalt"].volatilite_defaut
    assert np.all(np.linalg.eigvalsh(corr) > 0)


# --- Géopolitique --------------------------------------------------------------------------


def test_risque_politique_a_priori():
    r = geopolitique.ModeleRisque()
    assert r.probabilite(0.0, 0) == pytest.approx(0.02, abs=0.005)
    assert r.probabilite(-2.0, 0) > r.probabilite(0.0, 0)
    assert r.probabilite(-2.0, 1) > r.probabilite(-2.0, 0)  # piège des coups d'État


def test_risque_politique_apprend_des_donnees():
    idx = pd.MultiIndex.from_product([["A", "B"], range(1996, 2026)], names=["iso3", "annee"])
    stabilite = pd.Series(np.where(idx.get_level_values("iso3") == "A", -2.0, 1.0), index=idx)
    crises = pd.DataFrame({"iso3": "A", "annee": range(1998, 2026, 3), "crise_politique": 1.0})
    table = geopolitique.construire_table(stabilite, crises)
    r = geopolitique.ModeleRisque().ajuster(table)
    assert r.nb_crises == len(crises)
    assert r.probabilite(-2.0, 1) > geopolitique.ModeleRisque().probabilite(-2.0, 1)


def test_construire_table_sans_fuite_du_futur():
    idx = pd.MultiIndex.from_product([["A"], range(1996, 2026)], names=["iso3", "annee"])
    table = geopolitique.construire_table(pd.Series(0.0, index=idx), pd.DataFrame(columns=["iso3", "annee", "crise_politique"]), 2010)
    assert table["annee"].max() == 2010


def test_crise_forcee():
    r = geopolitique.ModeleRisque()
    sortie = r.simuler(0.0, pd.Series(dtype=float), 2025, 3, 1000, np.random.default_rng(0), {2027})
    assert (sortie[:, 1] > 0).all()
    assert (sortie[:, 0] > 0).mean() < 0.1


# --- Scénarios -----------------------------------------------------------------------------


def test_lecture_scenario():
    s = Scenario.depuis_texte(["cobalt=-30", "petrole=+15.5", "crise:cod=2027"])
    assert s.prix == {"cobalt": -30.0, "petrole": 15.5}
    assert s.crises == {"COD": {2027}}
    assert ":" not in s.nom and "=" not in s.nom
    assert Scenario().est_reference
    with pytest.raises(ValueError, match="Matière inconnue"):
        Scenario.depuis_texte(["vibranium=10"])
    with pytest.raises(ValueError, match="illisible"):
        Scenario.depuis_texte(["n'importe quoi"])


# --- VARX ----------------------------------------------------------------------------------


def test_varx_retrouve_les_effets_exogenes():
    rng = np.random.default_rng(5)
    gamma = np.array([[0.1, 0.3], [-3.0, -1.0]])
    entrees = {}
    for p in range(5):
        T = 300
        x = np.column_stack([rng.normal(0, 10, T), (rng.random(T) < 0.1).astype(float)])
        y = np.zeros((T + 1, 2))
        for t in range(1, T + 1):
            y[t] = np.array([3.0, 1.0]) + 0.4 * y[t - 1] + x[t - 1] @ gamma + rng.normal(0, 1, 2)
        entrees[f"P{p}"] = (y[1:], y[:-1], x, y[-1], 2000)
    apriori = AprioriExogenes(np.zeros((2, 2)), np.array([0.05, 1.0]))
    modele = BVARHierarchique(apriori_exogenes=apriori).ajuster(entrees)
    np.testing.assert_allclose(modele.B_commun[3:], gamma, atol=0.15)


def test_sans_donnees_les_effets_restent_a_priori():
    rng = np.random.default_rng(6)
    entrees = {}
    for p in range(3):
        y = rng.normal(0, 1, (40, 2))
        entrees[f"P{p}"] = (y[1:], y[:-1], np.zeros((39, 2)), y[-1], 2000)
    apriori = AprioriExogenes(np.array([[0.05, 0.2], [-2.0, -0.5]]), np.array([0.03, 0.8]))
    modele = BVARHierarchique(apriori_exogenes=apriori).ajuster(entrees)
    np.testing.assert_allclose(modele.B_commun[3:], apriori.moyenne, atol=1e-3)


# --- Contexte et chaîne complète -----------------------------------------------------------


def test_contexte_sans_aucun_fichier(tmp_path):
    ctx = Contexte.construire(tmp_path)
    assert "par défaut" in ctx.sources["prix"] and "a priori" in ctx.sources["crises"]
    exo = ctx.simuler("COD", 2025, 4, 500, np.random.default_rng(0))
    assert exo.shape == (500, 4, 2)
    assert set(np.unique(exo[:, :, 1])) <= {0.0, 0.5, 1.0}
    assert np.allclose(ctx.simuler("XXX", 2025, 2, 10, np.random.default_rng(0))[:, :, 0], 0)


def test_chaine_complete_avec_scenario(tmp_path):
    dossier = tmp_path / "propre"
    demo.ecrire(dossier, pays=list(PAYS_PILOTES))
    resultats = tmp_path / "resultats"
    scenario = Scenario.depuis_texte(["cobalt=-40", "crise:COD=2027"])
    sorties = prevision.executer(
        dossier, resultats, horizon=3, nb_trajectoires=1000, pays=["COD", "MAR"], backtest_depuis=None,
        est_demo=True, scenario=scenario,
    )
    ecarts = sorties[f"scenario_{scenario.nom}_previsions"]
    premiere = ecarts.sort_values("annee").groupby(["iso3", "variable"])["ecart_mediane"].first()
    assert premiere[("COD", "croissance")] < 0
    assert premiere[("MAR", "croissance")] == 0  # le Maroc n'exporte pas de cobalt
    probas = sorties[f"scenario_{scenario.nom}_probabilites"].set_index(["iso3", "annee", "evenement"])
    crise = probas.xs("Crise politique (coup ou tentative)", level="evenement").loc["COD"]
    assert crise.loc[2027, "probabilite_scenario"] == 1.0
    for nom in ["effets_exogenes.csv", "modele_risque_politique.csv", f"graphiques/COD_{scenario.nom}.png"]:
        assert (resultats / nom).exists(), nom
