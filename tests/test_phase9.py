"""Phase 9 : dette publique et solde budgétaire."""

import numpy as np
import pandas as pd
import pytest

from simulateur.config import PAYS_AFRIQUE
from simulateur.modele import demo, dette, donnees, evaluation, validation
from simulateur.modele.exogenes import Contexte
from simulateur.modele.preparation import ajuster
from simulateur.prevision import projeter

PAYS_TEST = PAYS_AFRIQUE[:15]


@pytest.fixture(scope="module")
def jeu(tmp_path_factory):
    dossier = demo.ecrire(tmp_path_factory.mktemp("demo9"), pays=PAYS_TEST)
    panel = donnees.charger_panel(dossier)
    contexte = Contexte.construire(dossier)
    return dossier, panel, contexte, ajuster(panel, contexte=contexte)


def test_finances_chargees_du_fmi(jeu):
    dossier, panel, contexte, _ = jeu
    f = dette.charger_finances(dossier)
    assert list(f.columns) == ["dette", "solde_budgetaire"]
    assert set(f.index.get_level_values("iso3")) == set(PAYS_TEST)
    assert "dette" not in panel.columns  # la dette reste hors du VAR
    assert contexte.restreindre(2010).finances.index.get_level_values("annee").max() == 2010


def test_equation_budgetaire_retrouve_les_pentes_plantees(jeu):
    m = jeu[3].dette
    inertie, croissance, dette_passee, crise = m.pentes
    attendu = demo.PENTES_SOLDE
    assert inertie == pytest.approx(attendu[0], abs=0.1)
    assert croissance == pytest.approx(attendu[1], abs=0.1)
    assert dette_passee == pytest.approx(attendu[2], abs=0.02)
    assert crise == pytest.approx(attendu[3], abs=1.0)


def test_identite_comptable_sans_chocs():
    """Sans chocs, la dette suit exactement d / ((1+g)(1+π)) − solde + ajustement moyen."""
    idx = pd.MultiIndex.from_product([["AAA"], range(2000, 2021)], names=["iso3", "annee"])
    finances = pd.DataFrame({"dette": 50.0, "solde_budgetaire": -3.0}, index=idx)
    m = dette.ModeleDette(
        pentes=np.array([0.0, 0.0, 0.0, 0.0]), constantes={"AAA": -3.0}, constante_commune=-3.0,
        ecart_type_solde={"AAA": 0.0}, ecart_type_solde_commun=0.0, chocs_solde=np.zeros(10),
        ajustement_moyen={"AAA": 1.0}, ajustement_moyen_commun=1.0, ajustement_echelle={"AAA": 0.0},
        ajustement_echelle_commune=0.0, chocs_ajustement=np.zeros(10), finances=finances,
        panel=pd.DataFrame(columns=["croissance", "inflation"]),
    )
    g, pi = np.full((4, 2), 5.0), np.full((4, 2), 10.0)
    t = m.simuler("AAA", 2020, g, pi, None, np.random.default_rng(0))
    d1 = 50 / (1.05 * 1.10) + 3 + 1
    assert t[0, 0, 0] == pytest.approx(d1)
    assert t[0, 1, 0] == pytest.approx(d1 / (1.05 * 1.10) + 3 + 1)
    assert (t[:, :, 1] == -3.0).all()
    # Hyperinflation : la dette fond, sans jamais devenir négative.
    t = m.simuler("AAA", 2020, np.zeros((2, 2)), np.full((2, 2), 5000.0), None, np.random.default_rng(0))
    assert (t[:, :, 0] >= 0).all() and t[0, 1, 0] < 6


def test_depart_comble_un_trou_court_mais_pas_long(jeu):
    m = jeu[3].dette
    iso = PAYS_TEST[0]
    derniere = int(m.finances.loc[iso].dropna().index.max())
    assert m.depart(iso, derniere) == pytest.approx(tuple(m.finances.loc[(iso, derniere)]))
    assert m.depart(iso, derniere + 5) is None
    assert m.depart("XXX", derniere) is None


def test_prevision_contient_dette_et_evenements(jeu):
    _, _, contexte, modele = jeu
    iso = next(p for p, post in modele.pays.items() if post.derniere_annee == 2025)
    resume, probas = projeter(modele, contexte, iso, 3, 2000, None)
    d = resume[resume["variable"] == "dette"]
    assert len(d) == 3 and (d["q05"] <= d["q50"]).all() and (d["q50"] <= d["q95"]).all()
    assert (d["q05"] >= 0).all()
    assert {"Dette publique > 70 % du PIB", "Déficit public > 5 % du PIB, au moins une année"} <= set(probas["evenement"])
    # Une crise politique forcée creuse le déficit attendu.
    from simulateur.modele.exogenes import Scenario
    r_crise, _ = projeter(modele, contexte, iso, 3, 2000, Scenario.depuis_texte([f"crise:{iso}=2026"]))
    mediane = lambda t: t[(t["variable"] == "solde_budgetaire") & (t["annee"] == 2026)]["q50"].item()  # noqa: E731
    assert mediane(r_crise) < mediane(resume) - 0.5


def test_backtest_inclut_la_dette(jeu):
    _, panel, contexte, _ = jeu
    det = validation.backtester(panel, 2018, 2020, horizon=2, nb_trajectoires=500, contexte=contexte)
    x = det[det["variable"] == "dette"]
    assert len(x) > 10
    assert set(x["evenement"]) == {"Dette publique > 70 % du PIB"}
    t = evaluation.tableau_calibration(x, ["variable"])
    assert 0.6 < t["couverture_90"].item() <= 1.0


def test_un_pays_aberrant_ne_gonfle_pas_les_autres(jeu):
    """Une série budgétaire aberrante (±90 points de PIB, comme la Guinée équatoriale dans les
    données réelles) ne doit pas élargir l'incertitude budgétaire des autres pays."""
    _, panel, contexte, modele = jeu
    finances = contexte.finances.copy()
    aberrant = PAYS_TEST[0]
    rng = np.random.default_rng(0)
    lignes = finances.index.get_level_values("iso3") == aberrant
    finances.loc[lignes, "solde_budgetaire"] = rng.normal(0, 90, lignes.sum())
    m = dette.ModeleDette.ajuster(panel, finances, contexte.crises)
    autres = [p for p in PAYS_TEST[1:] if p in modele.dette.ecart_type_solde]
    avant = np.median([modele.dette.ecart_type_solde[p] for p in autres])
    apres = np.median([m.ecart_type_solde[p] for p in autres])
    assert apres == pytest.approx(avant, rel=0.15)
    assert m.ecart_type_solde[aberrant] > 5 * apres  # le pays aberrant garde, lui, sa forte incertitude
