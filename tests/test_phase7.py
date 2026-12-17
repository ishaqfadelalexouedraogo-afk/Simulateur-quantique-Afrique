"""Phase 7 : chocs communs au continent."""

import numpy as np
import pandas as pd
import pytest

from simulateur.config import PAYS_AFRIQUE
from simulateur.modele import chocs_communs, demo, donnees, evaluation
from simulateur.modele.donnees import NOMS
from simulateur.modele.exogenes import Contexte, Scenario
from simulateur.modele.preparation import ajuster
from simulateur.prevision import agreger_continent, projeter

PAYS_TEST = PAYS_AFRIQUE[:20]


@pytest.fixture(scope="module")
def ajuste(tmp_path_factory):
    dossier = demo.ecrire(tmp_path_factory.mktemp("demo7"), pays=PAYS_TEST)
    panel = donnees.charger_panel(dossier)
    contexte = Contexte.construire(dossier)
    return panel, contexte, ajuster(panel, contexte=contexte)


def _residus_synthetiques(choc_2020=-6.0, nb_pays=12):
    # Graine 1 : avec la graine 0, 2018 présente par hasard un écart de 4,4 écarts-types,
    # que la règle repère à juste titre comme une crise.
    rng = np.random.default_rng(1)
    lignes = []
    for i in range(nb_pays):
        for annee in range(1995, 2025):
            e = rng.normal(0, 1, 3)
            if annee == 2020:
                e[0] += choc_2020
            lignes.append({"iso3": f"P{i:02d}", "annee": annee, **dict(zip(NOMS, e))})
    return pd.DataFrame(lignes).set_index(["iso3", "annee"])


def test_facteur_repere_la_crise_et_exclut_le_pays_lui_meme():
    r = _residus_synthetiques()
    f = chocs_communs.FacteurCommun.estimer(r)
    assert f.annees_crise == [2020]
    assert 0.02 < f.p_crise < 0.1
    # Sans le pays : moyenne des 11 autres, différente de la moyenne des 12.
    attendu = r.drop(index="P00", level="iso3").xs(2020, level="annee")["croissance"].mean()
    assert f.pour_pays("P00", np.array([2020]))[0, 0] == pytest.approx(attendu)
    assert f.historique.loc[2020, "croissance"] != pytest.approx(attendu)
    # Année inconnue : facteur nul.
    assert (f.pour_pays("P00", np.array([1980])) == 0).all()


def test_simulation_du_facteur_et_crise_forcee():
    f = chocs_communs.FacteurCommun.estimer(_residus_synthetiques())
    s = f.simuler(4, 5000, np.random.default_rng(1), annees_forcees=[2027], annee_depart=2025)
    assert s.shape == (5000, 4, 3)
    # 2027 = deuxième année : crise imposée à toutes les trajectoires.
    # Chaque crise est soit une récession, soit une flambée d'inflation.
    assert ((s[:, 1, 0] < -0.2) | (s[:, 1, 1] > 1)).all()
    assert (s[:, 1, 0] < -0.5).mean() > 0.3 and (s[:, 1, 1] > 1).mean() > 0.3
    # Ailleurs, crise rare : la plupart des tirages sont petits.
    assert np.mean(s[:, 0, 0] < -3) < 0.1


def test_modele_retrouve_la_sensibilite_et_les_crises_plantees(ajuste):
    panel, contexte, modele = ajuste
    f = modele.facteur_commun
    assert f is not None and 2020 in f.annees_crise
    # Sensibilité moyenne au facteur de croissance : la démo plante une sensibilité moyenne de 1.
    k = len(NOMS)
    sensibilite = modele.B_commun[1 + k + 2, 0]
    assert 0.6 < sensibilite < 1.4
    assert modele.nb_exogenes == 2 + k


def test_meme_monde_pour_tous_les_pays(ajuste):
    _, contexte, modele = ajuste
    tirages = [
        contexte.simuler(iso, 2025, 3, 500, np.random.default_rng(i), rng_commun=np.random.default_rng(7),
                         facteur=modele.facteur_commun)
        for i, iso in enumerate(PAYS_TEST[:2])
    ]
    # Facteur commun identique ; crises politiques propres à chaque pays.
    np.testing.assert_array_equal(tirages[0][:, :, 2:], tirages[1][:, :, 2:])
    assert tirages[0].shape == (500, 3, 5)


def test_scenario_crise_continentale(ajuste):
    _, contexte, modele = ajuste
    s = Scenario.depuis_texte(["crise_continentale=2026"])
    assert s.crises_continentales == {2026} and not s.est_reference
    iso = next(p for p, post in modele.pays.items() if post.derniere_annee == 2025)
    ref, _ = projeter(modele, contexte, iso, 2, 2000, None)
    crise, _ = projeter(modele, contexte, iso, 2, 2000, s)
    mediane = lambda t: t[(t["variable"] == "croissance") & (t["annee"] == 2026)]["q50"].item()  # noqa: E731
    assert mediane(crise) < mediane(ref) - 1


def test_agregats_continentaux(ajuste):
    _, contexte, modele = ajuste
    traj = {p: projeter(modele, contexte, p, 3, 1000, None, avec_trajectoires=True)[2] for p in modele.pays}
    t = agreger_continent(modele, traj)
    annuel = t[t["annee"].map(lambda a: isinstance(a, (int, np.integer)))]
    assert len(annuel) == 3
    assert (annuel["pays_en_recession_q05"] <= annuel["pays_en_recession_q95"]).all()
    periode = t.iloc[-1]["p_crise_generalisee"]
    assert periode >= annuel["p_crise_generalisee"].max()


def test_agregats_detectent_la_dependance():
    rng = np.random.default_rng(0)
    commun = rng.normal(size=(4000, 1))
    dependants = {f"P{i}": (commun + 0.5 * rng.normal(size=(4000, 1))) < -1.7 for i in range(9)}
    independants = {f"P{i}": rng.normal(size=(4000, 1)) * 1.12 < -1.7 for i in range(9)}
    zeros = {p: np.zeros((4000, 1)) for p in dependants}
    p_dep = chocs_communs.agregats(dependants, zeros, 2026).iloc[0]["p_crise_generalisee"]
    p_ind = chocs_communs.agregats(independants, zeros, 2026).iloc[0]["p_crise_generalisee"]
    assert p_dep > 2 * p_ind


def test_test_par_grappes_moins_severe_pour_une_seule_mauvaise_annee():
    lignes = []
    for annee in range(2006, 2026):
        part = 0.3 if annee == 2020 else 0.935
        n_dans = round(50 * part)
        lignes += [{"origine": annee - 1, "horizon": 1, "dans_90": i < n_dans} for i in range(50)]
    d = pd.DataFrame(lignes)
    couverture, p_grappes = evaluation.tester_couverture_grappes(d["dans_90"], d["origine"] + d["horizon"])
    _, p_binomial = evaluation.tester_couverture(d["dans_90"])
    assert couverture == pytest.approx(d["dans_90"].mean())
    assert p_grappes > p_binomial
    t = evaluation.tableau_calibration(d.assign(variable="croissance", q05=0, q95=1, dans_50=True), ["variable"])
    assert {"p_valeur", "p_valeur_binomiale"} <= set(t.columns)
