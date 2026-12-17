"""Tests de la phase 6 : 54 pays, UN Comtrade, robustesse et performances."""

import numpy as np
import pandas as pd

from simulateur import collecte, config
from simulateur.ingestion import comtrade
from simulateur.ingestion.coups import COW_VERS_ISO3
from simulateur.modele import demo, donnees, ressources, simulation
from simulateur.modele.bvar import BVARHierarchique
from simulateur.modele.preparation import ajuster

from tests.test_collecte import FausseReponse, FausseSession


def test_54_pays_et_regions():
    assert len(config.PAYS_AFRIQUE) == 54
    tous = [iso for liste in config.REGIONS.values() for iso in liste]
    assert sorted(tous) == config.PAYS_AFRIQUE  # partition exacte, sans doublon
    assert set(config.PAYS_PILOTES) <= set(config.PAYS_AFRIQUE)
    assert set(COW_VERS_ISO3.values()) == set(config.PAYS_AFRIQUE) == set(comtrade.ISO3_VERS_M49)
    assert set(ressources.EXPOSITIONS_INDICATIVES) == set(config.PAYS_AFRIQUE)
    for poids in ressources.EXPOSITIONS_INDICATIVES.values():
        assert set(poids) <= set(ressources.MATIERES) and sum(poids.values()) <= 1.0


# --- UN Comtrade ---------------------------------------------------------------------------


def ligne(cmd, valeur, annee=2023, **autres):
    return {"cmdCode": cmd, "primaryValue": valeur, "refYear": annee, "motCode": 0, "customsCode": "C00",
            "partner2Code": 0} | autres


def test_parts_comtrade():
    lignes = [
        ligne("TOTAL", 1000.0),
        ligne("2603", 500.0), ligne("7403", 100.0),  # cuivre : minerai + cathodes
        ligne("2822", 150.0),  # hydroxyde de cobalt
        ligne("2603", 999.0, motCode=2100),  # ventilation par mode de transport : ignorée
        ligne("0901", 2.0),  # 0,2 % : sous le seuil
    ]
    t = comtrade.parts(lignes, "COD", 2023).set_index("matiere")["part"]
    assert t["cuivre"] == 0.6 and t["cobalt"] == 0.15
    assert "cafe" not in t.index
    assert comtrade.SH_VERS_MATIERE["2709"] == "petrole" and "2710" not in comtrade.SH_VERS_MATIERE


def test_collecte_comtrade_annee_de_repli_et_quota():
    def repondre(params):
        if params["reporterCode"] == 384:  # Côte d'Ivoire : rien en 2024, données en 2023
            if params["period"] == 2024:
                return FausseReponse({"data": [], "error": ""})
            return FausseReponse({"data": [ligne("TOTAL", 100.0), ligne("1801", 40.0)], "error": ""})
        reponse = FausseReponse({}, 403)
        reponse.text = "Quota Exceeded"
        return reponse

    session = FausseSession({"comtradeapi": repondre})
    table, erreurs = comtrade.collecter(session, ["CIV", "GHA", "TGO"], pause=0)
    assert table.to_dict("records") == [
        {"iso3": "CIV", "matiere": "cacao", "part": 0.4, "annee": 2023, "source": "un_comtrade"}
    ]
    assert "quota" in erreurs["GHA"] and "quota" in erreurs["TGO"]  # arrêt net au premier refus
    assert len([a for a in session.appels if a[1]["reporterCode"] == 288]) == 1


def test_collecte_comtrade_complete_le_fichier_existant(tmp_path, monkeypatch):
    propre = tmp_path / "propre"
    propre.mkdir()
    pd.DataFrame([{"iso3": "GHA", "matiere": "or", "part": 0.5, "annee": 2022, "source": "un_comtrade"}]).to_csv(
        propre / "expositions.csv", index=False
    )
    nouvelles = comtrade.parts([ligne("TOTAL", 10.0), ligne("1801", 6.0)], "CIV", 2023)
    monkeypatch.setattr(comtrade, "collecter", lambda session, pays: (nouvelles, {}))
    collecte.executer(["comtrade"], ["CIV"], 2000, 2024, tmp_path, FausseSession({}))
    t = pd.read_csv(propre / "expositions.csv")
    assert set(t["iso3"]) == {"GHA", "CIV"}  # le Ghana, collecté avant, est conservé


def test_comtrade_remplace_la_table_indicative(tmp_path):
    pd.DataFrame(
        [{"iso3": "COD", "matiere": "cuivre", "part": 0.74, "annee": 2024, "source": "un_comtrade"},
         {"iso3": "COD", "matiere": "cobalt", "part": 0.15, "annee": 2024, "source": "un_comtrade"}]
    ).to_csv(tmp_path / "expositions.csv", index=False)
    expo, description = ressources.charger_expositions(tmp_path)
    assert expo["COD"] == {"cuivre": 0.74, "cobalt": 0.15}
    assert expo["NGA"] == ressources.EXPOSITIONS_INDICATIVES["NGA"]
    assert "Comtrade pour 1 pays" in description


# --- Robustesse et performances ------------------------------------------------------------


def test_episode_extreme_ne_deforme_pas_l_estimation_commune():
    rng = np.random.default_rng(4)

    def serie(T, extreme=False):
        y = np.zeros((T + 1, 1))
        for t in range(1, T + 1):
            y[t] = 3 + 0.5 * y[t - 1] + rng.normal(0, 1)
        if extreme:
            y[10:14] += np.array([[50.0], [400.0], [800.0], [300.0]])  # hyperinflation
        return y

    sains = {f"P{i}": serie(40) for i in range(10)}
    base = BVARHierarchique().ajuster({k: (y[1:], y[:-1], None, y[-1], 2000) for k, y in sains.items()})
    avec = dict(sains, EXTREME=serie(40, extreme=True))
    robuste = BVARHierarchique().ajuster({k: (y[1:], y[:-1], None, y[-1], 2000) for k, y in avec.items()})
    assert robuste.nb_obs_ecartees >= 4
    np.testing.assert_allclose(robuste.B_commun, base.B_commun, atol=0.15)
    assert "EXTREME" in robuste.pays  # le pays reste estimé, avec toutes ses données


def test_cache_des_tirages_donne_des_resultats_identiques(tmp_path):
    demo.ecrire(tmp_path, pays=["CIV", "NGA", "MAR", "GHA", "KEN", "SEN"])
    modele = ajuster(donnees.charger_panel(tmp_path))
    a = simulation.simuler(modele, "NGA", 3, 1000, graine=3)
    assert modele.cache_tirages
    b = simulation.simuler(modele, "NGA", 3, 1000, graine=3)
    modele.cache_tirages.clear()
    c = simulation.simuler(modele, "NGA", 3, 1000, graine=3)
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_demo_54_pays():
    tables = demo.generer(annee_debut=2015, annee_fin=2020)
    assert tables["banque_mondiale"]["iso3"].nunique() == 54
    assert demo.profil("CIV") == demo.PROFILS["CIV"]
    assert demo.profil("KEN") == demo.profil("KEN")  # déterministe
