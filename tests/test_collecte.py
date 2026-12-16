"""Tests de la phase 1, sans réseau : les réponses des API sont simulées au format réel."""

from datetime import date

import pandas as pd
import pytest
import requests

from simulateur import collecte, config, qualite
from simulateur.config import Indicateur
from simulateur.ingestion import banque_mondiale, fmi

CROISSANCE = Indicateur("NY.GDP.MKTP.KD.ZG", "Croissance", "macro", "%")
STABILITE = Indicateur("PV.EST", "Stabilité politique", "gouvernance", "score", 3)
CROISSANCE_FMI = Indicateur("NGDP_RPCH", "Croissance", "macro", "%")


class FausseReponse:
    def __init__(self, contenu, statut=200):
        self._contenu, self.status_code = contenu, statut

    def json(self):
        return self._contenu

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FausseSession:
    """Renvoie la réponse associée au premier motif trouvé dans l'URL ; garde la trace des appels."""

    def __init__(self, routes):
        self.routes, self.appels = routes, []

    def get(self, url, params=None, timeout=None):
        self.appels.append((url, dict(params or {})))
        for motif, reponse in self.routes.items():
            if motif in url:
                return reponse(params) if callable(reponse) else reponse
        return FausseReponse({}, 404)


def obs_bm(iso3, annee, valeur):
    return {
        "indicator": {"id": "X", "value": "X"},
        "country": {"id": iso3[:2], "value": iso3},
        "countryiso3code": iso3,
        "date": str(annee),
        "value": valeur,
    }


def page_bm(lignes, page=1, pages=1):
    return FausseReponse([{"page": page, "pages": pages, "per_page": 2, "total": 0}, lignes])


# --- Banque mondiale --------------------------------------------------------------------


def test_bm_pagination_et_normalisation():
    pages = {
        1: page_bm([obs_bm("CIV", 2022, 6.2), obs_bm("CIV", 2021, None)], page=1, pages=2),
        2: page_bm([obs_bm("BFA", 2022, 1.5)], page=2, pages=2),
    }
    session = FausseSession({"NY.GDP.MKTP.KD.ZG": lambda p: pages[p["page"]]})

    table, bruts, erreurs = banque_mondiale.collecter(session, ["CIV", "BFA"], [CROISSANCE], 2020, 2022)

    assert erreurs == {}
    assert len(session.appels) == 2
    assert "country/CIV;BFA/indicator/NY.GDP.MKTP.KD.ZG" in session.appels[0][0]
    assert session.appels[0][1]["date"] == "2020:2022"
    assert len(bruts["NY.GDP.MKTP.KD.ZG"]) == 3
    # La valeur manquante (None) est écartée.
    assert sorted(table["iso3"]) == ["BFA", "CIV"]
    assert table["valeur"].dtype == "float64"
    assert set(table["source"]) == {"banque_mondiale"}


def test_bm_parametre_source_pour_wgi():
    session = FausseSession({"PV.EST": page_bm([obs_bm("COD", 2022, -1.9)])})
    banque_mondiale.collecter(session, ["COD"], [STABILITE], 2020, 2022)
    assert session.appels[0][1]["source"] == 3


def test_bm_message_erreur_api_n_interrompt_pas_la_collecte():
    session = FausseSession(
        {
            "PV.EST": FausseReponse([{"message": [{"id": "120", "value": "Invalid value"}]}]),
            "NY.GDP": page_bm([obs_bm("NGA", 2022, 3.3)]),
        }
    )
    table, _, erreurs = banque_mondiale.collecter(session, ["NGA"], [STABILITE, CROISSANCE], 2020, 2022)
    assert "PV.EST" in erreurs and "Invalid value" in erreurs["PV.EST"]
    assert len(table) == 1


def test_bm_erreur_http():
    session = FausseSession({"NY.GDP": FausseReponse({}, 503)})
    table, _, erreurs = banque_mondiale.collecter(session, ["NGA"], [CROISSANCE], 2020, 2022)
    assert table.empty and "NY.GDP.MKTP.KD.ZG" in erreurs


# --- FMI ---------------------------------------------------------------------------------


REPONSE_FMI = {
    "values": {
        "NGDP_RPCH": {
            "CIV": {"1985": 1.0, "2024": 6.0, "2025": 6.3, "2026": 6.4},
            "ETH": {"2024": 8.1, "2026": None},
        }
    },
    "api": {"version": "1", "output-method": "json"},
}


def test_fmi_normalisation_previsions_et_millesime():
    session = FausseSession({"NGDP_RPCH": FausseReponse(REPONSE_FMI)})
    table, _, erreurs = fmi.collecter(session, ["CIV", "ETH"], [CROISSANCE_FMI], 1990, date(2025, 10, 15))

    assert erreurs == {}
    assert session.appels[0][0].endswith("/NGDP_RPCH/CIV/ETH")
    # 1985 est hors période, la valeur None est écartée.
    assert len(table) == 4
    prev = table.set_index(["iso3", "annee"])["est_prevision"]
    assert not prev[("CIV", 2024)]
    assert prev[("CIV", 2025)] and prev[("CIV", 2026)]
    assert set(table["millesime"]) == {"2025-10-15"}


def test_fmi_reponse_inattendue():
    session = FausseSession({"NGDP_RPCH": FausseReponse({"erreur": "x"})})
    table, _, erreurs = fmi.collecter(session, ["CIV"], [CROISSANCE_FMI], 1990)
    assert table.empty and "NGDP_RPCH" in erreurs


# --- Qualité -----------------------------------------------------------------------------


def test_couverture_inclut_les_series_absentes():
    table = pd.DataFrame(
        {"iso3": ["CIV", "CIV"], "indicateur": ["A", "A"], "annee": [2020, 2021], "valeur": [1.0, 2.0]}
    )
    rapport = qualite.couverture(table, ["CIV", "BFA"], ["A"], 2020, 2023).set_index("iso3")
    assert rapport.loc["CIV", "part_couverte"] == 0.5
    assert rapport.loc["BFA", "nb_annees"] == 0
    assert "BFA / A : 0%" in qualite.resume_texte(rapport.reset_index())


# --- Bout en bout ------------------------------------------------------------------------


def test_execution_complete_ecrit_les_fichiers(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INDICATEURS_BANQUE_MONDIALE", [CROISSANCE])
    monkeypatch.setattr(config, "INDICATEURS_FMI", [CROISSANCE_FMI])
    session = FausseSession(
        {
            "NY.GDP": page_bm([obs_bm("CIV", 2023, 6.5), obs_bm("ETH", 2023, 7.2)]),
            "NGDP_RPCH": FausseReponse(REPONSE_FMI),
        }
    )
    erreurs = collecte.executer(
        ["banque_mondiale", "fmi"], ["CIV", "ETH"], 2020, 2024, tmp_path, session, date(2025, 10, 15)
    )

    assert erreurs == {"banque_mondiale": {}, "fmi": {}}
    propre = tmp_path / "propre"
    assert len(pd.read_parquet(propre / "banque_mondiale.parquet")) == 2
    assert len(pd.read_parquet(propre / "fmi_weo_2025-10-15.parquet")) == 4
    for nom in ["catalogue_indicateurs.csv", "pays_pilotes.csv", "couverture_banque_mondiale.csv", "couverture_fmi.csv"]:
        assert (propre / nom).exists(), nom
    assert (tmp_path / "brut" / "banque_mondiale" / "2025-10-15" / "NY.GDP.MKTP.KD.ZG.json").exists()


@pytest.mark.parametrize("liste", [config.INDICATEURS_BANQUE_MONDIALE, config.INDICATEURS_FMI])
def test_catalogue_sans_doublon(liste):
    codes = [i.code for i in liste]
    assert len(codes) == len(set(codes))
