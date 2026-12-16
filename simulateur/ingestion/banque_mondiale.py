"""Collecte des données de la Banque mondiale (API v2).

Documentation : https://datahelpdesk.worldbank.org/knowledgebase/articles/889392
"""

from __future__ import annotations

import pandas as pd
import requests

from simulateur.config import Indicateur

URL_BASE = "https://api.worldbank.org/v2"
TAILLE_PAGE = 20000
COLONNES = ["iso3", "indicateur", "annee", "valeur", "source"]


class ErreurAPI(RuntimeError):
    pass


def _url(pays: list[str], indicateur: Indicateur) -> str:
    return f"{URL_BASE}/country/{';'.join(pays)}/indicator/{indicateur.code}"


def telecharger_indicateur(
    session: requests.Session,
    pays: list[str],
    indicateur: Indicateur,
    annee_debut: int,
    annee_fin: int,
) -> list[dict]:
    """Renvoie les observations brutes de l'API (toutes pages confondues)."""
    params = {
        "format": "json",
        "per_page": TAILLE_PAGE,
        "date": f"{annee_debut}:{annee_fin}",
        "page": 1,
    }
    if indicateur.source_api is not None:
        params["source"] = indicateur.source_api

    observations: list[dict] = []
    while True:
        reponse = session.get(_url(pays, indicateur), params=params, timeout=60)
        reponse.raise_for_status()
        contenu = reponse.json()
        # En cas d'erreur, l'API renvoie [{"message": [...]}] avec un code 200.
        if not isinstance(contenu, list) or len(contenu) < 2:
            message = contenu[0].get("message") if isinstance(contenu, list) and contenu else contenu
            raise ErreurAPI(f"{indicateur.code} : réponse inattendue de la Banque mondiale : {message}")
        meta, lignes = contenu[0], contenu[1] or []
        observations.extend(lignes)
        if int(meta.get("page", 1)) >= int(meta.get("pages", 1)):
            return observations
        params["page"] += 1


def normaliser(observations: list[dict], indicateur: Indicateur) -> pd.DataFrame:
    """Transforme les observations brutes en table longue (une ligne par pays, indicateur et année)."""
    lignes = [
        {
            "iso3": obs.get("countryiso3code") or obs["country"]["id"],
            "indicateur": indicateur.code,
            "annee": int(obs["date"]),
            "valeur": obs["value"],
            "source": "banque_mondiale",
        }
        for obs in observations
        if obs.get("value") is not None
    ]
    table = pd.DataFrame(lignes, columns=COLONNES)
    return table.astype({"annee": "int64", "valeur": "float64"})


def collecter(
    session: requests.Session,
    pays: list[str],
    indicateurs: list[Indicateur],
    annee_debut: int,
    annee_fin: int,
) -> tuple[pd.DataFrame, dict[str, list[dict]], dict[str, str]]:
    """Collecte tous les indicateurs.

    Renvoie la table normalisée, les réponses brutes (pour archivage) et les erreurs par indicateur.
    Une erreur sur un indicateur n'interrompt pas la collecte des autres.
    """
    tables, bruts, erreurs = [], {}, {}
    for indicateur in indicateurs:
        try:
            observations = telecharger_indicateur(session, pays, indicateur, annee_debut, annee_fin)
        except (requests.RequestException, ErreurAPI, ValueError) as exc:
            erreurs[indicateur.code] = str(exc)
            continue
        bruts[indicateur.code] = observations
        tables.append(normaliser(observations, indicateur))
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=COLONNES)
    return table, bruts, erreurs
