"""Collecte des données du FMI (World Economic Outlook, API DataMapper).

Documentation : https://www.imf.org/external/datamapper/api/help

Les séries WEO mêlent valeurs observées et prévisions du FMI pour les années à venir.
On conserve la date de collecte (« millesime ») : chaque téléchargement fige l'état des
prévisions du FMI à cette date, ce qui servira de référence lors du backtesting.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import requests

from simulateur.config import Indicateur

URL_BASE = "https://www.imf.org/external/datamapper/api/v1"
COLONNES = ["iso3", "indicateur", "annee", "valeur", "source", "est_prevision", "millesime"]


class ErreurAPI(RuntimeError):
    pass


def telecharger_indicateur(session: requests.Session, pays: list[str], indicateur: Indicateur) -> dict:
    url = f"{URL_BASE}/{indicateur.code}/{'/'.join(pays)}"
    reponse = session.get(url, timeout=60)
    reponse.raise_for_status()
    contenu = reponse.json()
    if not isinstance(contenu, dict) or "values" not in contenu:
        raise ErreurAPI(f"{indicateur.code} : réponse inattendue du FMI")
    return contenu


def normaliser(
    contenu: dict,
    indicateur: Indicateur,
    annee_debut: int,
    millesime: date,
) -> pd.DataFrame:
    """Table longue. Une année est marquée « prévision » si elle n'est pas encore terminée à la date de collecte.

    Approximation : le FMI publie aussi des estimations pour l'année écoulée,
    que l'on considère ici comme observées.
    """
    series = contenu.get("values", {}).get(indicateur.code, {})
    lignes = []
    for iso3, valeurs in series.items():
        for annee_txt, valeur in valeurs.items():
            annee = int(annee_txt)
            if annee < annee_debut or valeur is None:
                continue
            lignes.append(
                {
                    "iso3": iso3,
                    "indicateur": indicateur.code,
                    "annee": annee,
                    "valeur": float(valeur),
                    "source": "fmi_weo",
                    "est_prevision": annee >= millesime.year,
                    "millesime": millesime.isoformat(),
                }
            )
    table = pd.DataFrame(lignes, columns=COLONNES)
    return table.astype({"annee": "int64", "valeur": "float64", "est_prevision": "bool"})


def collecter(
    session: requests.Session,
    pays: list[str],
    indicateurs: list[Indicateur],
    annee_debut: int,
    millesime: date | None = None,
) -> tuple[pd.DataFrame, dict[str, dict], dict[str, str]]:
    millesime = millesime or date.today()
    tables, bruts, erreurs = [], {}, {}
    for indicateur in indicateurs:
        try:
            contenu = telecharger_indicateur(session, pays, indicateur)
        except (requests.RequestException, ErreurAPI, ValueError) as exc:
            erreurs[indicateur.code] = str(exc)
            continue
        bruts[indicateur.code] = contenu
        tables.append(normaliser(contenu, indicateur, annee_debut, millesime))
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=COLONNES)
    return table, bruts, erreurs
