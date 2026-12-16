"""Coups d'État et tentatives (base Powell & Thyne, Université du Kentucky).

Référence : Powell, J. & Thyne, C. (2011), « Global instances of coups from 1950 to 2010 »,
Journal of Peace Research 48(2). Base mise à jour en continu.
Format : fichier texte tabulé, une ligne par événement ; colonne `coup` = 1 (échec) ou 2 (réussi).
"""

from __future__ import annotations

import io

import pandas as pd
import requests

URL = "http://www.uky.edu/~clthyn2/coup_data/powell_thyne_coups_final.txt"

# Codes Correlates of War (COW) → ISO3, pour les 54 pays africains.
COW_VERS_ISO3 = {
    402: "CPV", 403: "STP", 404: "GNB", 411: "GNQ", 420: "GMB", 432: "MLI", 433: "SEN", 434: "BEN",
    435: "MRT", 436: "NER", 437: "CIV", 438: "GIN", 439: "BFA", 450: "LBR", 451: "SLE", 452: "GHA",
    461: "TGO", 471: "CMR", 475: "NGA", 481: "GAB", 482: "CAF", 483: "TCD", 484: "COG", 490: "COD",
    500: "UGA", 501: "KEN", 510: "TZA", 516: "BDI", 517: "RWA", 520: "SOM", 522: "DJI", 530: "ETH",
    531: "ERI", 540: "AGO", 541: "MOZ", 551: "ZMB", 552: "ZWE", 553: "MWI", 560: "ZAF", 565: "NAM",
    570: "LSO", 571: "BWA", 572: "SWZ", 580: "MDG", 581: "COM", 590: "MUS", 591: "SYC", 600: "MAR",
    615: "DZA", 616: "TUN", 620: "LBY", 625: "SDN", 626: "SSD", 651: "EGY",
}
COLONNES = ["iso3", "annee", "crise_politique"]


def lire(texte: str) -> pd.DataFrame:
    """Une ligne par (pays, année) : 1 si un coup a réussi dans l'année, 0,5 si seulement tenté."""
    brut = pd.read_csv(io.StringIO(texte), sep=None, engine="python")
    brut.columns = [c.strip().lower() for c in brut.columns]
    brut = brut[brut["ccode"].isin(COW_VERS_ISO3)]
    evenements = pd.DataFrame(
        {
            "iso3": brut["ccode"].map(COW_VERS_ISO3),
            "annee": brut["year"].astype(int),
            "crise_politique": brut["coup"].map({2: 1.0, 1: 0.5}).fillna(0.5),
        }
    )
    return evenements.groupby(["iso3", "annee"], as_index=False)["crise_politique"].max()[COLONNES]


def telecharger(session: requests.Session) -> pd.DataFrame:
    reponse = session.get(URL, timeout=60)
    reponse.raise_for_status()
    return lire(reponse.text)
