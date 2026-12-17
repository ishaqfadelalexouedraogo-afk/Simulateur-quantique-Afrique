"""Parts des matières premières dans les exportations (UN Comtrade, API publique sans clé).

Documentation : https://comtradedeveloper.un.org — point d'accès « preview » (500 lignes maximum
par requête, débit limité : on espace les appels).

Pour chaque pays, on interroge les exportations vers le monde (partenaire 0) de l'année la plus
récente disponible, pour le total et pour les codes du Système harmonisé (SH) de chaque matière.
part(matière) = valeur exportée des codes SH de la matière / exportations totales de biens.

Limites : beaucoup de pays africains déclarent tard ou pas du tout (Soudan du Sud, Somalie,
Érythrée, Libye…) ; ils gardent alors la table indicative. Les codes SH regroupent parfois des
produits proches (ex. 2844 inclut d'autres éléments radioactifs que l'uranium).
"""

from __future__ import annotations

import time

import pandas as pd
import requests

URL = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
PAUSE_SECONDES = 1.5
ANNEES_ESSAYEES = (2024, 2023, 2022, 2021, 2020)

# Matière → codes SH (chapitres à 4 chiffres).
CODES_SH: dict[str, list[str]] = {
    # Brut seulement : les produits raffinés (2710) sont surtout des réexportations de carburant,
    # dont la valeur ne profite pas au pays quand le prix du brut monte.
    "petrole": ["2709"],
    "gaz": ["2711"],
    "charbon": ["2701"],
    "uranium": ["2612", "2844"],
    "or": ["7108"],
    "platine": ["7110"],
    "diamant": ["7102"],
    "cuivre": ["2603", "7402", "7403"],
    "cobalt": ["2605", "2822", "8105"],  # 2822 : hydroxyde de cobalt, principale exportation de la RD Congo
    "bauxite": ["2606", "7601"],
    "minerai_fer": ["2601"],
    "manganese": ["2602"],
    "lithium": ["2825", "2836"],
    "phosphate": ["2510", "2809", "3103", "3105"],
    "cacao": ["1801", "1802", "1803", "1804", "1805"],
    "cafe": ["0901"],
    "coton": ["5201"],
}
SH_VERS_MATIERE = {code: matiere for matiere, codes in CODES_SH.items() for code in codes}

# ISO3 → code pays numérique M49 utilisé par Comtrade.
ISO3_VERS_M49 = {
    "DZA": 12, "AGO": 24, "BEN": 204, "BWA": 72, "BFA": 854, "BDI": 108, "CPV": 132, "CMR": 120,
    "CAF": 140, "TCD": 148, "COM": 174, "COG": 178, "COD": 180, "CIV": 384, "DJI": 262, "EGY": 818,
    "GNQ": 226, "ERI": 232, "SWZ": 748, "ETH": 231, "GAB": 266, "GMB": 270, "GHA": 288, "GIN": 324,
    "GNB": 624, "KEN": 404, "LSO": 426, "LBR": 430, "LBY": 434, "MDG": 450, "MWI": 454, "MLI": 466,
    "MRT": 478, "MUS": 480, "MAR": 504, "MOZ": 508, "NAM": 516, "NER": 562, "NGA": 566, "RWA": 646,
    "STP": 678, "SEN": 686, "SYC": 690, "SLE": 694, "SOM": 706, "ZAF": 710, "SSD": 728, "SDN": 729,
    "TZA": 834, "TGO": 768, "TUN": 788, "UGA": 800, "ZMB": 894, "ZWE": 716,
}
COLONNES = ["iso3", "matiere", "part", "annee", "source"]


class QuotaDepasse(RuntimeError):
    pass


def _requete(session: requests.Session, m49: int, annee: int) -> list[dict]:
    """Une requête par pays et par année (l'API publique n'accepte qu'une période à la fois)."""
    params = {
        "reporterCode": m49,
        "period": annee,
        "partnerCode": 0,
        "flowCode": "X",
        "cmdCode": ",".join(["TOTAL", *SH_VERS_MATIERE]),
    }
    reponse = session.get(URL, params=params, timeout=60)
    if reponse.status_code in (403, 429) and "quota" in (reponse.text or "").lower():
        raise QuotaDepasse("quota de l'API publique atteint")
    reponse.raise_for_status()
    contenu = reponse.json()
    if contenu.get("error"):
        raise RuntimeError(contenu["error"])
    return contenu.get("data") or []


def _agregees(lignes: list[dict]) -> list[dict]:
    """Garde les lignes agrégées (tous modes de transport, tous régimes douaniers, sans second
    partenaire), pour ne pas compter deux fois une même exportation ventilée."""
    return [
        l for l in lignes
        if l.get("motCode", 0) in (0, None) and l.get("customsCode", "C00") in ("C00", None)
        and l.get("partner2Code", 0) in (0, None)
    ]


def parts(lignes: list[dict], iso3: str, annee: int) -> pd.DataFrame:
    """Parts par matière à partir des lignes Comtrade d'un pays et d'une année."""
    lignes = _agregees(lignes)
    total = sum(l.get("primaryValue") or 0 for l in lignes if str(l.get("cmdCode")) == "TOTAL")
    if total <= 0:
        return pd.DataFrame(columns=COLONNES)
    valeurs: dict[str, float] = {}
    for l in lignes:
        matiere = SH_VERS_MATIERE.get(str(l.get("cmdCode")))
        if matiere:
            valeurs[matiere] = valeurs.get(matiere, 0.0) + (l.get("primaryValue") or 0.0)
    return pd.DataFrame(
        [
            {"iso3": iso3, "matiere": m, "part": round(v / total, 4), "annee": annee, "source": "un_comtrade"}
            for m, v in sorted(valeurs.items())
            if v / total >= 0.005  # on ignore les matières sous 0,5 % des exportations
        ],
        columns=COLONNES,
    )


def collecter(
    session: requests.Session, pays: list[str], pause: float = PAUSE_SECONDES
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Année la plus récente disponible pour chaque pays (2024, puis 2023…). Renvoie (parts, erreurs).
    Si le quota de l'API est atteint, la collecte s'arrête et renvoie ce qui a déjà été obtenu."""
    tables, erreurs = [], {}
    for i, iso3 in enumerate(pays):
        m49 = ISO3_VERS_M49.get(iso3)
        if m49 is None:
            erreurs[iso3] = "code M49 inconnu"
            continue
        try:
            for annee in ANNEES_ESSAYEES:
                try:
                    lignes = _requete(session, m49, annee)
                finally:
                    time.sleep(pause)
                if any(str(l.get("cmdCode")) == "TOTAL" for l in lignes):
                    tables.append(parts(lignes, iso3, annee))
                    break
            else:
                erreurs[iso3] = f"aucune déclaration pour {ANNEES_ESSAYEES[-1]}–{ANNEES_ESSAYEES[0]}"
        except QuotaDepasse as exc:
            for restant in pays[i:]:
                erreurs[restant] = f"non interrogé ({exc}) : relancer plus tard"
            break
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            erreurs[iso3] = str(exc)
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=COLONNES)
    return table, erreurs
