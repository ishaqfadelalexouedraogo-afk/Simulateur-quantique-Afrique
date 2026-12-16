"""Données FICTIVES pour tester la chaîne de modélisation sans accès aux API.

Les séries ont des ordres de grandeur plausibles (croissance, inflation, compte courant),
avec un choc commun en 2020 et des épisodes de crise, mais elles NE SONT PAS RÉELLES.
Elles sont écrites au même format que la phase 1 : tout le reste du code les traite
exactement comme les vraies données.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from simulateur.config import PAYS_PILOTES
from simulateur.modele.donnees import VARIABLES

# Moyennes de long terme fictives : (croissance %, inflation %, compte courant % PIB)
PROFILS = {
    "CIV": (5.0, 2.5, -3.0),
    "BFA": (4.5, 2.5, -5.0),
    "NGA": (3.5, 14.0, 1.0),
    "COD": (4.0, 25.0, -4.0),
    "ZAF": (2.0, 6.0, -2.0),
    "ETH": (7.0, 12.0, -6.0),
    "MAR": (3.5, 1.8, -3.0),
    "GIN": (4.5, 12.0, -10.0),
}


def generer(annee_debut: int = 1990, annee_fin: int = 2025, graine: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(graine)
    annees = np.arange(annee_debut, annee_fin + 1)
    lignes = []
    for iso3 in PAYS_PILOTES:
        croissance_moy, inflation_moy, cc_moy = PROFILS[iso3]
        g, pi, cc = croissance_moy, np.log1p(inflation_moy / 100), cc_moy
        for annee in annees:
            choc_g = rng.standard_t(4) * 1.8
            choc_pi = rng.standard_t(4) * 0.04
            if annee == 2020:
                choc_g -= 5.0
            if rng.random() < 0.03:  # crise rare : chute de croissance et poussée d'inflation
                choc_g -= 6.0
                choc_pi += 0.3
            g = croissance_moy + 0.4 * (g - croissance_moy) + choc_g
            pi = np.log1p(inflation_moy / 100) + 0.6 * (pi - np.log1p(inflation_moy / 100)) + choc_pi
            cc = cc_moy + 0.6 * (cc - cc_moy) + 0.15 * (g - croissance_moy) + rng.normal(0, 2.0)
            valeurs = {"croissance": g, "inflation": 100 * np.expm1(pi), "compte_courant": cc}
            for v in VARIABLES:
                if rng.random() < 0.04:  # quelques valeurs manquantes, comme dans la réalité
                    continue
                lignes.append(
                    {
                        "iso3": iso3,
                        "indicateur": v.code_bm,
                        "annee": int(annee),
                        "valeur": float(valeurs[v.nom]),
                        "source": "DEMO_FICTIF",
                    }
                )
    return pd.DataFrame(lignes)


def ecrire(dossier_propre: Path, **options) -> Path:
    dossier_propre.mkdir(parents=True, exist_ok=True)
    chemin = dossier_propre / "banque_mondiale.parquet"
    generer(**options).to_parquet(chemin, index=False)
    return chemin
