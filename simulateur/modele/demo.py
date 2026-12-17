"""Données FICTIVES pour tester la chaîne de modélisation sans accès aux API.

Les séries ont des ordres de grandeur plausibles, avec des chocs communs à tous les pays
(petits chaque année, forts en 2009 et 2020, inflation mondiale en 2008 et 2022), des prix de
matières premières, des scores de stabilité et des coups d'État simulés. Elles NE SONT PAS
RÉELLES. Elles sont écrites aux mêmes formats que les phases 1 et 3 : le reste du code les
traite exactement comme les vraies données.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import zlib

from simulateur.config import PAYS_AFRIQUE
from simulateur.modele import ressources
from simulateur.modele.donnees import VARIABLES
from simulateur.modele.geopolitique import ModeleRisque

# Moyennes de long terme fictives : (croissance %, inflation %, compte courant % PIB, stabilité WGI)
PROFILS = {
    "CIV": (5.0, 2.5, -3.0, -0.9),
    "BFA": (4.5, 2.5, -5.0, -1.4),
    "NGA": (3.5, 14.0, 1.0, -1.9),
    "COD": (4.0, 25.0, -4.0, -2.1),
    "ZAF": (2.0, 6.0, -2.0, -0.2),
    "ETH": (7.0, 12.0, -6.0, -1.5),
    "MAR": (3.5, 1.8, -3.0, -0.4),
    "GIN": (4.5, 12.0, -10.0, -1.0),
}
def profil(iso3: str) -> tuple[float, float, float, float]:
    """Profil fictif : celui des pays pilotes, ou un tirage déterministe pour les autres pays."""
    if iso3 in PROFILS:
        return PROFILS[iso3]
    r = np.random.default_rng(zlib.crc32(iso3.encode()))
    return (
        round(r.uniform(1.5, 7.0), 1),
        round(float(np.exp(r.uniform(np.log(1.5), np.log(25)))), 1),
        round(r.uniform(-10, 2), 1),
        round(r.uniform(-2.2, 1.0), 1),
    )


EFFET_PRIX = (0.06, -0.02, 0.25)  # par point d'indice de termes de l'échange
EFFET_CRISE = (-3.0, 3.0, -0.8)  # coup réussi (inflation en points de log)
# Chocs communs plantés : (croissance en points, log-inflation, compte courant en points)
CRISES_COMMUNES = {2009: (-2.5, 0.0, -1.0), 2020: (-5.0, 0.0, -1.5), 2008: (0.0, 0.03, 0.0), 2022: (0.0, 0.04, 0.0)}
SENSIBILITE_COMMUNE = (0.5, 1.5)  # chaque pays subit le choc commun avec une intensité propre
# Finances publiques fictives : solde_t = a + 0,5·solde_{t-1} + 0,25·croissance + 0,04·dette_{t-1}
# − 2·crise + choc ; dette par l'identité comptable, avec des ajustements à queue épaisse et des
# annulations de dette (type PPTE) entre 2000 et 2010.
PENTES_SOLDE = (0.5, 0.25, 0.04, -2.0)
MILLESIME_DEMO = "2026-01-15"


def _prix(annees: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    matieres = sorted({c for poids in ressources.EXPOSITIONS.values() for c in poids})
    vols, corr = ressources.parametres_prix(None, matieres)
    dlog = rng.standard_normal((len(annees), len(matieres))) @ np.linalg.cholesky(corr).T * vols
    log_prix = np.log(100) + np.cumsum(dlog, axis=0)
    return pd.DataFrame(np.exp(log_prix), index=annees, columns=matieres)


def generer(
    annee_debut: int = 1990, annee_fin: int = 2025, graine: int = 42, pays: list[str] | None = None
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(graine)
    annees = np.arange(annee_debut, annee_fin + 1)
    prix = _prix(annees, rng)
    te = ressources.indice_termes_echange(np.log(prix), ressources.EXPOSITIONS).set_index(["iso3", "annee"])
    risque = ModeleRisque()
    commun = np.column_stack([rng.normal(0, 0.8, len(annees)), rng.normal(0, 0.01, len(annees)),
                              rng.normal(0, 0.6, len(annees))])
    for annee, choc in CRISES_COMMUNES.items():
        if annee_debut <= annee <= annee_fin:
            commun[annee - annee_debut] += choc
    lignes, coups, finances = [], [], []
    for iso3 in pays or PAYS_AFRIQUE:
        r_pays = np.random.default_rng(zlib.crc32(iso3.encode()) + 1)
        lam = r_pays.uniform(*SENSIBILITE_COMMUNE)
        dette, solde = r_pays.uniform(25, 90), r_pays.uniform(-6, 0)
        cible_solde = r_pays.uniform(-5, -1)
        a_solde = cible_solde * (1 - PENTES_SOLDE[0]) - PENTES_SOLDE[2] * 50 - PENTES_SOLDE[1] * 4
        croissance_moy, inflation_moy, cc_moy, pv_moy = profil(iso3)
        pi_moy = np.log1p(inflation_moy / 100)
        g, pi, cc, pv, derniere_crise = croissance_moy, pi_moy, cc_moy, pv_moy, -100
        for annee in annees:
            crise = 0.0
            if annee > annee_debut and rng.random() < risque.probabilite(pv, annee - derniere_crise <= 5):
                crise, derniere_crise = (1.0 if rng.random() < 0.6 else 0.5), annee
                coups.append({"iso3": iso3, "annee": int(annee), "crise_politique": crise})
            tot = te["termes_echange"].get((iso3, annee), 0.0)
            f = lam * commun[annee - annee_debut]
            choc_g = rng.standard_t(4) * 1.6 + f[0]
            g = croissance_moy + 0.4 * (g - croissance_moy) + EFFET_PRIX[0] * tot + EFFET_CRISE[0] * crise + choc_g
            pi = pi_moy + 0.6 * (pi - pi_moy) + (EFFET_PRIX[1] * tot + EFFET_CRISE[1] * crise) / 100
            pi += rng.standard_t(4) * 0.04 + f[1]
            cc = cc_moy + 0.6 * (cc - cc_moy) + EFFET_PRIX[2] * tot + EFFET_CRISE[2] * crise + rng.normal(0, 1.8) + f[2]
            pv = pv_moy + 0.7 * (pv - pv_moy) - 0.5 * crise + rng.normal(0, 0.2)
            valeurs = {"croissance": g, "inflation": 100 * np.expm1(pi), "compte_courant": cc}
            solde = (a_solde + PENTES_SOLDE[0] * solde + PENTES_SOLDE[1] * g + PENTES_SOLDE[2] * dette
                     + PENTES_SOLDE[3] * crise + r_pays.normal(0, 1.3))
            ajustement = 1.0 + 2.0 * r_pays.standard_t(3)
            if 2000 <= annee <= 2010 and r_pays.random() < 0.06:
                ajustement -= 0.5 * dette  # annulation de dette
            dette = max(dette / ((1 + g / 100) * (1 + valeurs["inflation"] / 100)) - solde + ajustement, 0.0)
            if annee >= 1995:  # séries budgétaires plus courtes que les séries macro
                for code, v in (("GGXWDG_NGDP", dette), ("GGXCNL_NGDP", solde)):
                    finances.append({"iso3": iso3, "indicateur": code, "annee": int(annee), "valeur": float(v),
                                     "source": "DEMO_FICTIF", "est_prevision": False, "millesime": MILLESIME_DEMO})
            for v in VARIABLES:
                if rng.random() > 0.04:  # quelques valeurs manquantes, comme dans la réalité
                    lignes.append(
                        {"iso3": iso3, "indicateur": v.code_bm, "annee": int(annee), "valeur": float(valeurs[v.nom])}
                    )
            if annee >= 1996:  # le WGI commence en 1996
                lignes.append({"iso3": iso3, "indicateur": "PV.EST", "annee": int(annee), "valeur": float(pv)})
    macro = pd.DataFrame(lignes).assign(source="DEMO_FICTIF")
    prix_long = prix.rename_axis("annee").reset_index().melt(id_vars="annee", var_name="matiere", value_name="prix")
    return {
        "banque_mondiale": macro,
        "coups": pd.DataFrame(coups, columns=["iso3", "annee", "crise_politique"]),
        "prix": prix_long,
        "fmi": pd.DataFrame(finances),
    }


def ecrire(dossier_propre: Path, **options) -> Path:
    dossier_propre.mkdir(parents=True, exist_ok=True)
    tables = generer(**options)
    tables["banque_mondiale"].to_parquet(dossier_propre / "banque_mondiale.parquet", index=False)
    tables["coups"].to_parquet(dossier_propre / "coups.parquet", index=False)
    tables["prix"].to_csv(dossier_propre / "prix_matieres.csv", index=False)
    for ancien in dossier_propre.glob("fmi_weo_*.parquet"):
        ancien.unlink()
    tables["fmi"].to_parquet(dossier_propre / f"fmi_weo_{MILLESIME_DEMO}.parquet", index=False)
    return dossier_propre
