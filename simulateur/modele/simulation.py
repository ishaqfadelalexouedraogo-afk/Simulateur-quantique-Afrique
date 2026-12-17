"""Simulation de Monte-Carlo : trajectoires futures, quantiles et probabilités d'événements."""

from __future__ import annotations

import numpy as np
import pandas as pd

from simulateur.modele.bvar import BVARHierarchique
from simulateur.modele.donnees import NOMS, bornes_transformees, inverser

QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)  # 5 % – 95 % = intervalle à 90 %
DDL_STUDENT = 5  # queues épaisses : les crises sont plus fréquentes que sous une loi normale

# Événements extrêmes : (variable, sens, seuil, libellé)
EVENEMENTS = [
    ("croissance", "<", 0.0, "Récession (croissance < 0 %)"),
    ("inflation", ">", 10.0, "Inflation > 10 %"),
    ("inflation", ">", 50.0, "Inflation > 50 % (crise)"),
    ("compte_courant", "<", -5.0, "Déficit courant > 5 % du PIB"),
]


def simuler(
    modele: BVARHierarchique,
    iso3: str,
    horizon: int,
    nb_trajectoires: int = 10_000,
    nb_parametres: int = 500,
    graine: int | None = 0,
    exogenes: np.ndarray | None = None,
) -> np.ndarray:
    """Renvoie un tableau (trajectoires × horizon × variables) en unités d'origine.

    Chaque jeu de paramètres tiré de l'a posteriori engendre plusieurs trajectoires :
    on capte ainsi l'incertitude sur les paramètres ET celle sur les chocs futurs.
    `exogenes` (trajectoires × horizon × m) : prix des matières et crises simulés (phase 3).
    """
    rng = np.random.default_rng(graine)
    post = modele.pays[iso3]
    nb_parametres = min(nb_parametres, nb_trajectoires)
    # Les tirages de paramètres sont coûteux et identiques d'un scénario à l'autre pour une même
    # graine : on les met en cache avec l'état du générateur, pour des résultats inchangés.
    cle = (iso3, nb_parametres, graine)
    if graine is not None and cle in modele.cache_tirages:
        Bs, Sigmas, etat = modele.cache_tirages[cle]
        rng.bit_generator.state = etat
    else:
        Bs, Sigmas = modele.tirer_parametres(iso3, nb_parametres, rng)
        if graine is not None:
            modele.cache_tirages[cle] = (Bs, Sigmas, rng.bit_generator.state)
    indices = np.arange(nb_trajectoires) % nb_parametres
    B, L = Bs[indices], np.linalg.cholesky(Sigmas)[indices]
    k = post.S_n.shape[0]
    m = modele.nb_exogenes
    if m and exogenes is None:
        exogenes = np.zeros((nb_trajectoires, horizon, m))

    y = np.tile(post.derniere_valeur, (nb_trajectoires, 1))
    trajectoires = np.empty((nb_trajectoires, horizon, k))
    facteur = np.sqrt((DDL_STUDENT - 2) / DDL_STUDENT)  # chocs Student-t de covariance Σ
    empiriques = modele.chocs_standardises
    bas, haut = bornes_transformees()
    for h in range(horizon):
        if empiriques is not None:
            # Surprises passées rééchantillonnées (forme réelle des chocs), à l'échelle Σ du pays.
            chocs = np.einsum("nij,nj->ni", L, empiriques[rng.integers(len(empiriques), size=nb_trajectoires)])
        else:
            z = rng.standard_normal((nb_trajectoires, k))
            w = rng.chisquare(DDL_STUDENT, nb_trajectoires) / DDL_STUDENT
            chocs = np.einsum("nij,nj->ni", L, z) * (facteur / np.sqrt(w))[:, None]
        y = B[:, 0, :] + np.einsum("nj,njk->nk", y, B[:, 1 : 1 + k, :]) + chocs
        if m:
            y = y + np.einsum("nj,njk->nk", exogenes[:, h, :], B[:, 1 + k :, :])
        y = np.clip(y, bas, haut)  # l'état reste dans le domaine où les données ont un sens
        trajectoires[:, h, :] = y

    for j, nom in enumerate(NOMS):
        trajectoires[:, :, j] = inverser(nom, trajectoires[:, :, j])
    return trajectoires


def resumer(trajectoires: np.ndarray, iso3: str, premiere_annee: int) -> pd.DataFrame:
    lignes = []
    for h in range(trajectoires.shape[1]):
        for j, nom in enumerate(NOMS):
            q = np.quantile(trajectoires[:, h, j], QUANTILES)
            lignes.append(
                {"iso3": iso3, "annee": premiere_annee + h, "variable": nom}
                | {f"q{int(p * 100):02d}": v for p, v in zip(QUANTILES, q)}
            )
    return pd.DataFrame(lignes)


def probabilites(
    trajectoires: np.ndarray, iso3: str, premiere_annee: int, crises: np.ndarray | None = None
) -> pd.DataFrame:
    lignes = []
    horizon = trajectoires.shape[1]
    periode = f"{premiere_annee}-{premiere_annee + horizon - 1}"
    if crises is not None:
        for h in range(horizon):
            lignes.append({"iso3": iso3, "annee": premiere_annee + h, "evenement": "Crise politique (coup ou tentative)",
                           "probabilite": (crises[:, h] > 0).mean()})
        lignes.append({"iso3": iso3, "annee": periode, "evenement": "Crise politique (coup ou tentative), au moins une année",
                       "probabilite": (crises > 0).any(axis=1).mean()})
    for nom, sens, seuil, libelle in EVENEMENTS:
        valeurs = trajectoires[:, :, NOMS.index(nom)]
        touche = valeurs < seuil if sens == "<" else valeurs > seuil
        for h in range(trajectoires.shape[1]):
            lignes.append(
                {"iso3": iso3, "annee": premiere_annee + h, "evenement": libelle, "probabilite": touche[:, h].mean()}
            )
        lignes.append(
            {
                "iso3": iso3,
                "annee": f"{premiere_annee}-{premiere_annee + trajectoires.shape[1] - 1}",
                "evenement": f"{libelle}, au moins une année",
                "probabilite": touche.any(axis=1).mean(),
            }
        )
    return pd.DataFrame(lignes)
