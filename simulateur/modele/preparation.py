"""Passage du panel aux entrées du modèle, avec coupure temporelle pour le backtesting."""

from __future__ import annotations

import pandas as pd

from simulateur.modele.bvar import BVARHierarchique
from simulateur.modele.donnees import paires_consecutives, panel_transforme
from simulateur.modele.exogenes import APRIORI, Contexte


def preparer(panel: pd.DataFrame, jusqu_a: int | None = None, contexte: Contexte | None = None) -> dict:
    """Entrées du modèle par pays. Seules les années ≤ `jusqu_a` sont visibles (pas de fuite du futur).

    Le point de départ de la prévision est la dernière année complète du pays.
    Avec un contexte (phase 3), les exogènes de chaque année sont jointes aux observations.
    """
    transforme = panel_transforme(panel)
    if jusqu_a is not None:
        transforme = transforme[transforme.index.get_level_values("annee") <= jusqu_a]
    entrees = {}
    for iso3, serie in transforme.groupby(level="iso3"):
        serie = serie.droplevel("iso3")
        complet = serie.dropna()
        if complet.empty:
            continue
        Y, Y_prec, annees = paires_consecutives(serie)
        X_exo = contexte.historique(iso3, annees) if contexte is not None else None
        entrees[iso3] = (Y, Y_prec, X_exo, complet.iloc[-1].to_numpy(dtype=float), int(complet.index[-1]))
    return entrees


def ajuster(
    panel: pd.DataFrame, jusqu_a: int | None = None, contexte: Contexte | None = None, **options
) -> BVARHierarchique:
    if contexte is not None:
        options.setdefault("apriori_exogenes", APRIORI)
    return BVARHierarchique(**options).ajuster(preparer(panel, jusqu_a, contexte))
