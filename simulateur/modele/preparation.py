"""Passage du panel aux entrées du modèle, avec coupure temporelle pour le backtesting."""

from __future__ import annotations

import pandas as pd

from simulateur.modele import chocs_communs
from simulateur.modele.bvar import BVARHierarchique
from simulateur.modele.dette import ModeleDette
from simulateur.modele.donnees import paires_consecutives, panel_transforme
from simulateur.modele.exogenes import APRIORI, Contexte


def preparer_avec_annees(
    panel: pd.DataFrame, jusqu_a: int | None = None, contexte: Contexte | None = None
) -> tuple[dict, dict]:
    """Entrées du modèle par pays, et années de chaque observation.
    Seules les années ≤ `jusqu_a` sont visibles (pas de fuite du futur).

    Le point de départ de la prévision est la dernière année complète du pays.
    Avec un contexte (phase 3), les exogènes de chaque année sont jointes aux observations.
    """
    transforme = panel_transforme(panel)
    if jusqu_a is not None:
        transforme = transforme[transforme.index.get_level_values("annee") <= jusqu_a]
    entrees, annees_obs = {}, {}
    for iso3, serie in transforme.groupby(level="iso3"):
        serie = serie.droplevel("iso3")
        complet = serie.dropna()
        if complet.empty:
            continue
        Y, Y_prec, annees = paires_consecutives(serie)
        X_exo = contexte.historique(iso3, annees) if contexte is not None else None
        entrees[iso3] = (Y, Y_prec, X_exo, complet.iloc[-1].to_numpy(dtype=float), int(complet.index[-1]))
        annees_obs[iso3] = annees
    return entrees, annees_obs


def preparer(panel: pd.DataFrame, jusqu_a: int | None = None, contexte: Contexte | None = None) -> dict:
    return preparer_avec_annees(panel, jusqu_a, contexte)[0]


def ajuster(
    panel: pd.DataFrame,
    jusqu_a: int | None = None,
    contexte: Contexte | None = None,
    chocs_communs_actifs: bool = True,
    **options,
) -> BVARHierarchique:
    """Avec un contexte, le modèle intègre aussi les chocs communs au continent (phase 7) :
    une première estimation donne les surprises de chaque pays, dont la moyenne annuelle
    devient le facteur commun ; le modèle est ensuite ré-estimé avec ce facteur."""
    entrees, annees = preparer_avec_annees(panel, jusqu_a, contexte)
    if contexte is None:
        return BVARHierarchique(**options).ajuster(entrees)
    apriori = options.pop("apriori_exogenes", APRIORI)
    modele = BVARHierarchique(apriori_exogenes=apriori, **options).ajuster(entrees)
    if chocs_communs_actifs:
        facteur = chocs_communs.FacteurCommun.estimer(chocs_communs.residus(modele, entrees, annees))
        modele = BVARHierarchique(apriori_exogenes=chocs_communs.apriori_avec_facteur(apriori), **options).ajuster(
            chocs_communs.ajouter_facteur(entrees, annees, facteur)
        )
        modele.facteur_commun = facteur
    if contexte.finances is not None and len(contexte.finances):
        visible = panel if jusqu_a is None else panel[panel.index.get_level_values("annee") <= jusqu_a]
        modele.dette = ModeleDette.ajuster(visible, contexte.finances, contexte.crises)
    return modele
