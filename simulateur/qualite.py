"""Rapport de qualité : couverture des données par pays et par indicateur."""

from __future__ import annotations

import pandas as pd


def couverture(table: pd.DataFrame, pays: list[str], indicateurs: list[str], annee_debut: int, annee_fin: int) -> pd.DataFrame:
    """Une ligne par (pays, indicateur) : nombre d'années disponibles, part couverte, première et dernière année."""
    attendu = annee_fin - annee_debut + 1
    grille = pd.MultiIndex.from_product([pays, indicateurs], names=["iso3", "indicateur"]).to_frame(index=False)
    dans_periode = table[(table["annee"] >= annee_debut) & (table["annee"] <= annee_fin)]
    stats = (
        dans_periode.groupby(["iso3", "indicateur"])["annee"]
        .agg(nb_annees="nunique", premiere_annee="min", derniere_annee="max")
        .reset_index()
    )
    rapport = grille.merge(stats, on=["iso3", "indicateur"], how="left")
    rapport["nb_annees"] = rapport["nb_annees"].fillna(0).astype("int64")
    rapport["part_couverte"] = (rapport["nb_annees"] / attendu).round(3)
    return rapport


def resume_texte(rapport: pd.DataFrame, seuil: float = 0.5) -> str:
    lignes = [f"Couverture moyenne : {rapport['part_couverte'].mean():.0%}"]
    faibles = rapport[rapport["part_couverte"] < seuil].sort_values("part_couverte")
    if faibles.empty:
        lignes.append(f"Aucune série couverte à moins de {seuil:.0%}.")
    else:
        lignes.append(f"{len(faibles)} série(s) couverte(s) à moins de {seuil:.0%} :")
        for _, ligne in faibles.iterrows():
            lignes.append(f"  - {ligne['iso3']} / {ligne['indicateur']} : {ligne['part_couverte']:.0%}")
    return "\n".join(lignes)
