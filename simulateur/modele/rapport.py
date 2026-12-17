"""Rapport de validation (phase 4) : graphiques et document Markdown lisible sur GitHub."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from simulateur.modele.donnees import TOUTES_VARIABLES  # noqa: E402

TEXTE = "#191919"
TEXTE_SECONDAIRE = "#666666"
GRILLE = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]  # trois premiers emplacements de la palette catégorielle validée
LIBELLES = {v.nom: v.libelle for v in TOUTES_VARIABLES}


def _style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRILLE, linewidth=1)
    ax.tick_params(colors=TEXTE_SECONDAIRE, labelsize=9)
    for cote in ("top", "right", "left"):
        ax.spines[cote].set_visible(False)
    ax.spines["bottom"].set_color(GRILLE)


def _reference(ax, horizontale=None, verticale=None, libelle=""):
    style = dict(color=TEXTE_SECONDAIRE, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    if horizontale is not None:
        ax.axhline(horizontale, **style)
        if libelle:
            ax.annotate(libelle, (1, horizontale), xycoords=("axes fraction", "data"), ha="right", va="bottom",
                        fontsize=8, color=TEXTE_SECONDAIRE)
    if verticale is not None:
        ax.axvline(verticale, **style)


def _enregistrer(fig, chemin: Path, titre: str, mention: str | None):
    if mention:
        titre = f"{titre}   [{mention}]"
    fig.suptitle(titre, x=0.01, ha="left", fontsize=13, color=TEXTE, fontweight="bold")
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=150, facecolor="white")
    plt.close(fig)
    return chemin


def graphique_calibration(couverture: pd.DataFrame, chemin: Path, mention: str | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.6), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color=TEXTE_SECONDAIRE, linewidth=1.5, linestyle=(0, (6, 4)), label="Calibration parfaite")
    for couleur, (variable, g) in zip(SERIES, couverture.groupby("variable", sort=False)):
        ax.plot(g["niveau"], g["couverture"], color=couleur, linewidth=2, marker="o", markersize=6,
                label=LIBELLES.get(variable, variable))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Niveau annoncé de l'intervalle", color=TEXTE_SECONDAIRE)
    ax.set_ylabel("Part des réalisations dans l'intervalle", color=TEXTE_SECONDAIRE)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
    _style(ax)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.annotate("sous la diagonale = intervalles trop étroits", (0.98, 0.03), xycoords="axes fraction",
                ha="right", fontsize=8, color=TEXTE_SECONDAIRE)
    return _enregistrer(fig, chemin, "Calibration des intervalles (hors échantillon)", mention)


def graphique_pit(histo: pd.DataFrame, chemin: Path, mention: str | None = None) -> Path:
    variables = list(dict.fromkeys(histo["variable"]))
    fig, axes = plt.subplots(1, len(variables), figsize=(12, 3.8), constrained_layout=True, sharey=True)
    for ax, variable in zip(np.atleast_1d(axes), variables):
        g = histo[histo["variable"] == variable]
        ax.bar(g["debut"] + 0.05, g["part"], width=0.08, color=SERIES[0])
        _reference(ax, horizontale=1 / len(g))
        ax.set_title(LIBELLES.get(variable, variable), loc="left", fontsize=11, color=TEXTE)
        ax.set_xlim(0, 1)
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("Part des réalisations", color=TEXTE_SECONDAIRE)
    fig.supxlabel("Rang de la réalisation dans la distribution prévue (PIT)", color=TEXTE_SECONDAIRE, fontsize=10)
    return _enregistrer(fig, chemin, "Histogrammes PIT (pointillé = calibration parfaite) : en U = trop étroit, en cloche = trop large", mention)


def graphique_couverture_pays(tableau: pd.DataFrame, chemin: Path, mention: str | None = None) -> Path:
    variables = list(dict.fromkeys(tableau["variable"]))
    fig, axes = plt.subplots(1, len(variables), figsize=(12, 0.5 * tableau["iso3"].nunique() + 1.8),
                             constrained_layout=True, sharey=True)
    for ax, variable in zip(np.atleast_1d(axes), variables):
        g = tableau[tableau["variable"] == variable].sort_values("iso3", ascending=False)
        ax.barh(g["iso3"], g["couverture_90"], height=0.55, color=SERIES[0])
        for y, (v, verdict) in enumerate(zip(g["couverture_90"], g["verdict"])):
            ax.annotate(f"{v:.0%}" + (" ⚠" if verdict == "trop étroit" else ""), (v, y), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=TEXTE, zorder=4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        ax.axvline(0.9, color=TEXTE_SECONDAIRE, linewidth=1.5, linestyle=(0, (6, 4)))
        ax.set_xlim(0, 1.12)
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
        ax.set_title(LIBELLES.get(variable, variable), loc="left", fontsize=11, color=TEXTE)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRILLE, linewidth=1)
        ax.tick_params(colors=TEXTE_SECONDAIRE, labelsize=9)
        for cote in ("top", "right", "bottom"):
            ax.spines[cote].set_visible(False)
    return _enregistrer(fig, chemin, "Couverture de l'intervalle à 90 % par pays (cible : ligne pointillée)", mention)


def graphique_fiabilite(fiab: pd.DataFrame, chemin: Path, mention: str | None = None) -> Path:
    evenements = list(dict.fromkeys(fiab["evenement"]))
    fig, axes = plt.subplots(1, len(evenements), figsize=(12, 3.9), constrained_layout=True)
    for ax, evenement in zip(np.atleast_1d(axes), evenements):
        g = fiab[fiab["evenement"] == evenement]
        ax.plot([0, 1], [0, 1], color=TEXTE_SECONDAIRE, linewidth=1.5, linestyle=(0, (6, 4)))
        tailles = 30 + 1.5 * g["nb"].clip(upper=200)
        ax.scatter(g["probabilite_annoncee"], g["frequence"], s=tailles, color=SERIES[0],
                   edgecolor="white", linewidth=2, zorder=3)
        for (_, ligne), taille in zip(g.iterrows(), tailles):
            ax.annotate(f"n={int(ligne['nb'])}", (ligne["probabilite_annoncee"], ligne["frequence"]),
                        xytext=(np.sqrt(taille) / 2 + 3, 0), textcoords="offset points", va="center",
                        fontsize=7, color=TEXTE_SECONDAIRE)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_title(evenement, loc="left", fontsize=10, color=TEXTE)
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("Fréquence observée", color=TEXTE_SECONDAIRE)
    fig.supxlabel("Probabilité annoncée par le simulateur", color=TEXTE_SECONDAIRE, fontsize=10)
    return _enregistrer(fig, chemin, "Fiabilité des probabilités d'événements (diagonale = fiable)", mention)


# --- Markdown -------------------------------------------------------------------------------


def tableau_markdown(table: pd.DataFrame) -> str:
    if table is None or table.empty:
        return "_Aucune donnée._\n"

    def cellule(v):
        if isinstance(v, float):
            return "—" if np.isnan(v) else f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 1000 else f"{v:,.0f}"
        return str(v)

    lignes = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + "---|" * len(table.columns)]
    lignes += ["| " + " | ".join(cellule(v) for v in ligne) + " |" for ligne in table.itertuples(index=False)]
    return "\n".join(lignes) + "\n"


def synthese_globale(calibration: pd.DataFrame) -> str:
    phrases = []
    for _, ligne in calibration.iterrows():
        libelle = LIBELLES.get(ligne["variable"], ligne["variable"])
        phrases.append(
            f"- **{libelle}, horizon {ligne['horizon']} an(s)** : {ligne['couverture_90']:.0%} des réalisations "
            f"dans l'intervalle à 90 % ({ligne['nb_previsions']} prévisions) → **{ligne['verdict']}**."
        )
    return "\n".join(phrases)


def episodes_rares(episodes: pd.DataFrame, nb_max: int = 25) -> pd.DataFrame:
    """Événements rares pour le pays (fréquence passée < 30 %), les moins bien anticipés d'abord."""
    if episodes.empty:
        return episodes
    rares = episodes[episodes["p_climatologie"] < 0.3].sort_values("p_evenement")
    return rares.head(nb_max)


def ecrire_markdown(chemin: Path, sections: dict, mention: str | None, parametres: dict) -> Path:
    s = sections
    entete = f"> ⚠️ **{mention}** : ce rapport ne décrit aucun pays réel.\n\n" if mention else ""
    texte = f"""# Rapport de validation du simulateur

{entete}Généré le {date.today().isoformat()} · origines {parametres['depuis']}–{parametres['jusqu_a']} · \
horizons 1 à {parametres['horizon']} an(s) · {parametres['nb_previsions']} prévisions hors échantillon.

**Méthode.** Pour chaque année d'origine, le modèle est ré-estimé avec les seules données disponibles à
cette date, puis ses prévisions sont confrontées aux valeurs observées ensuite. Les prix des matières et
les crises politiques futurs sont simulés, pas lus dans les données.

## 1. La promesse « 90 % » est-elle tenue ?

{synthese_globale(s['calibration'])}

« Conforme » : le test ne rejette pas une couverture de 90 % (seuil 5 %). Les prévisions d'une même
année ne sont pas indépendantes (chocs communs comme 2020) : le test traite donc chaque année cible comme
un bloc (`p_valeur`). La p-valeur du test binomial classique, qui suppose l'indépendance, est donnée pour
comparaison (`p_valeur_binomiale`).

![Calibration](calibration.png)

{tableau_markdown(s['calibration'])}
![PIT](pit.png)

## 2. Calibration par pays

{tableau_markdown(s['calibration_pays'])}
![Couverture par pays](couverture_pays.png)

## 3. Précision face aux références

Le CRPS mesure l'erreur de la distribution entière ; pour une prévision ponctuelle, il se réduit à
l'erreur absolue. Gain > 0 : le simulateur fait mieux que la référence.

{tableau_markdown(s['precision'])}
**Comparaison avec le FMI** (prévisions des millésimes WEO conservés par la phase 1) :

{tableau_markdown(s['fmi']) if not s['fmi'].empty else "_Pas encore de millésimes WEO couvrant la période : chaque collecte de la phase 1 en ajoute un. La comparaison deviendra possible avec le temps._"}

## 4. Événements extrêmes

Score de compétence > 0 : les probabilités du simulateur sont plus informatives que la fréquence passée
de l'événement dans le pays.

{tableau_markdown(s['brier'])}
![Fiabilité](fiabilite.png)

**Événements rares survenus** (fréquence passée < 30 % dans le pays), à horizon 1 an, avec la
probabilité que le simulateur leur donnait l'année précédente. Les {min(25, len(episodes_rares(s['episodes'])))}
moins bien anticipés sont listés ; la liste complète est dans `episodes.csv`.

{tableau_markdown(episodes_rares(s['episodes']))}
## 5. Apport du contexte (matières premières, géopolitique, chocs communs)

Même jeu de prévisions, avec et sans les modules des phases 3 et 7 :

{tableau_markdown(s['variantes'])}
## 6. Chocs communs au continent

Couverture à 90 % à horizon 1 an, par année cible. Une année où presque tous les pays sortent de leur
intervalle (par ex. 2020) est un choc commun : depuis la phase 7, le modèle le simule explicitement
(facteur commun estimé sur tous les pays, avec un régime rare de « crise continentale »).

{tableau_markdown(s['annees'])}
{"Même tableau sans les chocs communs, pour comparaison :" + chr(10) + chr(10) + tableau_markdown(s['annees_sans_chocs_communs']) if 'annees_sans_chocs_communs' in s else ""}
## 7. Recalibration

Si les intervalles sont trop étroits, on les élargit d'un facteur estimé sur les erreurs passées
(méthode conforme) ; s'ils sont trop larges, on les resserre, mais avec une marge : l'intervalle
resserré doit encore contenir 93 % des réalisations passées. Test honnête : facteurs estimés sur les origines < {parametres['coupure']}, vérifiés sur
les origines suivantes.

{tableau_markdown(s['recalibration_test'])}
**Probabilités d'événements.** Un modèle trop sûr de lui annonce des probabilités trop tranchées
(3 % pour un événement qui survient 10 % du temps). La correction de Platt, p' = σ(a + b·logit p), les
rend plus prudentes quand b < 1. Même test hors échantillon (écart de fiabilité : écart moyen, en
points de probabilité, entre probabilité annoncée et fréquence observée). La correction n'est
appliquée (`--recalibrer`) que là où elle améliore le score de Brier hors échantillon :

{tableau_markdown(s['recalibration_probabilites_test']) if 'recalibration_probabilites_test' in s else ""}
Facteurs estimés sur toute la période (utilisés par `python -m simulateur.prevision --recalibrer`) :

{tableau_markdown(s['facteurs'])}"""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(texte, encoding="utf-8")
    return chemin
