"""Graphiques en éventail (fan charts) : historique + distribution prévue (50 % et 90 %)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np
import pandas as pd  # noqa: E402

from simulateur.modele.donnees import TOUTES_VARIABLES  # noqa: E402

SERIE = "#257de0"
TEXTE = "#191919"
TEXTE_SECONDAIRE = "#666666"
GRILLE = "#e6e6e6"
NB_ANNEES_HISTORIQUE = 15


def eventail(
    historique: pd.DataFrame,
    resume: pd.DataFrame,
    titre: str,
    chemin: Path,
    previsions_fmi: pd.DataFrame | None = None,
    mention: str | None = None,
) -> Path:
    """`historique` : index = année, colonnes = variables (unités d'origine).
    `resume` : sortie de simulation.resumer pour un pays."""
    variables = [v for v in TOUTES_VARIABLES if (resume["variable"] == v.nom).any()]
    fig, axes = plt.subplots(1, len(variables), figsize=(4.4 * len(variables), 4.2), constrained_layout=True)
    for ax, var in zip(np.atleast_1d(axes), variables):
        hist = (historique[var.nom] if var.nom in historique else pd.Series(dtype=float)).dropna()
        hist = hist.iloc[-NB_ANNEES_HISTORIQUE:]
        prev = resume[resume["variable"] == var.nom].sort_values("annee")
        # Relier la dernière observation au début de l'éventail.
        if not hist.empty:
            x0, y0 = hist.index[-1], hist.iloc[-1]
            x = [x0, *prev["annee"]]
            bande = lambda col: [y0, *prev[col]]  # noqa: E731
        else:
            x, bande = list(prev["annee"]), (lambda col: list(prev[col]))
        ax.fill_between(x, bande("q05"), bande("q95"), color=SERIE, alpha=0.13, linewidth=0, label="Intervalle à 90 %")
        ax.fill_between(x, bande("q25"), bande("q75"), color=SERIE, alpha=0.28, linewidth=0, label="Intervalle à 50 %")
        ax.plot(hist.index, hist.values, color=TEXTE, linewidth=2, solid_capstyle="round", label="Observé")
        ax.plot(x, bande("q50"), color=SERIE, linewidth=2, solid_capstyle="round", label="Médiane prévue")
        if previsions_fmi is not None:
            fmi = previsions_fmi[previsions_fmi["variable"] == var.nom].sort_values("annee")
            fmi = fmi[fmi["annee"].isin(prev["annee"])]
            if not fmi.empty:
                ax.plot(fmi["annee"], fmi["valeur"], linestyle="none", marker="D", markersize=6,
                        color=TEXTE_SECONDAIRE, label="Prévision FMI")
        ax.axhline(0, color=TEXTE_SECONDAIRE, linewidth=1.2, linestyle=(0, (6, 4)), zorder=0)
        ax.set_title(f"{var.libelle} ({var.unite})", loc="left", fontsize=11, color=TEXTE)
        ax.grid(axis="y", color=GRILLE, linewidth=1)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.tick_params(colors=TEXTE_SECONDAIRE, labelsize=9)
        for cote in ("top", "right", "left"):
            ax.spines[cote].set_visible(False)
        ax.spines["bottom"].set_color(GRILLE)
    poignees, libelles = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(poignees, libelles, loc="outside lower center", ncol=len(libelles), fontsize=9, frameon=False)
    if mention:
        titre = f"{titre}   [{mention}]"
    fig.suptitle(titre, x=0.01, ha="left", fontsize=14, color=TEXTE, fontweight="bold")
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=150, facecolor="white")
    plt.close(fig)
    return chemin
