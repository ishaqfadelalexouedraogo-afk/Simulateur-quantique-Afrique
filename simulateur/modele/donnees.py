"""Construction du panel de modélisation à partir des tables de la phase 1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Variable:
    nom: str
    libelle: str
    unite: str
    code_bm: str  # source principale (Banque mondiale)
    code_fmi: str  # source de repli et prévision de référence (FMI WEO)


VARIABLES: list[Variable] = [
    Variable("croissance", "Croissance du PIB réel", "%", "NY.GDP.MKTP.KD.ZG", "NGDP_RPCH"),
    Variable("inflation", "Inflation", "%", "FP.CPI.TOTL.ZG", "PCPIPCH"),
    Variable("compte_courant", "Solde du compte courant", "% du PIB", "BN.CAB.XOKA.GD.ZS", "BCA_NGDPD"),
]
NOMS = [v.nom for v in VARIABLES]
# Finances publiques (phase 9) : simulées par l'identité de la dette, hors du VAR.
VARIABLES_DETTE: list[Variable] = [
    Variable("dette", "Dette publique brute", "% du PIB", "", "GGXWDG_NGDP"),
    Variable("solde_budgetaire", "Solde budgétaire", "% du PIB", "", "GGXCNL_NGDP"),
]
TOUTES_VARIABLES = VARIABLES + VARIABLES_DETTE


# L'inflation africaine connaît des épisodes extrêmes (RDC 1994 : plus de 20 000 % ; Zimbabwe
# 2008 : plus de 200 millions de %). On la modélise en log, ce qui stabilise la variance, et on la
# borne : au-delà de 1 000 % par an, l'ampleur exacte n'a plus de sens économique pour une prévision
# (la monnaie est abandonnée) et elle ferait diverger les simulations. Une valeur de 1 000 % se lit
# donc « 1 000 % ou plus », dans les données comme dans les prévisions et la validation.
INFLATION_MIN, INFLATION_MAX = -50.0, 1000.0


def transformer(nom: str, valeurs):
    if nom == "inflation":
        return 100 * np.log1p(np.clip(np.asarray(valeurs, dtype=float), INFLATION_MIN, INFLATION_MAX) / 100)
    return np.asarray(valeurs, dtype=float)


def inverser(nom: str, valeurs):
    if nom == "inflation":
        return np.clip(100 * np.expm1(np.minimum(np.asarray(valeurs, dtype=float), 1e3) / 100), INFLATION_MIN, INFLATION_MAX)
    return np.asarray(valeurs, dtype=float)


def bornes_transformees() -> tuple[np.ndarray, np.ndarray]:
    """Bornes de chaque variable dans l'espace du modèle (± inf hors inflation)."""
    bas = np.array([transformer(n, INFLATION_MIN) if n == "inflation" else -np.inf for n in NOMS], dtype=float)
    haut = np.array([transformer(n, INFLATION_MAX) if n == "inflation" else np.inf for n in NOMS], dtype=float)
    return bas, haut


def _dernier_millesime_fmi(dossier: Path) -> Path | None:
    fichiers = sorted(dossier.glob("fmi_weo_*.parquet"))
    return fichiers[-1] if fichiers else None


def charger_panel(dossier_propre: Path) -> pd.DataFrame:
    """Panel (iso3, annee) × variables, en unités d'origine.

    Banque mondiale en priorité ; les trous sont comblés par les valeurs observées du FMI.
    """
    morceaux = []
    fichier_bm = dossier_propre / "banque_mondiale.parquet"
    if fichier_bm.exists():
        bm = pd.read_parquet(fichier_bm)
        correspondance = {v.code_bm: v.nom for v in VARIABLES}
        bm = bm[bm["indicateur"].isin(correspondance)].assign(variable=lambda d: d["indicateur"].map(correspondance))
        morceaux.append(bm.assign(priorite=0))
    fichier_fmi = _dernier_millesime_fmi(dossier_propre)
    if fichier_fmi is not None:
        fmi = pd.read_parquet(fichier_fmi)
        correspondance = {v.code_fmi: v.nom for v in VARIABLES}
        fmi = fmi[~fmi["est_prevision"] & fmi["indicateur"].isin(correspondance)]
        fmi = fmi.assign(variable=lambda d: d["indicateur"].map(correspondance))
        morceaux.append(fmi.assign(priorite=1))
    if not morceaux:
        raise FileNotFoundError(
            f"Aucune donnée dans {dossier_propre}. Lancez d'abord « python -m simulateur.collecte » "
            "ou utilisez l'option --demo."
        )
    long = pd.concat(morceaux, ignore_index=True).sort_values("priorite")
    long = long.drop_duplicates(["iso3", "annee", "variable"], keep="first")
    panel = long.pivot_table(index=["iso3", "annee"], columns="variable", values="valeur", aggfunc="first")
    panel = panel.reindex(columns=NOMS).sort_index()
    panel["inflation"] = panel["inflation"].clip(INFLATION_MIN, INFLATION_MAX)
    return panel


def previsions_fmi(dossier_propre: Path) -> pd.DataFrame:
    """Prévisions officielles du FMI (dernier millésime), pour comparaison."""
    fichier = _dernier_millesime_fmi(dossier_propre)
    if fichier is None:
        return pd.DataFrame(columns=["iso3", "annee", "variable", "valeur"])
    fmi = pd.read_parquet(fichier)
    correspondance = {v.code_fmi: v.nom for v in TOUTES_VARIABLES}
    fmi = fmi[fmi["est_prevision"] & fmi["indicateur"].isin(correspondance)]
    return fmi.assign(variable=fmi["indicateur"].map(correspondance))[["iso3", "annee", "variable", "valeur"]]


def paires_consecutives(serie: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """À partir du panel d'un pays (index = année, variables transformées), renvoie (Y_t, Y_{t-1}, t)
    pour les seules années où t et t-1 sont complètes. Les trous ne créent pas de fausses transitions."""
    complet = serie.dropna()
    annees = complet.index.to_numpy()
    valeurs = complet.to_numpy(dtype=float)
    garde = np.flatnonzero(np.diff(annees) == 1)
    return valeurs[garde + 1], valeurs[garde], annees[garde + 1]


def panel_transforme(panel: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({nom: transformer(nom, panel[nom]) for nom in NOMS}, index=panel.index)
