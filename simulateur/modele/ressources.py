"""Ressources rares et matières premières : exposition des pays, indice de prix, simulation des prix.

L'indice de « termes de l'échange matières premières » d'un pays, pour l'année t, vaut :
    TE_t = 100 × Σ_c  w_c × Δ log(prix_c,t)
où w_c est la part de la matière c dans les exportations de biens du pays. Une hausse de 10 %
de tous les prix d'un pays exportant 80 % de matières premières donne TE ≈ 8.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Matiere:
    libelle: str
    groupe: str  # "energie", "metaux", "metaux_precieux", "agriculture", "engrais"
    volatilite_defaut: float  # écart-type annuel de Δ log(prix), utilisé faute d'historique


MATIERES: dict[str, Matiere] = {
    "petrole": Matiere("Pétrole brut", "energie", 0.30),
    "gaz": Matiere("Gaz naturel", "energie", 0.40),
    "charbon": Matiere("Charbon", "energie", 0.35),
    "uranium": Matiere("Uranium", "energie", 0.30),
    "or": Matiere("Or", "metaux_precieux", 0.15),
    "platine": Matiere("Platine", "metaux_precieux", 0.20),
    "cuivre": Matiere("Cuivre", "metaux", 0.22),
    "cobalt": Matiere("Cobalt", "metaux", 0.40),
    "bauxite": Matiere("Bauxite / aluminium", "metaux", 0.18),
    "minerai_fer": Matiere("Minerai de fer", "metaux", 0.30),
    "manganese": Matiere("Manganèse", "metaux", 0.30),
    "lithium": Matiere("Lithium", "metaux", 0.50),
    "diamant": Matiere("Diamants", "metaux_precieux", 0.20),
    "phosphate": Matiere("Phosphates", "engrais", 0.30),
    "cacao": Matiere("Cacao", "agriculture", 0.25),
    "cafe": Matiere("Café", "agriculture", 0.25),
    "coton": Matiere("Coton", "agriculture", 0.22),
}

# Parts approximatives des exportations de biens (ordres de grandeur, début des années 2020).
# ⚠️ VALEURS INDICATIVES, utilisées seulement à défaut de données UN Comtrade
# (`python -m simulateur.collecte --source comtrade`, qui écrit data/propre/expositions.csv).
# Le reste (1 − Σ w) correspond aux exportations non modélisées (manufactures, produits agricoles
# non suivis comme le thé, le tabac, la noix de cajou, la vanille ou le poisson…).
EXPOSITIONS_INDICATIVES: dict[str, dict[str, float]] = {
    # Pays pilotes
    "CIV": {"cacao": 0.40, "petrole": 0.12, "or": 0.08, "coton": 0.03},
    "BFA": {"or": 0.75, "coton": 0.08},
    "NGA": {"petrole": 0.80, "gaz": 0.10},
    "COD": {"cuivre": 0.60, "cobalt": 0.25},
    "ZAF": {"platine": 0.12, "or": 0.08, "charbon": 0.08, "minerai_fer": 0.07, "manganese": 0.03},
    "ETH": {"cafe": 0.30, "or": 0.08},
    "MAR": {"phosphate": 0.20},
    "GIN": {"bauxite": 0.45, "or": 0.40},
    # Afrique du Nord
    "DZA": {"petrole": 0.55, "gaz": 0.35},
    "EGY": {"petrole": 0.12, "gaz": 0.10, "or": 0.08},
    "LBY": {"petrole": 0.90, "gaz": 0.05},
    "SDN": {"or": 0.45, "petrole": 0.10},
    "TUN": {"petrole": 0.05, "phosphate": 0.05},
    # Afrique de l'Ouest
    "BEN": {"coton": 0.35},
    "CPV": {},
    "GMB": {},
    "GHA": {"or": 0.45, "petrole": 0.20, "cacao": 0.15},
    "GNB": {},
    "LBR": {"minerai_fer": 0.25, "or": 0.25},
    "MLI": {"or": 0.75, "coton": 0.08},
    "MRT": {"minerai_fer": 0.35, "or": 0.25},
    "NER": {"uranium": 0.25, "or": 0.35, "petrole": 0.10},
    "SEN": {"or": 0.15, "phosphate": 0.10, "petrole": 0.10},
    "SLE": {"minerai_fer": 0.25, "diamant": 0.10, "or": 0.05},
    "TGO": {"phosphate": 0.10, "coton": 0.03},
    # Afrique centrale
    "AGO": {"petrole": 0.90, "gaz": 0.03, "diamant": 0.05},
    "CMR": {"petrole": 0.40, "cacao": 0.15, "coton": 0.05},
    "CAF": {"or": 0.20, "diamant": 0.10},
    "TCD": {"petrole": 0.75, "or": 0.10},
    "COG": {"petrole": 0.80},
    "GNQ": {"petrole": 0.70, "gaz": 0.20},
    "GAB": {"petrole": 0.65, "manganese": 0.20},
    "STP": {"cacao": 0.60},
    # Afrique de l'Est
    "BDI": {"or": 0.35, "cafe": 0.25},
    "COM": {},
    "DJI": {},
    "ERI": {"cuivre": 0.40, "or": 0.20},
    "KEN": {"cafe": 0.05},
    "MDG": {"cobalt": 0.04},
    "MWI": {},
    "MUS": {},
    "MOZ": {"charbon": 0.25, "gaz": 0.15, "bauxite": 0.20},
    "RWA": {"or": 0.25, "cafe": 0.10},
    "SYC": {},
    "SOM": {},
    "SSD": {"petrole": 0.90},
    "TZA": {"or": 0.40},
    "UGA": {"or": 0.35, "cafe": 0.20},
    "ZMB": {"cuivre": 0.70, "cobalt": 0.02},
    "ZWE": {"or": 0.25, "platine": 0.25, "diamant": 0.05},
    # Afrique australe
    "BWA": {"diamant": 0.80, "cuivre": 0.05},
    "SWZ": {},
    "LSO": {"diamant": 0.30},
    "NAM": {"diamant": 0.25, "uranium": 0.15, "cuivre": 0.10, "or": 0.08},
}
EXPOSITIONS = EXPOSITIONS_INDICATIVES  # compatibilité


def charger_expositions(dossier_propre: Path) -> tuple[dict[str, dict[str, float]], str]:
    """Expositions par pays : parts calculées sur UN Comtrade quand elles existent
    (`expositions.csv` : iso3, matiere, part, annee), table indicative sinon."""
    expositions = {iso3: dict(poids) for iso3, poids in EXPOSITIONS_INDICATIVES.items()}
    fichier = dossier_propre / "expositions.csv"
    if not fichier.exists():
        return expositions, "table indicative (pas de données UN Comtrade)"
    comtrade = pd.read_csv(fichier)
    comtrade = comtrade[comtrade["matiere"].isin(MATIERES)]
    for iso3, g in comtrade.groupby("iso3"):
        expositions[iso3] = {m: float(w) for m, w in zip(g["matiere"], g["part"]) if w > 0}
    nb = comtrade["iso3"].nunique()
    return expositions, f"UN Comtrade pour {nb} pays, table indicative pour {len(expositions) - nb} autres"


CORRELATION_MEME_GROUPE = 0.5
CORRELATION_AUTRES = 0.15
MIN_ANNEES_HISTORIQUE = 10


def charger_prix(dossiers: list[Path]) -> pd.DataFrame | None:
    """Lit `prix_matieres.csv` (colonnes : annee, matiere, prix) dans le premier dossier qui le contient.

    Renvoie un tableau large annee × matiere des log-prix, ou None si aucun fichier n'existe.
    Les noms de matières doivent être des clés de MATIERES ; les autres sont ignorés.
    """
    for dossier in dossiers:
        fichier = dossier / "prix_matieres.csv"
        if fichier.exists():
            prix = pd.read_csv(fichier)
            prix = prix[prix["matiere"].isin(MATIERES) & (prix["prix"] > 0)]
            large = prix.pivot_table(index="annee", columns="matiere", values="prix", aggfunc="mean")
            return np.log(large).sort_index()
    return None


def indice_termes_echange(log_prix: pd.DataFrame | None, expositions: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Indice TE par (iso3, annee). Une matière sans prix contribue 0 (pas d'information)."""
    if log_prix is None or log_prix.empty:
        return pd.DataFrame(columns=["iso3", "annee", "termes_echange"])
    variations = log_prix.diff()
    lignes = []
    for iso3, poids in expositions.items():
        disponibles = [c for c in poids if c in variations.columns]
        if not disponibles:
            continue
        contribution = sum(poids[c] * variations[c].fillna(0.0) for c in disponibles)
        for annee, valeur in (100 * contribution).iloc[1:].items():
            lignes.append({"iso3": iso3, "annee": int(annee), "termes_echange": float(valeur)})
    return pd.DataFrame(lignes)


def parametres_prix(log_prix: pd.DataFrame | None, matieres: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Volatilités (historiques si ≥ 10 ans de données, sinon par défaut) et matrice de corrélation
    (corrélations par défaut selon les groupes de matières)."""
    vols = []
    for c in matieres:
        vol = MATIERES[c].volatilite_defaut
        if log_prix is not None and c in log_prix.columns:
            d = log_prix[c].diff().dropna()
            if len(d) >= MIN_ANNEES_HISTORIQUE:
                vol = float(d.std())
        vols.append(vol)
    n = len(matieres)
    corr = np.full((n, n), CORRELATION_AUTRES)
    for i, a in enumerate(matieres):
        for j, b in enumerate(matieres):
            if MATIERES[a].groupe == MATIERES[b].groupe:
                corr[i, j] = CORRELATION_MEME_GROUPE
    np.fill_diagonal(corr, 1.0)
    return np.array(vols), corr


def simuler_indice(
    poids: dict[str, float],
    log_prix: pd.DataFrame | None,
    horizon: int,
    nb: int,
    rng: np.random.Generator,
    chocs_scenario: dict[str, float] | None = None,
    ddl: int = 5,
) -> np.ndarray:
    """Trajectoires de l'indice TE (nb × horizon). Les log-prix suivent une marche aléatoire sans
    dérive, à chocs de Student (les prix des matières connaissent des krachs et des envolées).

    `chocs_scenario[matiere] = variation en %` est appliquée la première année (ex. cobalt : -30).
    """
    if not any(c in MATIERES for c in poids):
        return np.zeros((nb, horizon))
    # Les prix de TOUTES les matières sont tirés, dans un ordre fixe : avec le même générateur,
    # deux pays voient ainsi les mêmes prix mondiaux (chocs communs, phase 7).
    matieres = sorted(MATIERES)
    vols, corr = parametres_prix(log_prix, matieres)
    L = np.linalg.cholesky(corr)
    z = rng.standard_normal((nb, horizon, len(matieres))) @ L.T
    w = rng.chisquare(ddl, (nb, horizon, 1)) / ddl
    dlog = z / np.sqrt(w) * np.sqrt((ddl - 2) / ddl) * vols
    for i, c in enumerate(matieres):
        if chocs_scenario and c in chocs_scenario:
            dlog[:, 0, i] += np.log1p(chocs_scenario[c] / 100)
    w_vec = np.array([poids.get(c, 0.0) for c in matieres])
    return 100 * dlog @ w_vec
