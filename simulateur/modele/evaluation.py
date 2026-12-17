"""Phase 4 : évaluation approfondie des prévisions issues du backtesting.

Toutes les fonctions prennent le détail produit par `validation.backtester` (une ligne par
prévision : origine, pays, horizon, variable, réalisation, quantiles, PIT, CRPS…).

Prudence statistique : les prévisions ne sont pas indépendantes (horizons qui se chevauchent,
chocs communs à tous les pays comme 2020). Le test binomial suppose l'indépendance et serait
trop sévère. Depuis la phase 7, le verdict repose sur un test « par grappes » : les prévisions
d'une même année cible forment un bloc, et l'incertitude est mesurée sur la variabilité entre
années. Une seule mauvaise année (2020) pèse alors pour ce qu'elle est : une année.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

NIVEAUX = np.round(np.arange(0.1, 1.0, 0.1), 2)  # 10 %, 20 %… 90 %
SEUIL_P_VALEUR = 0.05


# --- Calibration ---------------------------------------------------------------------------


def couverture_par_niveau(detail: pd.DataFrame, par: list[str] | None = None) -> pd.DataFrame:
    """Couverture empirique des intervalles centrés de 10 % à 90 %, calculée à partir du PIT :
    la réalisation est dans l'intervalle à α % si |PIT − 0,5| ≤ α/2."""
    par = par or ["variable"]
    lignes = []
    for cles, groupe in detail.groupby(par):
        cles = cles if isinstance(cles, tuple) else (cles,)
        ecart = (groupe["pit"] - 0.5).abs()
        for niveau in NIVEAUX:
            lignes.append(dict(zip(par, cles)) | {"niveau": niveau, "couverture": float((ecart <= niveau / 2).mean())})
    return pd.DataFrame(lignes)


def tester_couverture(dans: pd.Series, niveau: float = 0.9) -> tuple[float, float]:
    """Test binomial (Kupiec) : la couverture observée est-elle compatible avec le niveau annoncé ?
    Renvoie (couverture, p-valeur bilatérale)."""
    n, k = len(dans), int(dans.sum())
    if n == 0:
        return math.nan, math.nan
    return k / n, float(stats.binomtest(k, n, niveau).pvalue)


GRAPPES_MIN = 8  # années distinctes nécessaires pour le test par grappes


def tester_couverture_grappes(dans: pd.Series, grappes: pd.Series, niveau: float = 0.9) -> tuple[float, float]:
    """Test de couverture robuste aux chocs communs : variance de la couverture moyenne estimée
    par grappes (années cibles), jamais plus petite que celle du test binomial. Renvoie
    (couverture, p-valeur bilatérale) ; repli sur le test binomial avec trop peu de grappes."""
    dans = dans.astype(float)
    n = len(dans)
    if n == 0 or grappes.nunique() < GRAPPES_MIN:
        return tester_couverture(dans.astype(bool), niveau)
    couverture = float(dans.mean())
    g = grappes.nunique()
    sommes = (dans - couverture).groupby(grappes.to_numpy()).sum()
    variance = float((sommes**2).sum()) / n**2 * g / (g - 1)
    variance = max(variance, niveau * (1 - niveau) / n)
    z = (couverture - niveau) / math.sqrt(variance)
    return couverture, float(2 * stats.norm.sf(abs(z)))


def _grappes(groupe: pd.DataFrame) -> pd.Series | None:
    if {"origine", "horizon"} <= set(groupe.columns):
        return groupe["origine"] + groupe["horizon"]
    return None


def _tester(groupe: pd.DataFrame, colonne: str = "dans_90") -> tuple[float, float]:
    grappes = _grappes(groupe)
    if grappes is None:
        return tester_couverture(groupe[colonne])
    return tester_couverture_grappes(groupe[colonne], grappes)


def _verdict(couverture: float, p: float) -> str:
    if math.isnan(p):
        return "—"
    if p >= SEUIL_P_VALEUR:
        return "conforme"
    return "trop étroit" if couverture < 0.9 else "trop large"


def tableau_calibration(detail: pd.DataFrame, par: list[str]) -> pd.DataFrame:
    """Couverture à 90 %, p-valeur du test, largeur moyenne de l'intervalle et verdict."""
    lignes = []
    for cles, groupe in detail.groupby(par):
        cles = cles if isinstance(cles, tuple) else (cles,)
        couverture, p = _tester(groupe)
        p_binomial = tester_couverture(groupe["dans_90"])[1]
        lignes.append(
            dict(zip(par, cles))
            | {
                "nb_previsions": len(groupe),
                "couverture_90": round(couverture, 3),
                "p_valeur": round(p, 3),
                "p_valeur_binomiale": round(p_binomial, 3),
                "verdict": _verdict(couverture, p),
                "couverture_50": round(groupe["dans_50"].mean(), 3),
                "largeur_90": round((groupe["q95"] - groupe["q05"]).mean(), 2),
            }
        )
    return pd.DataFrame(lignes)


def couverture_par_annee(detail: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Couverture à 90 % par année cible (une colonne par variable) : révèle les années de choc
    commun, où presque tous les pays sortent en même temps de leur intervalle."""
    d = detail[detail["horizon"] == horizon].assign(annee_cible=lambda x: x["origine"] + x["horizon"])
    if d.empty:
        return pd.DataFrame()
    t = d.pivot_table(index="annee_cible", columns="variable", values="dans_90", aggfunc="mean")
    t["nb_pays"] = d.groupby("annee_cible")["iso3"].nunique()
    return t.round(2).reset_index()


def histogramme_pit(detail: pd.DataFrame, nb_classes: int = 10) -> pd.DataFrame:
    """Part des réalisations dans chaque décile du PIT (0,1 partout si calibré). Un U signale des
    intervalles trop étroits, une cloche des intervalles trop larges, une pente un biais."""
    bornes = np.linspace(0, 1, nb_classes + 1)
    lignes = []
    for variable, groupe in detail.groupby("variable"):
        comptes, _ = np.histogram(groupe["pit"].clip(0, 1 - 1e-9), bornes)
        for i, c in enumerate(comptes):
            lignes.append({"variable": variable, "classe": i, "debut": bornes[i], "part": c / len(groupe)})
    return pd.DataFrame(lignes)


# --- Précision ------------------------------------------------------------------------------


def tableau_precision(detail: pd.DataFrame) -> pd.DataFrame:
    """CRPS du simulateur face aux erreurs absolues des références (plus bas = meilleur).
    Le CRPS d'une prévision ponctuelle est son erreur absolue : les colonnes sont comparables."""
    t = detail.groupby(["variable", "horizon"]).agg(
        crps=("crps", "mean"),
        erreur_mediane=("erreur_mediane", "mean"),
        naif=("erreur_naif", "mean"),
        moyenne_historique=("erreur_moyenne_hist", "mean"),
    )
    t["gain_vs_naif"] = 1 - t["crps"] / t["naif"]
    t["gain_vs_moyenne"] = 1 - t["crps"] / t["moyenne_historique"]
    return t.round(3).reset_index()


# --- Événements extrêmes --------------------------------------------------------------------


def score_brier(detail: pd.DataFrame) -> pd.DataFrame:
    """Score de Brier des probabilités d'événements, comparé à la « climatologie » (fréquence passée
    de l'événement dans le pays). Score de compétence > 0 : le simulateur apporte de l'information.

    `ecart_fiabilite` : écart moyen, en points de probabilité, entre la probabilité annoncée et la
    fréquence observée, par tranches de 10 % (pondéré par le nombre de prévisions). 0 = parfait ;
    au-delà de 5 points, les probabilités sont à corriger avant d'être publiées."""
    lignes = []
    for (evenement, horizon), g in detail.groupby(["evenement", "horizon"]):
        y = g["obs_evenement"].astype(float)
        bs = float(((g["p_evenement"] - y) ** 2).mean())
        bs_clim = float(((g["p_climatologie"] - y) ** 2).mean())
        lignes.append(
            {
                "evenement": evenement,
                "horizon": horizon,
                "nb_previsions": len(g),
                "frequence_observee": round(y.mean(), 3),
                "probabilite_moyenne": round(g["p_evenement"].mean(), 3),
                "brier": round(bs, 4),
                "brier_climatologie": round(bs_clim, 4),
                "competence": round(1 - bs / bs_clim, 3) if bs_clim > 0 else math.nan,
                "ecart_fiabilite": round(ecart_fiabilite(g["p_evenement"], y), 3),
            }
        )
    return pd.DataFrame(lignes)


def ecart_fiabilite(p: pd.Series, y: pd.Series, nb_classes: int = 10) -> float:
    classes = np.clip((np.asarray(p) * nb_classes).astype(int), 0, nb_classes - 1)
    t = pd.DataFrame({"p": np.asarray(p), "y": np.asarray(y, dtype=float), "c": classes}).groupby("c")
    ecarts = (t["p"].mean() - t["y"].mean()).abs()
    return float((ecarts * t.size()).sum() / len(p)) if len(p) else math.nan


def fiabilite(detail: pd.DataFrame, nb_classes: int = 5) -> pd.DataFrame:
    """Diagramme de fiabilité : quand le modèle annonce p %, l'événement survient-il p % du temps ?"""
    bornes = np.linspace(0, 1, nb_classes + 1)
    d = detail.assign(classe=np.clip(np.digitize(detail["p_evenement"], bornes[1:-1]), 0, nb_classes - 1))
    t = d.groupby(["evenement", "classe"]).agg(
        nb=("obs_evenement", "size"), probabilite_annoncee=("p_evenement", "mean"), frequence=("obs_evenement", "mean")
    )
    return t.reset_index()


def episodes_extremes(detail: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Pour chaque événement réellement survenu : quelle probabilité le modèle lui donnait-il
    l'année précédente, et la réalisation était-elle dans l'intervalle à 90 % ?"""
    d = detail[(detail["horizon"] == horizon) & detail["obs_evenement"]]
    colonnes = ["iso3", "variable", "evenement", "origine", "observe", "q05", "mediane", "q95",
                "p_evenement", "p_climatologie", "dans_90"]
    return d.assign(annee=d["origine"] + horizon)[["annee", *colonnes]].sort_values(["evenement", "annee", "iso3"])


# --- Recalibration --------------------------------------------------------------------------


def _score_conforme(d: pd.DataFrame) -> pd.Series:
    """Distance de la réalisation à la médiane, en unités de demi-intervalle à 90 % (côté concerné).
    Score ≤ 1 : dans l'intervalle d'origine ; ≤ f : dans l'intervalle élargi d'un facteur f."""
    haut = (d["observe"] - d["mediane"]) / (d["q95"] - d["mediane"]).clip(lower=1e-9)
    bas = (d["mediane"] - d["observe"]) / (d["mediane"] - d["q05"]).clip(lower=1e-9)
    return np.where(d["observe"] >= d["mediane"], haut, bas)


# Resserrer est plus risqué qu'élargir : un facteur < 1 estimé sur une période calme a fait tomber
# la couverture à 84 % sur la période suivante (démo, phase 8). On ne resserre donc qu'avec une
# marge : l'intervalle doit contenir 93 % des réalisations passées, pas seulement 90 %, et on ne
# resserre que si l'excès de largeur est statistiquement net (verdict « trop large »). Sur les
# données réelles, resserrer une inflation couverte à 93 % (écart non significatif) la faisait tomber à 84 %.
MARGE_RESSERREMENT = 0.03


def facteurs_recalibration(detail: pd.DataFrame, niveau: float = 0.9) -> pd.DataFrame:
    """Facteur d'élargissement ou de resserrement par variable et horizon, par la méthode conforme :
    quantile ⌈(n+1)·niveau⌉/n des scores. Garantit une couverture ≥ niveau sur des données
    échangeables avec la période d'estimation."""

    def quantile_conforme(scores, q):
        return float(scores[min(math.ceil((len(scores) + 1) * q), len(scores)) - 1])

    lignes = []
    for (variable, horizon), g in detail.groupby(["variable", "horizon"]):
        scores = np.sort(_score_conforme(g))
        n = len(scores)
        facteur = quantile_conforme(scores, niveau)
        if facteur < 1:
            trop_large = _verdict(*_tester(g)) == "trop large" if "dans_90" in g.columns else True
            facteur = min(quantile_conforme(scores, min(niveau + MARGE_RESSERREMENT, 1.0)), 1.0) if trop_large else 1.0
        ligne = {"variable": variable, "horizon": horizon, "nb": n, "facteur": round(facteur, 3)}
        if {"p_evenement", "obs_evenement", "evenement"} <= set(g.columns):
            a, b = ajuster_platt(g["p_evenement"], g["obs_evenement"])
            ligne |= {"evenement": g["evenement"].iloc[0], "proba_a": round(a, 4), "proba_b": round(b, 4)}
        lignes.append(ligne)
    return pd.DataFrame(lignes)


# --- Recalibration des probabilités d'événements (phase 8) -----------------------------------
#
# Méthode de Platt : p' = σ(a + b·logit p). b < 1 rend les probabilités moins tranchées
# (modèle trop sûr de lui), a corrige un biais d'ensemble. A priori : a ~ N(0, 1), b ~ N(1, 0,5),
# pour rester prudent avec peu d'observations.

P_MIN = 0.005


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), P_MIN, 1 - P_MIN)
    return np.log(p / (1 - p))


def ajuster_platt(p: pd.Series, y: pd.Series) -> tuple[float, float]:
    from scipy.optimize import minimize

    x, y = _logit(p), np.asarray(y, dtype=float)
    if len(x) < 30 or y.min() == y.max():
        return 0.0, 1.0

    def perte(theta):
        z = theta[0] + theta[1] * x
        return np.sum(np.logaddexp(0, z) - y * z) + theta[0] ** 2 / 2 + (theta[1] - 1) ** 2 / (2 * 0.25)

    return tuple(float(v) for v in minimize(perte, [0.0, 1.0], method="BFGS").x)


def appliquer_platt(p, a: float, b: float) -> np.ndarray:
    return 1 / (1 + np.exp(-(a + b * _logit(p))))


def evaluer_recalibration_probabilites(detail: pd.DataFrame, annee_coupure: int) -> pd.DataFrame:
    """Correction estimée sur les origines < coupure, testée sur les origines ≥ coupure."""
    apprentissage = detail[detail["origine"] < annee_coupure]
    test = detail[detail["origine"] >= annee_coupure]
    lignes = []
    for (evenement, horizon), g in test.groupby(["evenement", "horizon"]):
        a_ = apprentissage[(apprentissage["evenement"] == evenement) & (apprentissage["horizon"] == horizon)]
        if a_.empty:
            continue
        a, b = ajuster_platt(a_["p_evenement"], a_["obs_evenement"])
        y = g["obs_evenement"].astype(float)
        apres = appliquer_platt(g["p_evenement"], a, b)
        lignes.append({
            "evenement": evenement, "horizon": horizon, "nb_test": len(g), "a": round(a, 3), "b": round(b, 3),
            "brier_avant": round(float(((g["p_evenement"] - y) ** 2).mean()), 4),
            "brier_apres": round(float(((apres - y) ** 2).mean()), 4),
            "ecart_fiabilite_avant": round(ecart_fiabilite(g["p_evenement"], y), 3),
            "ecart_fiabilite_apres": round(ecart_fiabilite(pd.Series(apres), y), 3),
        })
    return pd.DataFrame(lignes)


def filtrer_platt(facteurs: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Ne garde la correction des probabilités que là où elle a amélioré le score de Brier hors
    échantillon. Ailleurs, les probabilités restent celles du modèle (a = 0, b = 1 implicites)."""
    if test.empty or "proba_a" not in facteurs.columns:
        return facteurs.assign(proba_a=np.nan, proba_b=np.nan) if "proba_a" in facteurs.columns else facteurs
    utiles = set(map(tuple, test.loc[test["brier_apres"] < test["brier_avant"], ["evenement", "horizon"]].to_numpy()))
    garde = facteurs.apply(lambda r: (r["evenement"], r["horizon"]) in utiles, axis=1)
    sortie = facteurs.copy()
    sortie.loc[~garde, ["proba_a", "proba_b"]] = np.nan
    return sortie


def appliquer_recalibration_probabilites(
    brutes: pd.DataFrame, elargies: pd.DataFrame, facteurs: pd.DataFrame, premiere_annee: int
) -> pd.DataFrame:
    """Probabilités finales : pour les événements mesurés au backtest, probabilités brutes corrigées
    par Platt (horizon de la ligne, ou le plus long disponible) ; pour les autres (inflation > 50 %,
    crises), probabilités des trajectoires élargies. « Au moins une année » : correction du plus long
    horizon, et jamais moins que la probabilité corrigée d'une année isolée."""
    if "proba_a" not in facteurs.columns:
        return elargies
    sortie = elargies.copy()
    for evenement, f in facteurs.groupby("evenement"):
        f = f.set_index("horizon").sort_index()
        f[["proba_a", "proba_b"]] = f[["proba_a", "proba_b"]].fillna({"proba_a": 0.0, "proba_b": 1.0})
        if (f["proba_a"] == 0).all() and (f["proba_b"] == 1).all():
            continue
        annuel = brutes["evenement"] == evenement
        periode = brutes["evenement"] == f"{evenement}, au moins une année"
        max_annuel = 0.0
        for i in brutes.index[annuel]:
            h = int(brutes.at[i, "annee"]) - premiere_annee + 1
            ligne = f.loc[h] if h in f.index else f.iloc[-1]
            p = float(appliquer_platt(brutes.at[i, "probabilite"], ligne["proba_a"], ligne["proba_b"]))
            sortie.at[i, "probabilite"] = p
            max_annuel = max(max_annuel, p)
        for i in brutes.index[periode]:
            p = float(appliquer_platt(brutes.at[i, "probabilite"], f.iloc[-1]["proba_a"], f.iloc[-1]["proba_b"]))
            sortie.at[i, "probabilite"] = max(p, max_annuel)
    return sortie


def evaluer_recalibration(detail: pd.DataFrame, annee_coupure: int) -> pd.DataFrame:
    """Facteurs estimés sur les origines < coupure, testés sur les origines ≥ coupure (hors échantillon)."""
    apprentissage = detail[detail["origine"] < annee_coupure]
    test = detail[detail["origine"] >= annee_coupure]
    if apprentissage.empty or test.empty:
        return pd.DataFrame()
    facteurs = facteurs_recalibration(apprentissage).set_index(["variable", "horizon"])["facteur"]
    lignes = []
    for (variable, horizon), g in test.groupby(["variable", "horizon"]):
        if (variable, horizon) not in facteurs.index:
            continue
        f = facteurs[(variable, horizon)]
        apres = _score_conforme(g) <= f
        avant, p_avant = _tester(g)
        couverture_apres, p_apres = _tester(g.assign(dans_90=apres))
        lignes.append(
            {
                "variable": variable,
                "horizon": horizon,
                "facteur": f,
                "nb_test": len(g),
                "couverture_avant": round(avant, 3),
                "verdict_avant": _verdict(avant, p_avant),
                "couverture_apres": round(couverture_apres, 3),
                "verdict_apres": _verdict(couverture_apres, p_apres),
            }
        )
    return pd.DataFrame(lignes)


def appliquer_recalibration(trajectoires: np.ndarray, facteurs: pd.DataFrame, noms: list[str]) -> np.ndarray:
    """Élargit chaque distribution simulée autour de sa médiane (trajectoires × horizon × variables).
    Horizon au-delà des facteurs estimés : on réutilise le facteur du plus long horizon disponible."""
    sortie = trajectoires.copy()
    for j, nom in enumerate(noms):
        f_var = facteurs[facteurs["variable"] == nom].set_index("horizon")["facteur"]
        if f_var.empty:
            continue
        for h in range(trajectoires.shape[1]):
            f = f_var.get(h + 1, f_var.iloc[-1])
            mediane = np.median(trajectoires[:, h, j])
            sortie[:, h, j] = mediane + f * (trajectoires[:, h, j] - mediane)
    return sortie


# --- Comparaisons ---------------------------------------------------------------------------


def comparer_variantes(details: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compare plusieurs variantes du modèle (ex. phase 2 seule vs phase 3) sur les MÊMES prévisions."""
    cles = ["origine", "iso3", "horizon", "variable"]
    communs = None
    for d in details.values():
        index = d.set_index(cles).index
        communs = index if communs is None else communs.intersection(index)
    lignes = []
    for nom, d in details.items():
        d = d.set_index(cles).loc[communs].reset_index()
        for variable, g in d.groupby("variable"):
            couverture, p = _tester(g)
            lignes.append(
                {
                    "variante": nom,
                    "variable": variable,
                    "nb_previsions": len(g),
                    "couverture_90": round(couverture, 3),
                    "verdict": _verdict(couverture, p),
                    "crps": round(g["crps"].mean(), 3),
                    "erreur_mediane": round(g["erreur_mediane"].mean(), 3),
                }
            )
    return pd.DataFrame(lignes)


def charger_previsions_fmi_historiques(dossier_propre: Path) -> pd.DataFrame:
    """Prévisions passées du FMI pour comparaison, à partir des millésimes conservés par la phase 1
    (`fmi_weo_AAAA-MM-JJ.parquet`). La prévision retenue pour (pays, année cible, variable) est la
    plus ancienne publiée pendant l'année cible elle-même ou avant : c'est ce que le FMI savait
    au plus tôt. Avertissement : un millésime d'avril dispose déjà de quelques mois d'information
    de l'année cible, ce qui avantage le FMI dans la comparaison."""
    from simulateur.modele.donnees import TOUTES_VARIABLES

    correspondance = {v.code_fmi: v.nom for v in TOUTES_VARIABLES}
    morceaux = []
    for fichier in sorted(dossier_propre.glob("fmi_weo_*.parquet")):
        t = pd.read_parquet(fichier)
        t = t[t["est_prevision"] & t["indicateur"].isin(correspondance)]
        morceaux.append(t.assign(variable=t["indicateur"].map(correspondance)))
    if not morceaux:
        return pd.DataFrame(columns=["iso3", "annee", "variable", "prevision_fmi", "millesime"])
    t = pd.concat(morceaux)
    t["annee_millesime"] = pd.to_datetime(t["millesime"]).dt.year
    t = t[t["annee_millesime"] <= t["annee"]].sort_values("millesime")
    t = t.drop_duplicates(["iso3", "annee", "variable"], keep="first")
    return t.rename(columns={"valeur": "prevision_fmi"})[["iso3", "annee", "variable", "prevision_fmi", "millesime"]]


def comparer_fmi(detail: pd.DataFrame, previsions_fmi: pd.DataFrame) -> pd.DataFrame:
    """Erreur absolue de la médiane du simulateur et de la prévision du FMI, sur les cas communs."""
    if previsions_fmi.empty:
        return pd.DataFrame()
    d = detail[detail["horizon"] == 1].assign(annee=lambda x: x["origine"] + 1)
    d = d.merge(previsions_fmi, on=["iso3", "annee", "variable"])
    if d.empty:
        return pd.DataFrame()
    d["erreur_fmi"] = (d["observe"] - d["prevision_fmi"]).abs()
    t = d.groupby("variable").agg(
        nb=("observe", "size"), erreur_simulateur=("erreur_mediane", "mean"), crps_simulateur=("crps", "mean"),
        erreur_fmi=("erreur_fmi", "mean"),
    )
    t["gain_vs_fmi"] = 1 - t["crps_simulateur"] / t["erreur_fmi"]
    return t.round(3).reset_index()
