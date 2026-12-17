"""Backtesting hors échantillon : le modèle tient-il sa promesse de calibration à 90 % ?

Pour chaque année d'origine T, le modèle est ré-estimé avec les seules données ≤ T,
puis ses prévisions pour T+1…T+h sont confrontées aux valeurs réellement observées.

Indicateurs :
- couverture_90 : part des valeurs réelles dans l'intervalle [5 %, 95 %]. Cible : 0,90.
- couverture_50 : idem pour [25 %, 75 %]. Cible : 0,50.
- crps : erreur de la distribution entière (plus bas = meilleur). Pour une prévision
  ponctuelle, le CRPS se réduit à l'erreur absolue : on peut donc le comparer au modèle naïf.
- mae_naif : erreur absolue du modèle naïf « l'année prochaine = cette année ».
- gain_vs_naif : 1 − crps / mae_naif. Positif = le simulateur fait mieux que le naïf.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from simulateur.modele.dette import EVENEMENTS_DETTE, NOMS_DETTE
from simulateur.modele.donnees import NOMS
from simulateur.modele.exogenes import Contexte
from simulateur.modele.preparation import ajuster
from simulateur.modele.simulation import EVENEMENTS, simuler

# Un événement extrême par variable, pour le score de Brier (premier de la liste EVENEMENTS).
EVENEMENT_PAR_VARIABLE = {}
for _nom, _sens, _seuil, _libelle in EVENEMENTS + EVENEMENTS_DETTE:
    EVENEMENT_PAR_VARIABLE.setdefault(_nom, (_sens, _seuil, _libelle))


def _survient(valeurs, sens, seuil):
    valeurs = np.asarray(valeurs, dtype=float)
    return valeurs < seuil if sens == "<" else valeurs > seuil


def crps_echantillon(echantillon: np.ndarray, observe: float) -> float:
    """CRPS empirique : E|X − y| − ½ E|X − X'|, calcul exact en O(n log n)."""
    x = np.sort(echantillon)
    n = len(x)
    terme_1 = np.abs(x - observe).mean()
    poids = 2 * np.arange(1, n + 1) - n - 1
    terme_2 = (poids * x).sum() / n**2
    return float(terme_1 - terme_2)


def backtester(
    panel: pd.DataFrame,
    premiere_origine: int,
    derniere_origine: int | None = None,
    horizon: int = 1,
    nb_trajectoires: int = 2000,
    contexte: Contexte | None = None,
    **options,
) -> pd.DataFrame:
    """Renvoie une ligne par (origine, pays, horizon, variable) avec la prévision et la réalisation.

    Avec un contexte, les exogènes futures (prix, crises) sont SIMULÉES comme en conditions réelles :
    le modèle ne connaît pas à l'avance les coups d'État ni les krachs de l'année suivante."""
    annees = panel.index.get_level_values("annee")
    derniere_origine = derniere_origine or int(annees.max()) - 1
    # Réalisations : macro, plus dette et solde budgétaire quand le contexte les fournit (phase 9).
    complet = panel
    if contexte is not None and contexte.finances is not None and len(contexte.finances):
        complet = panel.join(contexte.finances, how="left")
    lignes = []
    for origine in range(premiere_origine, derniere_origine + 1):
        ctx = contexte.restreindre(origine) if contexte is not None else None
        try:
            modele = ajuster(panel, jusqu_a=origine, contexte=ctx, **options)
        except ValueError:
            continue
        passe = complet[complet.index.get_level_values("annee") <= origine]
        for iso3, post in modele.pays.items():
            if post.derniere_annee != origine:
                continue  # on ne prévoit qu'à partir d'une année d'origine complète
            exo = None
            if ctx is not None:
                exo = ctx.simuler(
                    iso3, origine, horizon, nb_trajectoires, np.random.default_rng([origine, zlib.crc32(iso3.encode())]),
                    rng_commun=np.random.default_rng(origine + 1), facteur=modele.facteur_commun,
                )
            traj = simuler(modele, iso3, horizon, nb_trajectoires, nb_parametres=200, graine=origine, exogenes=exo)
            variables = [(nom, traj[:, :, j]) for j, nom in enumerate(NOMS)]
            if modele.dette is not None:
                finances = modele.dette.simuler(
                    iso3, origine, traj[:, :, NOMS.index("croissance")], traj[:, :, NOMS.index("inflation")],
                    exo[:, :, 1] if exo is not None else None, np.random.default_rng([origine, 9]),
                )
                if finances is not None:
                    variables += [(nom, finances[:, :, j]) for j, nom in enumerate(NOMS_DETTE)]
            historique = passe.loc[iso3]
            for h in range(1, horizon + 1):
                cible = (iso3, origine + h)
                if cible not in complet.index:
                    continue
                for nom, echantillons in variables:
                    observe = complet.loc[cible, nom]
                    depart = complet.loc[(iso3, origine), nom]
                    if pd.isna(observe) or pd.isna(depart):
                        continue
                    ech = echantillons[:, h - 1]
                    q05, q25, q50, q75, q95 = np.quantile(ech, [0.05, 0.25, 0.5, 0.75, 0.95])
                    passe_var = historique[nom].dropna()
                    sens, seuil, libelle = EVENEMENT_PAR_VARIABLE[nom]
                    lignes.append(
                        {
                            "origine": origine,
                            "iso3": iso3,
                            "horizon": h,
                            "variable": nom,
                            "observe": observe,
                            "q05": q05,
                            "q25": q25,
                            "mediane": q50,
                            "q75": q75,
                            "q95": q95,
                            # PIT : rang de la réalisation dans la distribution prévue (uniforme si calibré).
                            "pit": float((ech < observe).mean()),
                            "dans_90": q05 <= observe <= q95,
                            "dans_50": q25 <= observe <= q75,
                            "crps": crps_echantillon(ech, observe),
                            "erreur_mediane": abs(observe - q50),
                            "erreur_naif": abs(observe - depart),
                            "erreur_moyenne_hist": abs(observe - passe_var.mean()),
                            "evenement": libelle,
                            "p_evenement": float(_survient(ech, sens, seuil).mean()),
                            "p_climatologie": float(_survient(passe_var, sens, seuil).mean()),
                            "obs_evenement": bool(_survient(observe, sens, seuil)),
                        }
                    )
    return pd.DataFrame(lignes)


def synthese(resultats: pd.DataFrame) -> pd.DataFrame:
    if resultats.empty:
        return pd.DataFrame()
    s = resultats.groupby(["variable", "horizon"]).agg(
        nb_previsions=("observe", "size"),
        couverture_90=("dans_90", "mean"),
        couverture_50=("dans_50", "mean"),
        crps=("crps", "mean"),
        mae_naif=("erreur_naif", "mean"),
    )
    s["gain_vs_naif"] = 1 - s["crps"] / s["mae_naif"]
    return s.round(3).reset_index()
