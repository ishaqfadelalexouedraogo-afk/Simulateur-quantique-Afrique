"""Chocs communs à tout le continent (phase 7).

Problème : jusqu'ici, les chocs de chaque pays étaient tirés indépendamment. Or certaines
années frappent tous les pays à la fois (2009, 2020, l'inflation de 2022). Le modèle ignorait
ces années-là : en 2020, la croissance de la plupart des pays est sortie de son intervalle à 90 %.

Méthode, en deux étapes :
1. Le modèle est estimé une première fois. Pour chaque année, la moyenne des surprises
   (résidus) de tous les pays donne le « facteur commun » de l'année : ce que le continent a
   subi ensemble. Pour un pays donné, on exclut ses propres résidus de la moyenne (sinon le
   pays s'expliquerait par lui-même).
2. Le facteur commun devient une variable exogène de plus. Chaque pays y a sa propre
   sensibilité (a priori : 1, c'est-à-dire « subit le choc moyen »), estimée comme les effets
   des prix et des crises politiques.

Pour la prévision, le facteur commun futur est inconnu : il est simulé selon deux régimes.
- Régime normal : chocs communs tirés parmi les années ordinaires passées (légèrement lissés),
  ce qui garde leur forme réelle, par exemple les poussées d'inflation mondiale (2008, 2022)
  plus fréquentes que les reflux.
- Crise continentale (rare) : un choc tiré parmi les crises passées du facteur (années où il
  dépasse SEUIL_CRISE écarts-types robustes), plus un choc par défaut pour ne pas dépendre
  d'un seul épisode. Probabilité annuelle estimée avec un a priori d'une crise tous les 20 ans.

Le même tirage du facteur (et des prix mondiaux des matières premières) est partagé par tous
les pays pour une trajectoire donnée : on peut ainsi calculer des probabilités jointes, comme
« au moins un tiers des pays en récession la même année ».
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from simulateur.modele.bvar import AprioriExogenes, BVARHierarchique, regresseurs
from simulateur.modele.donnees import NOMS

NOMS_FACTEURS = [f"commun_{nom}" for nom in NOMS]
SEUIL_CRISE = 3.5  # écarts-types robustes (3 donnerait une fausse alerte tous les ~4 historiques de 30 ans)
APRIORI_CRISE = (1.0, 19.0)  # Beta(a, b) : une crise continentale tous les 20 ans a priori
# Chocs par défaut d'une crise continentale (variables transformées : points de croissance,
# points de log-inflation × 100, points de PIB de compte courant) : une récession mondiale
# (ordre de grandeur de 2009/2020) et une flambée des prix alimentaires et énergétiques (2008, 2022).
CRISES_DEFAUT = np.array([[-3.5, 1.5, -1.5], [-0.5, 4.0, -0.8]])
LISSAGE = 0.5  # part de la variance du régime normal tirée d'une loi normale (le reste : années passées)
DISPERSION_CRISE = 0.3  # écart-type du log de l'amplitude d'une crise tirée
NB_PAYS_MIN = 3  # pays nécessaires pour calculer le facteur d'une année
# Sensibilité a priori au facteur : 1 sur sa propre variable, 0 sur les autres ; écart-type
# relatif (en multiples de l'écart-type des chocs du pays, contrainte de l'a priori conjugué).
ECART_TYPE_SENSIBILITE = 0.2


def apriori_avec_facteur(apriori: AprioriExogenes) -> AprioriExogenes:
    k = len(NOMS)
    return AprioriExogenes(
        moyenne=np.vstack([apriori.moyenne, np.eye(k)]),
        ecart_type_relatif=np.concatenate([apriori.ecart_type_relatif, np.full(k, ECART_TYPE_SENSIBILITE)]),
    )


def residus(modele: BVARHierarchique, entrees: dict, annees: dict[str, np.ndarray]) -> pd.DataFrame:
    """Surprises de chaque pays chaque année (index : iso3, annee ; colonnes : NOMS)."""
    blocs = []
    m = modele.nb_exogenes
    for iso3, post in modele.pays.items():
        Y, Y_prec, X_exo = entrees[iso3][:3]
        e = Y - regresseurs(Y_prec, X_exo if m else None) @ post.B_n
        index = pd.MultiIndex.from_arrays([[iso3] * len(Y), annees[iso3]], names=["iso3", "annee"])
        blocs.append(pd.DataFrame(e, index=index, columns=NOMS))
    if not blocs:
        return pd.DataFrame(columns=NOMS)
    r = pd.concat(blocs)
    # Bornage robuste : une hyperinflation isolée ne doit pas devenir un « choc continental ».
    med = r.median()
    echelle = 1.4826 * (r - med).abs().median()
    return r.clip(med - 4 * echelle, med + 4 * echelle, axis=1)


@dataclass
class FacteurCommun:
    historique: pd.DataFrame  # index annee ; NOMS : facteur commun (moyenne de tous les pays)
    sommes: pd.DataFrame  # somme des résidus par année (pour les moyennes « sauf un pays »)
    effectifs: pd.Series  # nombre de pays par année
    residus: pd.DataFrame
    annees_crise: list[int]
    p_crise: float
    covariance_normale: np.ndarray
    chocs_crise: np.ndarray  # une ligne par crise possible (passées + défaut)
    chocs_normaux: np.ndarray | None = None  # années ordinaires passées, centrées (régime normal)

    @classmethod
    def estimer(cls, residus_pays: pd.DataFrame) -> "FacteurCommun":
        par_annee = residus_pays.groupby(level="annee")
        sommes, effectifs = par_annee.sum(), par_annee.size()
        valide = effectifs >= NB_PAYS_MIN
        historique = (sommes[valide].div(effectifs[valide], axis=0)).sort_index()
        k = len(NOMS)
        if len(historique) < 5:
            return cls(historique, sommes, effectifs, residus_pays, [], APRIORI_CRISE[0] / sum(APRIORI_CRISE),
                       np.eye(k) * 0.25, CRISES_DEFAUT)
        # Échelle en deux temps : la MAD (robuste mais imprécise sur 30 ans) écarte les crises
        # évidentes, puis l'écart-type des autres années (plus précis) sert de référence.
        med = historique.median()
        echelle = np.maximum(1.4826 * (historique - med).abs().median(), 1e-6)
        ordinaires = ~(((historique - med) / echelle).abs() > SEUIL_CRISE).any(axis=1)
        if ordinaires.sum() > k + 2:
            echelle = np.maximum(historique[ordinaires].std(), 1e-6)
        z = ((historique - med) / echelle).abs()
        crise = (z > SEUIL_CRISE).any(axis=1)
        normales = historique[~crise] - med
        covariance = np.cov(normales.to_numpy().T) if len(normales) > k else np.diag(echelle.to_numpy() ** 2)
        a, b = APRIORI_CRISE
        p = (crise.sum() + a) / (len(historique) + a + b)
        chocs = np.vstack([(historique[crise] - med).to_numpy(), CRISES_DEFAUT])
        return cls(historique, sommes, effectifs, residus_pays, [int(x) for x in historique.index[crise]],
                   float(p), np.atleast_2d(covariance), chocs,
                   (normales - normales.mean()).to_numpy() if len(normales) > k else None)

    def pour_pays(self, iso3: str, annees: np.ndarray) -> np.ndarray:
        """Facteur commun des années demandées, calculé sans le pays lui-même (len(annees) × k)."""
        sommes = self.sommes.reindex(annees).fillna(0.0)
        effectifs = self.effectifs.reindex(annees).fillna(0)
        if iso3 in self.residus.index.get_level_values("iso3"):
            propres = self.residus.loc[iso3].reindex(annees)
            presents = propres.notna().all(axis=1)
            sommes = sommes - propres.fillna(0.0)
            effectifs = effectifs - presents.astype(int)
        moyenne = sommes.div(effectifs.where(effectifs >= NB_PAYS_MIN), axis=0)
        return moyenne.fillna(0.0).to_numpy(dtype=float)

    def simuler(
        self, horizon: int, nb: int, rng: np.random.Generator, annees_forcees: list[int] | None = None,
        annee_depart: int | None = None,
    ) -> np.ndarray:
        """Trajectoires du facteur commun futur : nb × horizon × k.
        `annees_forcees` : années de crise continentale imposées par un scénario."""
        k = len(NOMS)
        normal = rng.multivariate_normal(np.zeros(k), self.covariance_normale, size=(nb, horizon))
        if self.chocs_normaux is not None:
            # Bootstrap lissé : une année ordinaire passée + un bruit normal, variance inchangée.
            passees = self.chocs_normaux[rng.integers(len(self.chocs_normaux), size=(nb, horizon))]
            normal = np.sqrt(1 - LISSAGE) * passees + np.sqrt(LISSAGE) * normal
        crise = rng.random((nb, horizon)) < self.p_crise
        if annees_forcees and annee_depart is not None:
            for annee in annees_forcees:
                h = annee - annee_depart - 1
                if 0 <= h < horizon:
                    crise[:, h] = True
        choix = rng.integers(len(self.chocs_crise), size=(nb, horizon))
        amplitude = np.exp(rng.normal(0, DISPERSION_CRISE, (nb, horizon)))
        saut = self.chocs_crise[choix] * amplitude[..., None]
        return np.where(crise[..., None], saut, normal)

    def resume(self) -> pd.DataFrame:
        t = self.historique.round(2).rename(columns=dict(zip(NOMS, NOMS_FACTEURS)))
        t["nb_pays"] = self.effectifs.reindex(t.index).astype(int)
        t["crise_continentale"] = t.index.isin(self.annees_crise)
        return t.rename_axis("annee").reset_index()


def ajouter_facteur(entrees: dict, annees: dict[str, np.ndarray], facteur: FacteurCommun) -> dict:
    """Ajoute les colonnes du facteur commun (sans le pays lui-même) aux exogènes de chaque pays."""
    sortie = {}
    for iso3, (Y, Y_prec, X_exo, y_der, a_der) in entrees.items():
        f = facteur.pour_pays(iso3, annees[iso3])
        X = f if X_exo is None else np.column_stack([X_exo, f])
        sortie[iso3] = (Y, Y_prec, X, y_der, a_der)
    return sortie


# --- Agrégats continentaux -------------------------------------------------------------------

SEUIL_CRISE_GENERALISEE = 1 / 3  # « crise généralisée » : au moins un tiers des pays en récession


def agregats(recessions: dict[str, np.ndarray], croissances: dict[str, np.ndarray], premiere_annee: int) -> pd.DataFrame:
    """À partir des trajectoires alignées de tous les pays (même tirage des chocs communs pour un
    même indice de trajectoire) : distribution du nombre de pays en récession et de la croissance
    médiane du continent, année par année."""
    if not recessions:
        return pd.DataFrame()
    R = np.stack(list(recessions.values()))  # pays × trajectoires × horizon
    G = np.stack(list(croissances.values()))
    nb_pays = R.shape[0]
    compte = R.sum(axis=0)
    mediane = np.median(G, axis=0)
    lignes = []
    for h in range(R.shape[2]):
        c, g = compte[:, h], mediane[:, h]
        lignes.append({
            "annee": premiere_annee + h,
            "nb_pays": nb_pays,
            "pays_en_recession_q05": float(np.quantile(c, 0.05)),
            "pays_en_recession_mediane": float(np.median(c)),
            "pays_en_recession_q95": float(np.quantile(c, 0.95)),
            "p_crise_generalisee": float((c >= SEUIL_CRISE_GENERALISEE * nb_pays).mean()),
            "croissance_mediane_q05": float(np.quantile(g, 0.05)),
            "croissance_mediane_q50": float(np.median(g)),
            "croissance_mediane_q95": float(np.quantile(g, 0.95)),
        })
    generalisee = (compte >= SEUIL_CRISE_GENERALISEE * nb_pays).any(axis=1).mean()
    lignes.append({"annee": f"{premiere_annee}-{premiere_annee + R.shape[2] - 1}", "nb_pays": nb_pays,
                   "p_crise_generalisee": float(generalisee)})
    return pd.DataFrame(lignes)
