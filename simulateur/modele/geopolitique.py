"""Risque de crise politique (coup d'État ou tentative) : modèle de probabilité annuelle.

    P(crise en t) = logistique(β0 + β1 × stabilité_{t-1} + β2 × crise_récente)

- stabilité : indicateur WGI « Stabilité politique et absence de violence » (PV.EST, -2,5 à 2,5).
- crise_récente : au moins une crise durant les 5 années précédentes (« piège des coups d'État » :
  un coup en appelle souvent d'autres, comme au Sahel depuis 2020).

Estimation bayésienne (maximum a posteriori) : avec peu de pays et des événements rares, les
coefficients sont ancrés sur des valeurs a priori plausibles. Avec ces valeurs, le risque annuel
est d'environ 2 % pour un pays de stabilité moyenne (PV = 0), d'environ 11 % pour un pays très
instable (PV = -2) et d'environ 25 % si ce dernier a déjà connu une crise récente.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

FENETRE_RECENTE = 5
APRIORI_MOYENNE = np.array([-3.9, -0.9, 1.0])  # constante, stabilité, crise récente
APRIORI_ECART_TYPE = np.array([1.0, 0.5, 0.7])
APRIORI_PART_REUSSIS = (1.0, 1.0)  # Beta(1, 1) sur la part de coups réussis


def _crise_recente(crises: pd.Series, annees: np.ndarray) -> np.ndarray:
    dates = set(crises[crises > 0].index)
    return np.array([any(a - d in dates for d in range(1, FENETRE_RECENTE + 1)) for a in annees], dtype=float)


def construire_table(stabilite: pd.Series, crises: pd.DataFrame, jusqu_a: int | None = None) -> pd.DataFrame:
    """Table d'estimation : une ligne par (pays, année) où la stabilité de l'année précédente est connue.

    `stabilite` : série indexée (iso3, annee) ; `crises` : colonnes iso3, annee, crise_politique.
    """
    lignes = []
    for iso3, pv in stabilite.groupby(level="iso3"):
        pv = pv.droplevel("iso3").sort_index()
        pv = pv.reindex(range(int(pv.index.min()), int(pv.index.max()) + 2)).ffill()  # WGI irrégulier avant 2002
        c = crises[crises["iso3"] == iso3].set_index("annee")["crise_politique"]
        annees = pv.index.to_numpy()[1:]
        if jusqu_a is not None:
            annees = annees[annees <= jusqu_a]
        if len(annees) == 0:
            continue
        lignes.append(
            pd.DataFrame(
                {
                    "iso3": iso3,
                    "annee": annees,
                    "stabilite": pv.reindex(annees - 1).to_numpy(),
                    "recente": _crise_recente(c, annees),
                    "crise": (c.reindex(annees).fillna(0) > 0).astype(float).to_numpy(),
                }
            )
        )
    return pd.concat(lignes, ignore_index=True).dropna() if lignes else pd.DataFrame()


@dataclass
class ModeleRisque:
    beta: np.ndarray = field(default_factory=lambda: APRIORI_MOYENNE.copy())
    part_reussis: float = 0.5
    nb_obs: int = 0
    nb_crises: int = 0

    def ajuster(self, table: pd.DataFrame) -> "ModeleRisque":
        if table.empty:
            return self  # aucun historique : on garde l'a priori
        X = np.column_stack([np.ones(len(table)), table["stabilite"], table["recente"]])
        y = table["crise"].to_numpy()

        def neg_log_post(b):
            eta = X @ b
            log_vrais = y * eta - np.logaddexp(0, eta)
            return -log_vrais.sum() + 0.5 * (((b - APRIORI_MOYENNE) / APRIORI_ECART_TYPE) ** 2).sum()

        self.beta = minimize(neg_log_post, APRIORI_MOYENNE, method="BFGS").x
        self.nb_obs, self.nb_crises = len(table), int(y.sum())
        return self

    def ajuster_part_reussis(self, crises: pd.DataFrame, jusqu_a: int | None = None) -> "ModeleRisque":
        c = crises if jusqu_a is None else crises[crises["annee"] <= jusqu_a]
        a, b = APRIORI_PART_REUSSIS
        self.part_reussis = (a + (c["crise_politique"] >= 1).sum()) / (a + b + len(c))
        return self

    def probabilite(self, stabilite: np.ndarray | float, recente: np.ndarray | float) -> np.ndarray:
        return expit(self.beta[0] + self.beta[1] * np.asarray(stabilite) + self.beta[2] * np.asarray(recente))

    def simuler(
        self,
        stabilite: float,
        historique_crises: pd.Series,
        annee_depart: int,
        horizon: int,
        nb: int,
        rng: np.random.Generator,
        annees_forcees: set[int] | None = None,
    ) -> np.ndarray:
        """Trajectoires de l'indicateur de crise (nb × horizon) : 0, 0,5 (tentative) ou 1 (coup réussi).
        La stabilité reste à son dernier niveau observé ; le « piège » se met à jour sur chaque trajectoire."""
        passees = [a for a in historique_crises[historique_crises > 0].index if a <= annee_depart]
        derniere = np.full(nb, max(passees) if passees else -10_000, dtype=float)
        sortie = np.zeros((nb, horizon))
        for h in range(horizon):
            annee = annee_depart + 1 + h
            recente = (annee - derniere <= FENETRE_RECENTE).astype(float)
            survient = rng.random(nb) < self.probabilite(stabilite, recente)
            if annees_forcees and annee in annees_forcees:
                survient[:] = True
            reussi = rng.random(nb) < self.part_reussis
            sortie[:, h] = np.where(survient, np.where(reussi, 1.0, 0.5), 0.0)
            derniere = np.where(survient, annee, derniere)
        return sortie
