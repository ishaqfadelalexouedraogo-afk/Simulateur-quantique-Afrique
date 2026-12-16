"""VAR(1) bayésien hiérarchique (empirical Bayes) avec a priori conjugué Normal-Inverse-Wishart.

Modèle pour le pays i :  y_t = c_i + A_i y_{t-1} + e_t,  e_t ~ Student-t(Σ_i)

Mise en commun de l'information (« pooling ») : l'a priori sur (c_i, A_i) est centré sur
l'estimation commune à tous les pays. Un pays aux séries courtes ou bruitées est donc
ramené vers la dynamique moyenne africaine ; un pays aux longues séries garde la sienne.
Le paramètre `lambda_lags` règle cette force de rappel (petit = plus de mise en commun).

L'a priori conjugué donne un a posteriori exact, sans MCMC :
    B | Σ ~ MN(B_n, Ω_n, Σ),   Σ ~ IW(S_n, ν_n)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


@dataclass
class Posterieur:
    B_n: np.ndarray  # (1+k) × k : constante puis coefficients de y_{t-1}
    Omega_n: np.ndarray  # (1+k) × (1+k)
    S_n: np.ndarray  # k × k
    nu_n: float
    nb_obs: int
    derniere_valeur: np.ndarray  # y_T (variables transformées)
    derniere_annee: int


def _regresseurs(y_prec: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(y_prec)), y_prec])


@dataclass
class BVARHierarchique:
    lambda_lags: float = 0.25
    variance_constante: float = 10.0
    nb_obs_min: int = 8
    pays: dict[str, Posterieur] = field(default_factory=dict)
    B_commun: np.ndarray | None = None

    def ajuster(self, donnees: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]]) -> "BVARHierarchique":
        """`donnees[iso3] = (Y, Y_prec, y_derniere, annee_derniere)` en variables transformées."""
        utilisables = {p: d for p, d in donnees.items() if len(d[0]) >= self.nb_obs_min}
        if not utilisables:
            raise ValueError(f"Aucun pays n'a au moins {self.nb_obs_min} années consécutives complètes.")

        # 1. Estimation commune (a priori) : MCO groupés sur tous les pays.
        Y_tous = np.vstack([d[0] for d in utilisables.values()])
        X_tous = _regresseurs(np.vstack([d[1] for d in utilisables.values()]))
        k = Y_tous.shape[1]
        self.B_commun = np.linalg.lstsq(X_tous, Y_tous, rcond=None)[0]
        residus = Y_tous - X_tous @ self.B_commun
        variances = residus.var(axis=0, ddof=X_tous.shape[1])

        # 2. A priori Normal-Inverse-Wishart centré sur l'estimation commune.
        # Les coefficients sont mis à l'échelle des variables (comme dans l'a priori de Minnesota).
        echelle = np.sqrt(variances)
        Omega_0 = np.diag(np.concatenate([[self.variance_constante**2], (self.lambda_lags / echelle) ** 2]))
        Omega_0_inv = np.linalg.inv(Omega_0)
        nu_0 = k + 3
        S_0 = np.diag(variances) * (nu_0 - k - 1)

        # 3. A posteriori conjugué, pays par pays.
        self.pays = {}
        for iso3, (Y, Y_prec, y_derniere, annee_derniere) in utilisables.items():
            X = _regresseurs(Y_prec)
            precision = Omega_0_inv + X.T @ X
            Omega_n = np.linalg.inv(precision)
            B_n = Omega_n @ (Omega_0_inv @ self.B_commun + X.T @ Y)
            S_n = S_0 + Y.T @ Y + self.B_commun.T @ Omega_0_inv @ self.B_commun - B_n.T @ precision @ B_n
            S_n = (S_n + S_n.T) / 2
            self.pays[iso3] = Posterieur(B_n, Omega_n, S_n, nu_0 + len(Y), len(Y), y_derniere, annee_derniere)
        return self

    def tirer_parametres(self, iso3: str, nb: int, rng: np.random.Generator, essais_max: int = 50):
        """Tire `nb` couples (B, Σ) de l'a posteriori, en écartant les dynamiques explosives
        (valeur propre de A ≥ 1), qui n'ont pas de sens économique à 5 ans."""
        post = self.pays[iso3]
        k = post.S_n.shape[0]
        L_omega = np.linalg.cholesky(post.Omega_n)
        Bs, Sigmas = [], []
        tentatives = 0
        while len(Bs) < nb:
            tentatives += 1
            Sigma = np.atleast_2d(stats.invwishart.rvs(df=post.nu_n, scale=post.S_n, random_state=rng))
            B = post.B_n + L_omega @ rng.standard_normal(post.B_n.shape) @ np.linalg.cholesky(Sigma).T
            if np.max(np.abs(np.linalg.eigvals(B[1:]))) < 1 or tentatives > nb * essais_max:
                Bs.append(B)
                Sigmas.append(Sigma)
        return np.array(Bs), np.array(Sigmas).reshape(nb, k, k)
