"""VARX(1) bayésien hiérarchique (empirical Bayes) avec a priori conjugué Normal-Inverse-Wishart.

Modèle pour le pays i :  y_t = c_i + A_i y_{t-1} + Γ_i x_t + e_t,  e_t ~ Student-t(Σ_i)

- y_t : variables macro (croissance, inflation, compte courant), transformées.
- x_t : variables exogènes (phase 3) : indice de prix des matières exportées, crise politique.

Mise en commun de l'information (« pooling ») : l'a priori sur (c_i, A_i, Γ_i) est centré sur
l'estimation commune à tous les pays. Cette estimation commune est elle-même ancrée sur des
valeurs par défaut issues de la littérature pour Γ : sans historique de crises ou de prix,
le modèle retombe sur ces valeurs au lieu d'échouer.

L'a priori conjugué donne un a posteriori exact, sans MCMC :
    B | Σ ~ MN(B_n, Ω_n, Σ),   Σ ~ IW(S_n, ν_n)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


SEUIL_ROBUSTE = 4.0
NB_CHOCS_MIN = 150  # surprises nécessaires pour utiliser leur forme empirique (sinon Student-t)


@dataclass
class Posterieur:
    B_n: np.ndarray  # (1+k+m) × k : constante, coefficients de y_{t-1}, puis de x_t
    Omega_n: np.ndarray
    S_n: np.ndarray  # k × k
    nu_n: float
    nb_obs: int
    derniere_valeur: np.ndarray  # y_T (variables transformées)
    derniere_annee: int


@dataclass
class AprioriExogenes:
    """Effet a priori des exogènes : moyenne (m × k) et écart-type relatif (m,), exprimé en
    multiples de l'écart-type des chocs de chaque variable (contrainte de l'a priori conjugué)."""

    moyenne: np.ndarray
    ecart_type_relatif: np.ndarray

    @classmethod
    def vide(cls, k: int) -> "AprioriExogenes":
        return cls(np.zeros((0, k)), np.zeros(0))


def regresseurs(y_prec: np.ndarray, x: np.ndarray | None = None) -> np.ndarray:
    colonnes = [np.ones(len(y_prec)), y_prec]
    if x is not None and x.shape[1]:
        colonnes.append(x)
    return np.column_stack(colonnes)


@dataclass
class BVARHierarchique:
    lambda_lags: float = 0.25
    variance_constante: float = 10.0
    nb_obs_min: int = 8
    apriori_exogenes: AprioriExogenes | None = None
    pays: dict[str, Posterieur] = field(default_factory=dict)
    B_commun: np.ndarray | None = None
    nb_obs_ecartees: int = 0
    # Tirages des paramètres déjà calculés : (pays, nombre, graine) → (B, Σ, état du générateur).
    cache_tirages: dict = field(default_factory=dict, repr=False)
    # Facteur commun au continent (phase 7) : chocs_communs.FacteurCommun, ou None.
    facteur_commun: object = field(default=None, repr=False)
    # Forme des chocs (phase 8) : « empirique » = surprises passées de tous les pays, rendues
    # comparables (« blanchies ») par la covariance de chaque pays, puis rééchantillonnées. On garde
    # ainsi l'asymétrie réelle (l'inflation surprend plus souvent à la hausse) et l'épaisseur réelle
    # des queues, variable par variable. « student » : loi de Student symétrique à 5 degrés de liberté.
    forme_chocs: str = "empirique"
    # Modèle de la dette publique (phase 9) : dette.ModeleDette, ou None sans données budgétaires.
    dette: object = field(default=None, repr=False)
    chocs_standardises: np.ndarray | None = field(default=None, repr=False)

    @property
    def nb_exogenes(self) -> int:
        return 0 if self.apriori_exogenes is None else len(self.apriori_exogenes.ecart_type_relatif)

    def ajuster(self, donnees: dict) -> "BVARHierarchique":
        """`donnees[iso3] = (Y, Y_prec, X_exo, y_derniere, annee_derniere)` ; X_exo peut être None."""
        utilisables = {p: d for p, d in donnees.items() if len(d[0]) >= self.nb_obs_min}
        if not utilisables:
            raise ValueError(f"Aucun pays n'a au moins {self.nb_obs_min} années consécutives complètes.")
        k = next(iter(utilisables.values()))[0].shape[1]
        if self.apriori_exogenes is None:
            self.apriori_exogenes = AprioriExogenes.vide(k)
        m = self.nb_exogenes

        def X_de(d):
            return regresseurs(d[1], d[2] if m else None)

        Y_tous = np.vstack([d[0] for d in utilisables.values()])
        X_tous = np.vstack([X_de(d) for d in utilisables.values()])

        # Échelle des chocs : résidus d'un AR(1) groupé (sans exogènes), robuste aux colonnes vides.
        # Avec des dizaines de pays, quelques épisodes extrêmes (hyperinflations au Zimbabwe, en
        # Angola, en RD Congo…) déformeraient l'estimation commune : on les écarte de l'estimation
        # commune seulement (au-delà de SEUIL_ROBUSTE écarts-types robustes). Chaque pays garde
        # toutes ses données dans sa propre estimation.
        X_ar = X_tous[:, : 1 + k]
        garde = np.ones(len(Y_tous), dtype=bool)
        for _ in range(2):
            residus = Y_tous - X_ar @ np.linalg.lstsq(X_ar[garde], Y_tous[garde], rcond=None)[0]
            mediane = np.median(residus[garde], axis=0)
            echelle = np.maximum(1.4826 * np.median(np.abs(residus[garde] - mediane), axis=0), 1e-6)
            garde = (np.abs((residus - mediane) / echelle) <= SEUIL_ROBUSTE).all(axis=1)
        self.nb_obs_ecartees = int((~garde).sum())
        variances = residus[garde].var(axis=0, ddof=X_ar.shape[1])
        echelle = np.sqrt(variances)
        Y_tous, X_tous = Y_tous[garde], X_tous[garde]

        # 1. Estimation commune : régression groupée, ancrée sur les valeurs par défaut pour Γ
        #    (a priori quasi plat sur la constante et la dynamique).
        B_defaut = np.vstack([np.zeros((1 + k, k)), self.apriori_exogenes.moyenne])
        prec_commune = np.diag(
            np.concatenate([np.full(1 + k, 1e-6), 1 / (self.apriori_exogenes.ecart_type_relatif * echelle.mean()) ** 2])
        )
        self.B_commun = np.linalg.solve(prec_commune + X_tous.T @ X_tous, prec_commune @ B_defaut + X_tous.T @ Y_tous)

        # 2. A priori Normal-Inverse-Wishart centré sur l'estimation commune (échelle de Minnesota).
        Omega_0 = np.diag(
            np.concatenate(
                [
                    [self.variance_constante**2],
                    (self.lambda_lags / echelle) ** 2,
                    self.apriori_exogenes.ecart_type_relatif**2,
                ]
            )
        )
        Omega_0_inv = np.linalg.inv(Omega_0)
        nu_0 = k + 3
        S_0 = np.diag(variances) * (nu_0 - k - 1)

        # 3. A posteriori conjugué, pays par pays.
        self.pays = {}
        self.cache_tirages = {}
        for iso3, d in utilisables.items():
            Y, X = d[0], X_de(d)
            precision = Omega_0_inv + X.T @ X
            Omega_n = np.linalg.inv(precision)
            B_n = Omega_n @ (Omega_0_inv @ self.B_commun + X.T @ Y)
            S_n = S_0 + Y.T @ Y + self.B_commun.T @ Omega_0_inv @ self.B_commun - B_n.T @ precision @ B_n
            S_n = (S_n + S_n.T) / 2
            self.pays[iso3] = Posterieur(B_n, Omega_n, S_n, nu_0 + len(Y), len(Y), d[-2], d[-1])
        self.chocs_standardises = self._chocs_empiriques(utilisables, X_de) if self.forme_chocs == "empirique" else None
        return self

    def _chocs_empiriques(self, utilisables: dict, X_de) -> np.ndarray | None:
        """Surprises de tous les pays, blanchies par la covariance a posteriori de chaque pays,
        centrées et ramenées à une variance unitaire par composante."""
        blocs = []
        for iso3, d in utilisables.items():
            post = self.pays[iso3]
            k = post.S_n.shape[0]
            Sigma = post.S_n / max(post.nu_n - k - 1, 1.0)
            e = d[0] - X_de(d) @ post.B_n
            blocs.append(np.linalg.solve(np.linalg.cholesky(Sigma), e.T).T)
        z = np.vstack(blocs)
        if len(z) < NB_CHOCS_MIN:
            return None
        z = z - z.mean(axis=0)
        return z / z.std(axis=0)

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
            if np.max(np.abs(np.linalg.eigvals(B[1 : 1 + k]))) < 1 or tentatives > nb * essais_max:
                Bs.append(B)
                Sigmas.append(Sigma)
        return np.array(Bs), np.array(Sigmas).reshape(nb, k, k)
