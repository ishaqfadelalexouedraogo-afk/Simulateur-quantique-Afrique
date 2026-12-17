"""Dette publique et solde budgétaire (phase 9).

La dette n'est pas une variable de plus du VAR : elle obéit à une identité comptable, que l'on
fait tourner sur les trajectoires de croissance et d'inflation déjà simulées.

    dette_t = dette_{t-1} / ((1 + g_t)(1 + π_t)) − solde_t + ajustement_t

- g_t, π_t : croissance réelle et inflation (l'inflation des prix à la consommation sert
  d'approximation du déflateur du PIB ; l'écart moyen est absorbé par l'ajustement).
- solde_t : solde budgétaire global (intérêts compris), en % du PIB. Équation estimée sur tous
  les pays : inertie, réaction à la croissance (stabilisateurs), à la dette passée (un État très
  endetté finit par se serrer la ceinture) et aux crises politiques. Chaque pays garde son
  niveau moyen propre, rapproché du niveau commun quand son historique est court.
- ajustement_t : tout ce que le solde n'explique pas (dépréciation de la monnaie sur la dette
  en devises, arriérés, recapitalisations, mais aussi annulations de dette). Tiré parmi les
  ajustements passés de tous les pays, ramenés à l'échelle de chaque pays. Les annulations
  massives de 2000–2010 (initiatives PPTE et IADM) sont bornées : elles ne se reproduiront pas
  à cette échelle.

Événements : dette > 70 % du PIB (seuil d'alerte couramment retenu par le FMI pour les pays
émergents ; pour les pays à faible revenu, les seuils de l'analyse de viabilité FMI–Banque
mondiale sont plus bas, de l'ordre de 35 à 55 % en valeur actualisée) et déficit > 5 % du PIB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from simulateur.modele.donnees import VARIABLES_DETTE, _dernier_millesime_fmi

NOMS_DETTE = [v.nom for v in VARIABLES_DETTE]
EVENEMENTS_DETTE = [
    ("dette", ">", 70.0, "Dette publique > 70 % du PIB"),
    ("solde_budgetaire", "<", -5.0, "Déficit public > 5 % du PIB"),
]
ECART_MAX_DEPART = 2  # années de données budgétaires manquantes que l'on accepte de combler
BORNE_AJUSTEMENT = 4.0  # écarts-types robustes (annulations PPTE/IADM)
POIDS_COMMUN_AJUSTEMENT = 10.0  # années « fictives » données à la moyenne commune
POIDS_COMMUN_VARIANCE = 5.0
# Bornes des surprises de solde, en écarts-types robustes : au-delà, il s'agit surtout d'erreurs
# ou de ruptures de séries (Guinée équatoriale : écart-type de 90 points de PIB).
BORNE_SOLDE = 6.0


def _ecart_robuste(x) -> float:
    """Écart-type estimé par la médiane des écarts absolus : insensible à quelques valeurs aberrantes."""
    x = np.asarray(x, dtype=float)
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) + 1e-6


def charger_finances(dossier_propre: Path) -> pd.DataFrame:
    """(iso3, annee) × [dette, solde_budgetaire], valeurs observées du dernier millésime du FMI."""
    vide = pd.DataFrame(columns=NOMS_DETTE, index=pd.MultiIndex.from_arrays([[], []], names=["iso3", "annee"]))
    fichier = _dernier_millesime_fmi(dossier_propre)
    if fichier is None:
        return vide
    fmi = pd.read_parquet(fichier)
    correspondance = {v.code_fmi: v.nom for v in VARIABLES_DETTE}
    fmi = fmi[~fmi["est_prevision"] & fmi["indicateur"].isin(correspondance)]
    if fmi.empty:
        return vide
    t = fmi.assign(variable=fmi["indicateur"].map(correspondance)).pivot_table(
        index=["iso3", "annee"], columns="variable", values="valeur", aggfunc="first"
    )
    return t.reindex(columns=NOMS_DETTE).sort_index()


def _croissance_nominale(g, pi):
    return (1 + np.asarray(g, dtype=float) / 100) * (1 + np.asarray(pi, dtype=float) / 100)


def _table(panel: pd.DataFrame, finances: pd.DataFrame, crises: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (pays, année) avec toutes les grandeurs de l'année et de l'année précédente."""
    t = finances.join(panel[["croissance", "inflation"]], how="inner").reset_index()
    t = t.sort_values(["iso3", "annee"])
    prec = t.groupby("iso3")[["dette", "solde_budgetaire", "annee"]].shift(1)
    t["dette_prec"] = prec["dette"].where(prec["annee"] == t["annee"] - 1)
    t["solde_prec"] = prec["solde_budgetaire"].where(prec["annee"] == t["annee"] - 1)
    cr = crises.groupby(["iso3", "annee"])["crise_politique"].max() if len(crises) else pd.Series(dtype=float)
    t["crise"] = [float(cr.get((i, a), 0.0)) for i, a in zip(t["iso3"], t["annee"])]
    t["ajustement"] = t["dette"] - t["dette_prec"] / _croissance_nominale(t["croissance"], t["inflation"]) + t["solde_budgetaire"]
    return t


@dataclass
class ModeleDette:
    pentes: np.ndarray  # solde_prec, croissance, dette_prec, crise
    constantes: dict[str, float]
    constante_commune: float
    ecart_type_solde: dict[str, float]
    ecart_type_solde_commun: float
    chocs_solde: np.ndarray  # surprises standardisées, tous pays
    ajustement_moyen: dict[str, float]
    ajustement_moyen_commun: float
    ajustement_echelle: dict[str, float]
    ajustement_echelle_commune: float
    chocs_ajustement: np.ndarray
    finances: pd.DataFrame = field(repr=False)
    panel: pd.DataFrame = field(repr=False)
    nb_obs: int = 0

    NOMS_PENTES = ("inertie", "croissance", "dette_passee", "crise_politique")

    @classmethod
    def ajuster(
        cls, panel: pd.DataFrame, finances: pd.DataFrame, crises: pd.DataFrame, fenetre: int | None = None
    ) -> "ModeleDette | None":
        """`fenetre` : n'estimer que sur les `fenetre` dernières années de chaque pays. Avec toute
        l'histoire, les soldes moyens des années 1980-2000 et les annulations de dette PPTE
        rendaient le modèle trop optimiste (solde surestimé de 1,2 point à 3 ans, dette sous-estimée
        de 4,3 points). Testé sur le backtest réel avec 15 ans, le biais empirait et les intervalles
        devenaient trop étroits : par défaut, toute l'histoire est utilisée."""
        if finances.empty or finances.dropna().empty:
            return None
        t = _table(panel, finances, crises)
        if fenetre is not None:
            fin = t.dropna(subset=["dette", "solde_budgetaire"]).groupby("iso3")["annee"].max()
            t = t[t["annee"] > t["iso3"].map(fin) - fenetre]
        reg = t.dropna(subset=["solde_budgetaire", "solde_prec", "dette_prec", "croissance"])
        if len(reg) < 40 or reg["iso3"].nunique() < 3:
            return None

        # 1. Pentes communes, estimées « en écart à la moyenne de chaque pays » (effets fixes).
        X_cols = ["solde_prec", "croissance", "dette_prec", "crise"]
        moy = reg.groupby("iso3")[X_cols + ["solde_budgetaire"]].transform("mean")
        Xw = (reg[X_cols] - moy[X_cols]).to_numpy()
        yw = (reg["solde_budgetaire"] - moy["solde_budgetaire"]).to_numpy()
        pentes = np.linalg.lstsq(Xw, yw, rcond=None)[0]
        # Garde-fous économiques : inertie dans [0 ; 0,95], la dette ne peut pas pousser au déficit.
        pentes[0] = np.clip(pentes[0], 0.0, 0.95)
        pentes[2] = max(pentes[2], 0.0)

        # 2. Niveaux propres à chaque pays, rapprochés du niveau commun (bayésien empirique).
        brut = reg["solde_budgetaire"] - reg[X_cols].to_numpy() @ pentes
        par_pays = brut.groupby(reg["iso3"])
        a_hat, n = par_pays.mean(), par_pays.size()
        residus = brut - reg["iso3"].map(a_hat)
        # Échelles robustes : avec des variances classiques, quelques séries aberrantes (Guinée
        # équatoriale, São Tomé, Libye) portaient l'écart-type commun à 17 points de PIB, et le
        # rapprochement vers ce commun élargissait les intervalles de tous les pays (couverture
        # réelle 99-100 % au lieu de 90 %).
        s_pays = residus.groupby(reg["iso3"]).apply(_ecart_robuste)
        s_commun = float(s_pays.median())
        sigma2 = s_commun**2
        a_bar = float(a_hat.median())
        tau2 = max(_ecart_robuste(a_hat) ** 2 - float((sigma2 / n).mean()), 0.1 * sigma2 / n.mean())
        poids = tau2 / (tau2 + sigma2 / n)
        constantes = (poids * a_hat + (1 - poids) * a_bar).to_dict()
        # Rapprochement en log (les échelles sont multiplicatives).
        log_s = (n * np.log(s_pays) + POIDS_COMMUN_VARIANCE * np.log(s_commun)) / (n + POIDS_COMMUN_VARIANCE)
        ecarts = np.exp(log_s).to_dict()
        z = (residus / reg["iso3"].map(ecarts)).clip(-BORNE_SOLDE, BORNE_SOLDE).to_numpy()
        chocs_solde = z - np.median(z)

        # 3. Ajustements (« stock-flux ») : moyenne et échelle par pays, rapprochées du commun.
        aj = t.dropna(subset=["ajustement"])
        m_pays, n_aj = aj.groupby("iso3")["ajustement"].median(), aj.groupby("iso3").size()
        m_commun = float(aj["ajustement"].median())
        moyennes = ((n_aj * m_pays + POIDS_COMMUN_AJUSTEMENT * m_commun) / (n_aj + POIDS_COMMUN_AJUSTEMENT)).to_dict()
        ecart_rob = _ecart_robuste
        e_commun = ecart_rob(aj["ajustement"])
        e_pays = aj.groupby("iso3")["ajustement"].apply(ecart_rob)
        echelles = np.sqrt((n_aj * e_pays**2 + POIDS_COMMUN_VARIANCE * e_commun**2) / (n_aj + POIDS_COMMUN_VARIANCE)).to_dict()
        za = ((aj["ajustement"] - aj["iso3"].map(moyennes)) / aj["iso3"].map(echelles)).clip(-BORNE_AJUSTEMENT, BORNE_AJUSTEMENT)
        za = za.to_numpy()
        # Centrage sur la médiane, pas sur la moyenne : les ajustements sont asymétriques (une
        # dévaluation alourdit fortement la dette en devises) et leur moyenne dépasse leur médiane.
        # Centrer sur la moyenne effaçait cette asymétrie et sous-estimait la dette (biais de
        # −1 point par an sur le backtest réel).
        chocs_aj = za - np.median(za)

        return cls(pentes, constantes, a_bar, ecarts, s_commun, chocs_solde, moyennes, m_commun,
                   echelles, e_commun, chocs_aj, finances, panel, nb_obs=len(reg))

    def depart(self, iso3: str, annee: int) -> tuple[float, float] | None:
        """(dette, solde) à la fin de `annee`. Si les données budgétaires s'arrêtent un ou deux ans
        plus tôt, on comble avec la croissance et l'inflation observées et le solde attendu."""
        if iso3 not in self.finances.index.get_level_values("iso3"):
            return None
        f = self.finances.loc[iso3].dropna()
        f = f[f.index <= annee]
        if f.empty or annee - int(f.index[-1]) > ECART_MAX_DEPART:
            return None
        derniere = int(f.index[-1])
        d, s = float(f.iloc[-1]["dette"]), float(f.iloc[-1]["solde_budgetaire"])
        for a in range(derniere + 1, annee + 1):
            if (iso3, a) not in self.panel.index:
                return None
            g, pi = self.panel.loc[(iso3, a), ["croissance", "inflation"]]
            if pd.isna(g) or pd.isna(pi):
                return None
            s = self._solde_attendu(iso3, s, g, d, 0.0)
            d = d / _croissance_nominale(g, pi) - s + self.ajustement_moyen.get(iso3, self.ajustement_moyen_commun)
        return d, s

    def _solde_attendu(self, iso3, s_prec, g, d_prec, crise):
        a = self.constantes.get(iso3, self.constante_commune)
        return a + self.pentes[0] * s_prec + self.pentes[1] * g + self.pentes[2] * d_prec + self.pentes[3] * crise

    def simuler(
        self, iso3: str, annee_depart: int, croissance: np.ndarray, inflation: np.ndarray,
        crises: np.ndarray | None, rng: np.random.Generator,
    ) -> np.ndarray | None:
        """Trajectoires (nb × horizon × 2) de la dette et du solde, ou None sans point de départ."""
        depart = self.depart(iso3, annee_depart)
        if depart is None:
            return None
        nb, horizon = croissance.shape
        d = np.full(nb, depart[0])
        s = np.full(nb, depart[1])
        sigma = self.ecart_type_solde.get(iso3, self.ecart_type_solde_commun)
        m = self.ajustement_moyen.get(iso3, self.ajustement_moyen_commun)
        e = self.ajustement_echelle.get(iso3, self.ajustement_echelle_commune)
        sortie = np.empty((nb, horizon, 2))
        for h in range(horizon):
            c = crises[:, h] if crises is not None else 0.0
            s = self._solde_attendu(iso3, s, croissance[:, h], d, c) + sigma * self.chocs_solde[rng.integers(len(self.chocs_solde), size=nb)]
            aj = m + e * self.chocs_ajustement[rng.integers(len(self.chocs_ajustement), size=nb)]
            d = np.maximum(d / _croissance_nominale(croissance[:, h], inflation[:, h]) - s + aj, 0.0)
            sortie[:, h, 0], sortie[:, h, 1] = d, s
        return sortie

    def resume(self) -> pd.DataFrame:
        return pd.DataFrame({
            "parametre": [*self.NOMS_PENTES, "solde_moyen_commun", "ajustement_moyen_commun", "nb_obs"],
            "valeur": [*np.round(self.pentes, 3), round(self.constante_commune, 3),
                       round(self.ajustement_moyen_commun, 3), self.nb_obs],
        })


def resumer(trajectoires: np.ndarray, iso3: str, premiere_annee: int) -> pd.DataFrame:
    from simulateur.modele.simulation import QUANTILES

    lignes = []
    for h in range(trajectoires.shape[1]):
        for j, nom in enumerate(NOMS_DETTE):
            q = np.quantile(trajectoires[:, h, j], QUANTILES)
            lignes.append({"iso3": iso3, "annee": premiere_annee + h, "variable": nom}
                          | {f"q{int(p * 100):02d}": v for p, v in zip(QUANTILES, q)})
    return pd.DataFrame(lignes)


def probabilites(trajectoires: np.ndarray, iso3: str, premiere_annee: int) -> pd.DataFrame:
    lignes = []
    horizon = trajectoires.shape[1]
    for nom, sens, seuil, libelle in EVENEMENTS_DETTE:
        v = trajectoires[:, :, NOMS_DETTE.index(nom)]
        touche = v > seuil if sens == ">" else v < seuil
        for h in range(horizon):
            lignes.append({"iso3": iso3, "annee": premiere_annee + h, "evenement": libelle, "probabilite": touche[:, h].mean()})
        lignes.append({"iso3": iso3, "annee": f"{premiere_annee}-{premiere_annee + horizon - 1}",
                       "evenement": f"{libelle}, au moins une année", "probabilite": touche.any(axis=1).mean()})
    return pd.DataFrame(lignes)
