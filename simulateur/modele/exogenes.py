"""Contexte exogène (phase 3) : matières premières + géopolitique + scénarios.

Le contexte fournit au VARX :
- l'historique des exogènes (indice de prix des matières exportées, indicateur de crise politique),
  pour l'estimation ;
- des trajectoires futures simulées de ces exogènes, éventuellement déformées par un scénario,
  pour la prévision.

Chaque brique a une valeur de repli : sans fichier de prix, les prix sont simulés avec des
volatilités par défaut ; sans base des coups d'État, le risque politique repose sur l'a priori
et sur l'indicateur de stabilité ; sans indicateur de stabilité, on suppose une stabilité moyenne.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from simulateur.modele import dette, geopolitique, ressources
from simulateur.modele.bvar import AprioriExogenes

NOMS_EXOGENES = ["termes_echange", "crise_politique"]

# Effets a priori (lignes : exogènes ; colonnes : croissance, inflation en log×100, compte courant).
# - Prix : +10 % sur les exportations d'un pays exportant 80 % de matières (TE = 8) →
#   environ +0,4 pt de croissance et +1,6 pt de PIB de compte courant ; légère désinflation (change).
# - Crise politique (coup réussi) : environ -2 pts de croissance, +2 pts d'inflation, -0,5 pt de compte courant.
APRIORI = AprioriExogenes(
    moyenne=np.array([[0.05, -0.02, 0.20], [-2.0, 2.0, -0.5]]),
    ecart_type_relatif=np.array([0.03, 0.8]),
)


@dataclass
class Scenario:
    """Hypothèses imposées. Syntaxe en ligne de commande :
    `cobalt=-30` (prix du cobalt -30 % la première année) ; `crise:COD=2027` (crise forcée) ;
    `crise_continentale=2027` (choc commun à tout le continent, du type 2009 ou 2020)."""

    nom: str = "reference"
    prix: dict[str, float] = field(default_factory=dict)
    crises: dict[str, set[int]] = field(default_factory=dict)
    crises_continentales: set[int] = field(default_factory=set)

    @classmethod
    def depuis_texte(cls, elements: list[str], nom: str | None = None) -> "Scenario":
        # Nom utilisable comme nom de fichier sur tous les systèmes (ni « : » ni « = »).
        nom = nom or re.sub(r"[^A-Za-z0-9+-]+", "_", "_".join(elements)).strip("_") or "reference"
        scenario = cls(nom=nom)
        for element in elements:
            if m := re.fullmatch(r"crise_continentale=(\d{4})", element):
                scenario.crises_continentales.add(int(m[1]))
            elif m := re.fullmatch(r"crise:([A-Za-z]{3})=(\d{4})", element):
                scenario.crises.setdefault(m[1].upper(), set()).add(int(m[2]))
            elif m := re.fullmatch(r"([a-z_]+)=([+-]?\d+(?:\.\d+)?)", element):
                if m[1] not in ressources.MATIERES:
                    raise ValueError(f"Matière inconnue « {m[1]} ». Choix : {', '.join(ressources.MATIERES)}")
                scenario.prix[m[1]] = float(m[2])
            else:
                raise ValueError(
                    f"Élément de scénario illisible : « {element} » "
                    "(ex. cobalt=-30, crise:COD=2027 ou crise_continentale=2027)"
                )
        return scenario

    @property
    def est_reference(self) -> bool:
        return not self.prix and not self.crises and not self.crises_continentales


@dataclass
class Contexte:
    termes_echange: pd.DataFrame  # iso3, annee, termes_echange
    crises: pd.DataFrame  # iso3, annee, crise_politique
    stabilite: pd.Series  # (iso3, annee) → PV.EST
    log_prix: pd.DataFrame | None
    expositions: dict[str, dict[str, float]]
    risque: geopolitique.ModeleRisque
    sources: dict[str, str]
    finances: pd.DataFrame | None = None  # (iso3, annee) × [dette, solde_budgetaire] (phase 9)
    # Sans base des coups d'État, « aucune crise recensée » ne veut pas dire « aucune crise » :
    # le modèle de risque garde alors son a priori au lieu d'apprendre qu'il n'y a jamais de coup.
    crises_connues: bool = True

    @classmethod
    def construire(
        cls,
        dossier_propre: Path,
        expositions: dict[str, dict[str, float]] | None = None,
        jusqu_a: int | None = None,
    ) -> "Contexte":
        sources = {}
        if expositions is None:
            expositions, sources["expositions"] = ressources.charger_expositions(dossier_propre)
        else:
            sources["expositions"] = "fournies par l'appelant"

        log_prix = ressources.charger_prix([dossier_propre, dossier_propre.parent / "externes"])
        sources["prix"] = (
            f"historique {int(log_prix.index.min())}-{int(log_prix.index.max())}, "
            f"{log_prix.shape[1]} matières" if log_prix is not None else "aucun fichier : volatilités par défaut"
        )

        fichier_coups = dossier_propre / "coups.parquet"
        if fichier_coups.exists():
            crises = pd.read_parquet(fichier_coups)
            sources["crises"] = f"{len(crises)} années de crise recensées (Powell & Thyne)"
        else:
            crises = pd.DataFrame(columns=["iso3", "annee", "crise_politique"])
            sources["crises"] = (
                "aucune base des coups d'État : risque a priori (stabilité politique WGI si disponible)"
            )

        stabilite = pd.Series(dtype=float, index=pd.MultiIndex.from_arrays([[], []], names=["iso3", "annee"]))
        fichier_bm = dossier_propre / "banque_mondiale.parquet"
        if fichier_bm.exists():
            bm = pd.read_parquet(fichier_bm)
            bm = bm[bm["indicateur"] == "PV.EST"]
            if not bm.empty:
                stabilite = bm.set_index(["iso3", "annee"])["valeur"].sort_index()
        sources["stabilite"] = f"{len(stabilite)} observations WGI" if len(stabilite) else "absente : stabilité moyenne"

        finances = dette.charger_finances(dossier_propre)
        sources["finances"] = (
            f"dette et solde budgétaire FMI, {finances.index.get_level_values('iso3').nunique()} pays"
            if len(finances) else "aucune donnée budgétaire FMI : pas de prévision de dette"
        )
        contexte = cls(
            ressources.indice_termes_echange(log_prix, expositions),
            crises,
            stabilite,
            log_prix,
            expositions,
            geopolitique.ModeleRisque(),
            sources,
            finances,
            crises_connues=fichier_coups.exists(),
        )
        return contexte.restreindre(jusqu_a)

    def restreindre(self, jusqu_a: int | None) -> "Contexte":
        """Contexte tel qu'il était connu à la fin de l'année `jusqu_a` (pour le backtesting)."""
        if jusqu_a is None:
            ctx = self
        else:
            garde_annee = lambda d: d[d["annee"] <= jusqu_a]  # noqa: E731
            ctx = replace(
                self,
                termes_echange=garde_annee(self.termes_echange),
                crises=garde_annee(self.crises),
                stabilite=self.stabilite[self.stabilite.index.get_level_values("annee") <= jusqu_a],
                log_prix=None if self.log_prix is None else self.log_prix[self.log_prix.index <= jusqu_a],
                finances=None if self.finances is None else self.finances[
                    self.finances.index.get_level_values("annee") <= jusqu_a
                ],
            )
        risque = geopolitique.ModeleRisque()
        if len(ctx.stabilite) and ctx.crises_connues:
            risque.ajuster(geopolitique.construire_table(ctx.stabilite, ctx.crises, jusqu_a))
        risque.ajuster_part_reussis(ctx.crises, jusqu_a)
        return replace(ctx, risque=risque)

    def historique(self, iso3: str, annees: np.ndarray) -> np.ndarray:
        """Exogènes observées (len(annees) × 2) ; 0 quand l'information manque."""
        te = self.termes_echange[self.termes_echange["iso3"] == iso3].set_index("annee")["termes_echange"]
        cr = self.crises[self.crises["iso3"] == iso3].set_index("annee")["crise_politique"]
        return np.column_stack([te.reindex(annees).fillna(0.0), cr.reindex(annees).fillna(0.0)]).astype(float)

    def stabilite_recente(self, iso3: str) -> float:
        if iso3 in self.stabilite.index.get_level_values("iso3"):
            return float(self.stabilite.loc[iso3].dropna().iloc[-1])
        return 0.0

    def simuler(
        self,
        iso3: str,
        annee_depart: int,
        horizon: int,
        nb: int,
        rng: np.random.Generator,
        scenario: Scenario | None = None,
        rng_commun: np.random.Generator | None = None,
        facteur=None,
    ) -> np.ndarray:
        """Trajectoires futures des exogènes : nb × horizon × 2 (prix, crise politique), plus les
        colonnes du facteur commun au continent si `facteur` est fourni (phase 7).

        `rng_commun` tire ce qui est commun à tous les pays (prix mondiaux, facteur commun) :
        avec la même graine pour tous les pays, la trajectoire n° i décrit le même monde partout.
        `rng` tire ce qui est propre au pays (crises politiques)."""
        scenario = scenario or Scenario()
        rng_commun = rng_commun or rng
        te = ressources.simuler_indice(
            self.expositions.get(iso3, {}), self.log_prix, horizon, nb, rng_commun, scenario.prix
        )
        commun = None
        if facteur is not None:
            commun = facteur.simuler(horizon, nb, rng_commun, sorted(scenario.crises_continentales), annee_depart)
        historique_crises = self.crises[self.crises["iso3"] == iso3].set_index("annee")["crise_politique"]
        crises = self.risque.simuler(
            self.stabilite_recente(iso3),
            historique_crises,
            annee_depart,
            horizon,
            nb,
            rng,
            scenario.crises.get(iso3),
        )
        exo = np.stack([te, crises], axis=-1)
        return exo if commun is None else np.concatenate([exo, commun], axis=-1)
