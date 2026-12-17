"""Phase 5 : tableau de bord interactif, en un seul fichier HTML autonome.

Le fichier s'ouvre dans n'importe quel navigateur, sans serveur ni connexion Internet, et peut
être envoyé par courriel. Les scénarios sont pré-calculés en Python (choc sur les prix des
matières exportées de -50 % à +50 %, avec ou sans crise politique) : la page bascule de l'un
à l'autre instantanément.

Usage :
    python -m simulateur.tableau_de_bord                 # données réelles → data/tableau_de_bord.html
    python -m simulateur.tableau_de_bord --demo          # données FICTIVES
    python -m simulateur.tableau_de_bord --recalibrer    # intervalles recalibrés (phase 4)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from simulateur import config
from simulateur.modele import demo, donnees, ressources
from simulateur.modele.exogenes import Contexte, Scenario
from simulateur.modele.preparation import ajuster
from simulateur.prevision import agreger_continent, projeter

GABARIT = Path(__file__).parent / "modele" / "gabarit_tableau.html"
CHOCS_PRIX = list(range(-50, 51, 10))
NB_ANNEES_HISTORIQUE = 15
MENTION_DEMO = "DONNÉES FICTIVES – démonstration"

NOMS_PAYS = config.NOMS_PAYS
NOMS_TOUTES = [v.nom for v in donnees.TOUTES_VARIABLES]

# Carte schématique (« tile grid ») : une case par pays, position approximative (ligne, colonne).
GRILLE_AFRIQUE = {
    "MAR": (0, 2), "DZA": (0, 3), "TUN": (0, 4), "LBY": (0, 5), "EGY": (0, 6),
    "MRT": (1, 1), "MLI": (1, 2), "NER": (1, 3), "TCD": (1, 4), "SDN": (1, 5), "ERI": (1, 6), "DJI": (1, 7),
    "CPV": (2, 0), "SEN": (2, 1), "BFA": (2, 2), "NGA": (2, 3), "CAF": (2, 4), "SSD": (2, 5), "ETH": (2, 6),
    "SOM": (2, 7),
    "GMB": (3, 0), "GNB": (3, 1), "GHA": (3, 2), "BEN": (3, 3), "CMR": (3, 4), "UGA": (3, 5), "KEN": (3, 6),
    "GIN": (4, 0), "CIV": (4, 1), "TGO": (4, 2), "GNQ": (4, 3), "COG": (4, 4), "RWA": (4, 5), "TZA": (4, 6),
    "SYC": (4, 8),
    "SLE": (5, 0), "LBR": (5, 1), "STP": (5, 2), "GAB": (5, 3), "COD": (5, 4), "BDI": (5, 5), "MWI": (5, 6),
    "COM": (5, 7),
    "AGO": (6, 3), "ZMB": (6, 4), "MOZ": (6, 5), "MDG": (6, 7), "MUS": (6, 8),
    "NAM": (7, 3), "BWA": (7, 4), "ZWE": (7, 5),
    "ZAF": (8, 4), "LSO": (8, 5), "SWZ": (8, 6),
}


def _resume_compact(resume: pd.DataFrame) -> dict:
    sortie = {}
    for variable, g in resume.groupby("variable"):
        g = g.sort_values("annee")
        sortie[variable] = {q: [round(float(v), 1) for v in g[q]] for q in ["q05", "q25", "q50", "q75", "q95"]}
    return sortie


SUFFIXE_PERIODE = ", au moins une année"


def _probas_compactes(probas: pd.DataFrame) -> dict:
    """{événement: {"annuel": [p par année], "periode": p sur tout l'horizon}}."""
    sortie: dict = {}
    for _, ligne in probas.iterrows():
        evenement = ligne["evenement"]
        if evenement.endswith(SUFFIXE_PERIODE):
            cle = evenement.removesuffix(SUFFIXE_PERIODE)
            sortie.setdefault(cle, {"annuel": [], "periode": None})["periode"] = round(float(ligne["probabilite"]), 2)
        else:
            sortie.setdefault(evenement, {"annuel": [], "periode": None})["annuel"].append(
                round(float(ligne["probabilite"]), 2)
            )
    return sortie


def sources_disponibles(dossier_propre: Path) -> dict:
    """Sources présentes ou absentes, pour qu'un lecteur sache sur quoi reposent les chiffres."""
    presentes, manquantes = [], []
    fmi = sorted(dossier_propre.glob("fmi_weo_*.parquet"))
    (presentes.append(f"FMI WEO ({fmi[-1].stem.removeprefix('fmi_weo_')})") if fmi else manquantes.append("FMI WEO"))
    for fichier, nom, absent in [
        ("banque_mondiale.parquet", "Banque mondiale", "Banque mondiale (le FMI la remplace)"),
        ("coups.parquet", "coups d'État (Powell et Thyne)", "coups d'État : risque politique par défaut, identique pour tous les pays"),
        ("prix_matieres.csv", "prix des matières premières", "prix des matières premières"),
        ("expositions.csv", "UN Comtrade", "UN Comtrade (parts d'exportation approximatives)"),
    ]:
        (presentes.append(nom) if (dossier_propre / fichier).exists() else manquantes.append(absent))
    return {"presentes": presentes, "manquantes": manquantes}


def construire_donnees(
    dossier_propre: Path,
    horizon: int = 5,
    nb_trajectoires: int = 2000,
    facteurs: pd.DataFrame | None = None,
    dossier_validation: Path | None = None,
    est_demo: bool = False,
    pays_retenus: list[str] | None = None,
) -> dict:
    panel = donnees.charger_panel(dossier_propre)
    if pays_retenus:
        panel = panel[panel.index.get_level_values("iso3").isin(pays_retenus)]
    contexte = Contexte.construire(dossier_propre)
    modele = ajuster(panel, contexte=contexte)
    fmi = donnees.previsions_fmi(dossier_propre)
    fichier_expo = dossier_propre / "expositions.csv"
    annees_comtrade = (
        pd.read_csv(fichier_expo).groupby("iso3")["annee"].first().to_dict() if fichier_expo.exists() else {}
    )

    pays = {}
    traj_continent = {False: {}, True: {}}  # sans / avec crise continentale forcée
    combinaisons = [(crise, continent) for continent in (False, True) for crise in (False, True)]
    for iso3, post in modele.pays.items():
        print(f"  {iso3} : {len(CHOCS_PRIX) * len(combinaisons)} scénarios…")
        premiere = post.derniere_annee + 1
        annees = list(range(premiere, premiere + horizon))
        exposition = contexte.expositions.get(iso3, {})
        principales = sorted(exposition.items(), key=lambda kv: -kv[1])[:3]
        profil = config.PAYS_PILOTES.get(iso3, {}).get("profil") or (
            "Exportations : " + ", ".join(f"{ressources.MATIERES[c].libelle.lower()} ({w:.0%})" for c, w in principales)
            if principales else "Aucune matière première modélisée parmi les principales exportations"
        )
        scenarios = {}
        for crise, continent in combinaisons:
            for choc in CHOCS_PRIX:
                hypotheses = [f"{c}={choc}" for c in exposition if choc != 0]
                if crise:
                    hypotheses.append(f"crise:{iso3}={premiere}")
                if continent:
                    hypotheses.append(f"crise_continentale={premiere}")
                scenario = Scenario.depuis_texte(hypotheses) if hypotheses else None
                resume, probas, traj = projeter(
                    modele, contexte, iso3, horizon, nb_trajectoires, scenario, facteurs, avec_trajectoires=True
                )
                if choc == 0 and not crise:
                    traj_continent[continent][iso3] = traj
                scenarios[f"{choc}|{int(crise)}|{int(continent)}"] = {
                    "q": _resume_compact(resume), "p": _probas_compactes(probas)
                }

        historique = panel.loc[iso3]
        if contexte.finances is not None and iso3 in contexte.finances.index.get_level_values("iso3"):
            historique = historique.join(contexte.finances.loc[iso3], how="outer")
        historique = historique.reindex(columns=NOMS_TOUTES).iloc[-NB_ANNEES_HISTORIQUE:]
        fmi_pays = fmi[(fmi["iso3"] == iso3) & fmi["annee"].isin(annees)] if not fmi.empty else pd.DataFrame()
        pays[iso3] = {
            "nom": config.nom_pays(iso3),
            "region": config.REGION_DU_PAYS.get(iso3, "Autre"),
            "profil": profil,
            "source_exposition": (
                f"UN Comtrade {annees_comtrade[iso3]}" if iso3 in annees_comtrade else "table indicative (approximative)"
            ),
            "annees": annees,
            "historique": {
                "annees": [int(a) for a in historique.index],
                **{v: [None if pd.isna(x) else round(float(x), 2) for x in historique[v]] for v in NOMS_TOUTES},
            },
            "fmi": {
                v: {str(int(a)): round(float(x), 2) for a, x in fmi_pays[fmi_pays["variable"] == v][["annee", "valeur"]].values}
                for v in NOMS_TOUTES
            } if not fmi_pays.empty else {},
            "exposition": [
                {"matiere": ressources.MATIERES[c].libelle, "part": round(w, 3)}
                for c, w in sorted(exposition.items(), key=lambda kv: -kv[1])
            ],
            "stabilite": round(contexte.stabilite_recente(iso3), 2),
            "nb_annees_estimation": post.nb_obs,
            "scenarios": scenarios,
        }

    calibration = []
    if dossier_validation is not None and (dossier_validation / "calibration.csv").exists():
        calibration = pd.read_csv(dossier_validation / "calibration.csv").to_dict(orient="records")

    effets = pd.DataFrame(
        modele.B_commun[1 + len(donnees.NOMS): 3 + len(donnees.NOMS)],
        index=["termes_echange", "crise_politique"], columns=donnees.NOMS,
    ).round(3)
    continent = None
    if modele.facteur_commun is not None:
        f = modele.facteur_commun
        def lignes(t):
            t = t[t["annee"].map(lambda a: isinstance(a, (int, np.integer)))]
            return [{k: (int(v) if k in ("annee", "nb_pays") else round(float(v), 3)) for k, v in r.items() if pd.notna(v)}
                    for r in t.to_dict(orient="records")]
        reference_c, crise_c = agreger_continent(modele, traj_continent[False]), agreger_continent(modele, traj_continent[True])
        periode = lambda t: float(t.loc[~t["annee"].map(lambda a: isinstance(a, (int, np.integer))), "p_crise_generalisee"].iloc[0])  # noqa: E731
        hist = f.historique["croissance"]
        continent = {
            "p_crise_annuelle": round(f.p_crise, 3),
            "annees_crise": f.annees_crise,
            "reference": lignes(reference_c), "crise": lignes(crise_c),
            "p_periode": {"reference": round(periode(reference_c), 3), "crise": round(periode(crise_c), 3)},
            "historique": {"annees": [int(a) for a in hist.index], "croissance": [round(float(x), 2) for x in hist]},
        }
    return {
        "genere_le": date.today().isoformat(),
        "demo": est_demo,
        "mention": MENTION_DEMO if est_demo else None,
        "provenance": sources_disponibles(dossier_propre),
        "recalibre": facteurs is not None,
        "nb_trajectoires": nb_trajectoires,
        "chocs": CHOCS_PRIX,
        "variables": [{"nom": v.nom, "libelle": v.libelle, "unite": v.unite} for v in donnees.TOUTES_VARIABLES],
        "variables_modele": [{"nom": v.nom, "libelle": v.libelle, "unite": v.unite} for v in donnees.VARIABLES],
        "pays": pays,
        "grille": {iso: {"ligne": l, "colonne": c, "nom": NOMS_PAYS[iso]} for iso, (l, c) in GRILLE_AFRIQUE.items()},
        "regions": list(config.REGIONS),
        "nb_obs_ecartees": modele.nb_obs_ecartees,
        "continent": continent,
        "calibration": calibration,
        "effets": {k: v for k, v in effets.to_dict(orient="index").items()},
        "risque_politique": {"beta": [round(float(b), 3) for b in contexte.risque.beta],
                             "nb_crises": contexte.risque.nb_crises},
        "sources": contexte.sources,
    }


def ecrire_html(donnees_tableau: dict, chemin: Path) -> Path:
    # « </ » est échappé pour qu'aucune donnée ne puisse fermer la balise <script>.
    charge = json.dumps(donnees_tableau, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    html = GABARIT.read_text(encoding="utf-8").replace("/*__DONNEES__*/null", charge)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(html, encoding="utf-8")
    return chemin


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tableau de bord interactif (phase 5).")
    parser.add_argument("--demo", action="store_true", help="Utiliser des données FICTIVES générées localement")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--trajectoires", type=int, default=2000, help="Par scénario (44 scénarios par pays)")
    parser.add_argument("--recalibrer", action="store_true", help="Appliquer les facteurs de la phase 4")
    parser.add_argument("--sortie", type=Path, help="Fichier HTML à écrire")
    args = parser.parse_args(argv)

    if args.demo:
        dossier_propre = config.DOSSIER_DONNEES / "demo"
        dossier_validation = config.DOSSIER_DONNEES / "validation_demo"
        sortie = args.sortie or config.DOSSIER_DONNEES / "tableau_de_bord_demo.html"
        demo.ecrire(dossier_propre)
        print(f"ATTENTION : {MENTION_DEMO}. Les résultats ne décrivent aucun pays réel.")
    else:
        dossier_propre = config.DOSSIER_PROPRE
        dossier_validation = config.DOSSIER_DONNEES / "validation"
        sortie = args.sortie or config.DOSSIER_DONNEES / "tableau_de_bord.html"

    facteurs = None
    if args.recalibrer:
        fichier = dossier_validation / "facteurs_recalibration.csv"
        if not fichier.exists():
            print(f"Erreur : {fichier} introuvable. Lancez d'abord « python -m simulateur.valider »"
                  + (" --demo" if args.demo else "") + ".", file=sys.stderr)
            return 1
        facteurs = pd.read_csv(fichier)

    try:
        contenu = construire_donnees(
            dossier_propre, args.horizon, args.trajectoires, facteurs, dossier_validation, args.demo
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
    ecrire_html(contenu, sortie)
    print(f"\nTableau de bord : {sortie} ({sortie.stat().st_size / 1024:.0f} Ko). Ouvrez-le dans un navigateur.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
