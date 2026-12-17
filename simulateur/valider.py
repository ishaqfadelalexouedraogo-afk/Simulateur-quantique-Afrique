"""Point d'entrée de la phase 4 : validation approfondie et rapport.

Usage :
    python -m simulateur.valider                 # données réelles (après la phase 1)
    python -m simulateur.valider --demo          # données FICTIVES, pour tester
    python -m simulateur.valider --depuis 2005 --horizon 3

Sorties dans data/validation/ : rapport.md (avec graphiques), tables CSV et
facteurs_recalibration.csv (utilisé par `python -m simulateur.prevision --recalibrer`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from simulateur import config
from simulateur.modele import demo, donnees, evaluation, rapport, validation
from simulateur.modele.exogenes import Contexte

MENTION_DEMO = "DONNÉES FICTIVES – démonstration"


def dossiers(est_demo: bool) -> tuple[Path, Path]:
    if est_demo:
        return config.DOSSIER_DONNEES / "demo", config.DOSSIER_DONNEES / "validation_demo"
    return config.DOSSIER_PROPRE, config.DOSSIER_DONNEES / "validation"


def executer(
    dossier_propre: Path,
    dossier_sortie: Path,
    depuis: int = 2005,
    horizon: int = 3,
    nb_trajectoires: int = 2000,
    comparer_variantes: bool = True,
    coupure: int | None = None,
    est_demo: bool = False,
) -> dict:
    panel = donnees.charger_panel(dossier_propre)
    contexte = Contexte.construire(dossier_propre)
    print(f"Backtesting complet depuis {depuis}, horizons 1 à {horizon}…")
    detail = validation.backtester(panel, depuis, horizon=horizon, nb_trajectoires=nb_trajectoires, contexte=contexte)
    if detail.empty:
        raise ValueError("Aucune prévision hors échantillon : période trop courte ou données insuffisantes.")

    origines = sorted(detail["origine"].unique())
    coupure = coupure or int(origines[len(origines) // 2])
    sections = {
        "calibration": evaluation.tableau_calibration(detail, ["variable", "horizon"]),
        "calibration_pays": evaluation.tableau_calibration(detail[detail["horizon"] == 1], ["iso3", "variable"]),
        "precision": evaluation.tableau_precision(detail),
        "fmi": evaluation.comparer_fmi(detail, evaluation.charger_previsions_fmi_historiques(dossier_propre)),
        "brier": evaluation.score_brier(detail),
        "episodes": evaluation.episodes_extremes(detail).round(2),
        "recalibration_test": evaluation.evaluer_recalibration(detail, coupure),
        "recalibration_probabilites_test": evaluation.evaluer_recalibration_probabilites(detail, coupure),
        "facteurs": evaluation.filtrer_platt(
            evaluation.facteurs_recalibration(detail), evaluation.evaluer_recalibration_probabilites(detail, coupure)
        ),
        "annees": evaluation.couverture_par_annee(detail),
    }
    complet = "avec contexte et chocs communs"
    if comparer_variantes:
        print("Comparaison avec le modèle sans contexte (phase 2) et sans chocs communs (phase 3)…")
        sans = validation.backtester(panel, depuis, horizon=horizon, nb_trajectoires=nb_trajectoires)
        sans_communs = validation.backtester(
            panel, depuis, horizon=horizon, nb_trajectoires=nb_trajectoires, contexte=contexte,
            chocs_communs_actifs=False,
        )
        sections["variantes"] = evaluation.comparer_variantes(
            {"phase 2 (macro seule)": sans, "phase 3 (avec contexte)": sans_communs, complet: detail}
        )
        sections["annees_sans_chocs_communs"] = evaluation.couverture_par_annee(sans_communs)
    else:
        sections["variantes"] = evaluation.comparer_variantes({complet: detail})

    dossier_sortie.mkdir(parents=True, exist_ok=True)
    detail.to_csv(dossier_sortie / "backtest_detail.csv", index=False)
    for nom, table in sections.items():
        table.to_csv(dossier_sortie / f"{nom}.csv", index=False)
    sections["facteurs"].to_csv(dossier_sortie / "facteurs_recalibration.csv", index=False)

    mention = MENTION_DEMO if est_demo else None
    rapport.graphique_calibration(evaluation.couverture_par_niveau(detail), dossier_sortie / "calibration.png", mention)
    rapport.graphique_pit(evaluation.histogramme_pit(detail), dossier_sortie / "pit.png", mention)
    rapport.graphique_couverture_pays(sections["calibration_pays"], dossier_sortie / "couverture_pays.png", mention)
    rapport.graphique_fiabilite(evaluation.fiabilite(detail), dossier_sortie / "fiabilite.png", mention)
    parametres = {
        "depuis": origines[0], "jusqu_a": origines[-1], "horizon": horizon, "nb_previsions": len(detail),
        "coupure": coupure,
    }
    rapport.ecrire_markdown(dossier_sortie / "rapport.md", sections, mention, parametres)
    return sections


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validation approfondie du simulateur (phase 4).")
    parser.add_argument("--demo", action="store_true", help="Utiliser des données FICTIVES générées localement")
    parser.add_argument("--depuis", type=int, default=2005, help="Première année d'origine des prévisions")
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--trajectoires", type=int, default=2000)
    parser.add_argument("--coupure", type=int, help="Année séparant estimation et test de la recalibration")
    parser.add_argument("--sans-comparaison", action="store_true", help="Ne pas re-tester le modèle de la phase 2")
    args = parser.parse_args(argv)

    dossier_propre, dossier_sortie = dossiers(args.demo)
    if args.demo:
        demo.ecrire(dossier_propre)
        print(f"ATTENTION : {MENTION_DEMO}. Les résultats ne décrivent aucun pays réel.")
    try:
        sections = executer(
            dossier_propre, dossier_sortie, args.depuis, args.horizon, args.trajectoires,
            not args.sans_comparaison, args.coupure, args.demo,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    print("\nLa promesse « 90 % » est-elle tenue ?")
    print(rapport.synthese_globale(sections["calibration"]).replace("**", ""))
    if not sections["recalibration_test"].empty:
        print("\nRecalibration (testée hors échantillon) :")
        print(sections["recalibration_test"].to_string(index=False))
    if not sections["recalibration_probabilites_test"].empty:
        print("\nRecalibration des probabilités d'événements (testée hors échantillon) :")
        print(sections["recalibration_probabilites_test"].to_string(index=False))
    print(f"\nRapport : {dossier_sortie / 'rapport.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
