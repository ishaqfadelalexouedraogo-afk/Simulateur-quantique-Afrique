"""Point d'entrée de la phase 2 : estimation, simulation, graphiques et backtesting.

Usage :
    python -m simulateur.prevision                     # données réelles (après la phase 1)
    python -m simulateur.prevision --demo              # données FICTIVES, pour tester
    python -m simulateur.prevision --horizon 5 --backtest-depuis 2010
"""

from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import pandas as pd

from simulateur import config
from simulateur.modele import demo, donnees, graphiques, simulation, validation
from simulateur.modele.preparation import ajuster

MENTION_DEMO = "DONNÉES FICTIVES – démonstration"


def executer(
    dossier_propre: Path,
    dossier_resultats: Path,
    horizon: int = 5,
    nb_trajectoires: int = 10_000,
    pays: list[str] | None = None,
    backtest_depuis: int | None = 2010,
    est_demo: bool = False,
) -> dict[str, pd.DataFrame]:
    panel = donnees.charger_panel(dossier_propre)
    if pays:
        panel = panel[panel.index.get_level_values("iso3").isin(pays)]
    modele = ajuster(panel)
    ignores = sorted(set(panel.index.get_level_values("iso3")) - set(modele.pays))
    if ignores:
        print(f"Pays ignorés (moins de {modele.nb_obs_min} années consécutives complètes) : {', '.join(ignores)}")

    fmi = donnees.previsions_fmi(dossier_propre)
    resumes, probas = [], []
    dossier_resultats.mkdir(parents=True, exist_ok=True)
    for iso3, post in modele.pays.items():
        premiere = post.derniere_annee + 1
        traj = simulation.simuler(modele, iso3, horizon, nb_trajectoires, graine=zlib.crc32(iso3.encode()))
        resume = simulation.resumer(traj, iso3, premiere)
        resumes.append(resume)
        probas.append(simulation.probabilites(traj, iso3, premiere))
        nom = config.PAYS_PILOTES.get(iso3, {}).get("nom", iso3)
        graphiques.eventail(
            panel.loc[iso3],
            resume,
            f"{nom} – prévisions probabilistes {premiere}-{premiere + horizon - 1}",
            dossier_resultats / "graphiques" / f"{iso3}.png",
            fmi[fmi["iso3"] == iso3] if not fmi.empty else None,
            MENTION_DEMO if est_demo else None,
        )
        print(f"  {iso3} : {post.nb_obs} années d'estimation, départ {post.derniere_annee}")

    sorties = {
        "previsions": pd.concat(resumes, ignore_index=True).round(2),
        "probabilites": pd.concat(probas, ignore_index=True).round(3),
    }
    if backtest_depuis is not None:
        print(f"Backtesting depuis {backtest_depuis} (ré-estimation chaque année)…")
        detail = validation.backtester(panel, backtest_depuis, horizon=min(horizon, 3))
        sorties["backtest_detail"] = detail
        sorties["backtest"] = validation.synthese(detail)

    for nom, table in sorties.items():
        table.to_csv(dossier_resultats / f"{nom}.csv", index=False)
    return sorties


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prévisions probabilistes (phase 2).")
    parser.add_argument("--demo", action="store_true", help="Utiliser des données FICTIVES générées localement")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--trajectoires", type=int, default=10_000)
    parser.add_argument("--pays", nargs="+", help="Codes ISO3 (par défaut : tous les pays disponibles)")
    parser.add_argument("--backtest-depuis", type=int, default=2010)
    parser.add_argument("--sans-backtest", action="store_true")
    args = parser.parse_args(argv)

    if args.demo:
        dossier_propre = config.DOSSIER_DONNEES / "demo"
        dossier_resultats = config.DOSSIER_DONNEES / "resultats_demo"
        demo.ecrire(dossier_propre)
        print(f"ATTENTION : {MENTION_DEMO}. Les résultats ne décrivent aucun pays réel.")
    else:
        dossier_propre = config.DOSSIER_PROPRE
        dossier_resultats = config.DOSSIER_DONNEES / "resultats"

    try:
        sorties = executer(
            dossier_propre,
            dossier_resultats,
            args.horizon,
            args.trajectoires,
            [p.upper() for p in args.pays] if args.pays else None,
            None if args.sans_backtest else args.backtest_depuis,
            args.demo,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    if "backtest" in sorties and not sorties["backtest"].empty:
        print("\nCalibration hors échantillon (cible : couverture_90 ≈ 0,90) :")
        print(sorties["backtest"].to_string(index=False))
    print(f"\nRésultats écrits dans {dossier_resultats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
