"""Import de fichiers téléchargés à la main, quand la collecte automatique est bloquée.

Usage :
    python -m simulateur.importer FICHIER [FICHIER ...] [--millesime AAAA-MM-JJ]

Exemples :
    python -m simulateur.importer ~/Téléchargements/API_NY.GDP.MKTP.KD.ZG_DS2_fr_csv_v2.zip
    python -m simulateur.importer WEOApr2025all.xlsx            # millésime lu dans le nom
    python -m simulateur.importer CMO-Historical-Data-Annual.xlsx  # Pink Sheet
    python -m simulateur.importer powell_thyne_coups_final.txt
    python -m simulateur.importer donnees_bceao.csv               # iso3, indicateur, annee, valeur

Le format est reconnu automatiquement. Les données sont fusionnées avec celles de data/propre :
une valeur importée remplace la valeur déjà présente pour le même pays, indicateur et année.
Ensuite : python -m simulateur.valider, puis python -m simulateur.tableau_de_bord --recalibrer.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from simulateur import config
from simulateur.ingestion import fichiers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Importer des fichiers téléchargés à la main.")
    parser.add_argument("fichiers", nargs="+", type=Path)
    parser.add_argument("--millesime", type=date.fromisoformat,
                        help="Date de publication du WEO (sinon lue dans le nom du fichier, ou aujourd'hui)")
    parser.add_argument("--dossier", type=Path, default=config.DOSSIER_PROPRE, help="Dossier de destination")
    args = parser.parse_args(argv)

    erreurs = 0
    for chemin in args.fichiers:
        if not chemin.exists():
            print(f"ERREUR {chemin} : fichier introuvable", file=sys.stderr)
            erreurs += 1
            continue
        try:
            imports = fichiers.lire_fichier(chemin, args.millesime)
        except Exception as exc:  # noqa: BLE001 - message lisible pour l'utilisateur
            print(f"ERREUR {chemin.name} : {exc}", file=sys.stderr)
            erreurs += 1
            continue
        for imp in imports:
            if imp.table.empty:
                print(f"{chemin.name} → {fichiers.resumer(imp)}")
                continue
            destination = fichiers.enregistrer(imp, args.dossier)
            print(f"{chemin.name} → {fichiers.resumer(imp)} → {destination}")
            if imp.type == "fmi_weo" and args.millesime is None and fichiers.millesime_depuis_nom(chemin.name) is None and imp.source_millesime != "contenu":
                print("  (millésime inconnu : date du jour retenue ; précisez --millesime AAAA-MM-JJ)")
            if imp.ignores:
                print(f"  Ignoré(s) : {', '.join(imp.ignores[:15])}{' …' if len(imp.ignores) > 15 else ''}")
    return 1 if erreurs else 0


if __name__ == "__main__":
    raise SystemExit(main())
