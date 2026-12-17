"""Point d'entrée de la phase 1 : collecte, archivage et contrôle qualité.

Usage :
    python -m simulateur.collecte                      # toutes les sources, 54 pays
    python -m simulateur.collecte --pilotes            # 8 pays pilotes seulement
    python -m simulateur.collecte --source fmi
    python -m simulateur.collecte --pays CIV BFA --annee-fin 2024
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pandas as pd

from simulateur import config, qualite
from simulateur.ingestion import banque_mondiale, comtrade, coups, fmi
from simulateur.ingestion.http import creer_session


def _archiver_brut(dossier: Path, bruts: dict) -> None:
    dossier.mkdir(parents=True, exist_ok=True)
    for code, contenu in bruts.items():
        (dossier / f"{code}.json").write_text(json.dumps(contenu, ensure_ascii=False), encoding="utf-8")


def _ecrire_catalogue(dossier: Path) -> None:
    lignes = [{**asdict(i), "fournisseur": "banque_mondiale"} for i in config.INDICATEURS_BANQUE_MONDIALE]
    lignes += [{**asdict(i), "fournisseur": "fmi_weo"} for i in config.INDICATEURS_FMI]
    pd.DataFrame(lignes).to_csv(dossier / "catalogue_indicateurs.csv", index=False)
    pays = pd.DataFrame(
        [
            {
                "iso3": iso3,
                "nom": config.nom_pays(iso3),
                "region": config.REGION_DU_PAYS[iso3],
                "pilote": iso3 in config.PAYS_PILOTES,
                "profil": config.PAYS_PILOTES.get(iso3, {}).get("profil", ""),
            }
            for iso3 in config.PAYS_AFRIQUE
        ]
    )
    pays.to_csv(dossier / "pays.csv", index=False)


def executer(
    sources: list[str],
    pays: list[str],
    annee_debut: int,
    annee_fin: int,
    dossier_donnees: Path = config.DOSSIER_DONNEES,
    session=None,
    millesime: date | None = None,
) -> dict[str, dict[str, str]]:
    """Lance la collecte et renvoie les erreurs par source."""
    millesime = millesime or date.today()
    session = session or creer_session()
    dossier_brut = dossier_donnees / "brut"
    dossier_propre = dossier_donnees / "propre"
    dossier_propre.mkdir(parents=True, exist_ok=True)
    _ecrire_catalogue(dossier_propre)
    toutes_erreurs: dict[str, dict[str, str]] = {}

    if "banque_mondiale" in sources:
        indicateurs = config.INDICATEURS_BANQUE_MONDIALE
        print(f"Banque mondiale : {len(indicateurs)} indicateurs, {len(pays)} pays…")
        table, bruts, erreurs = banque_mondiale.collecter(session, pays, indicateurs, annee_debut, annee_fin)
        _archiver_brut(dossier_brut / "banque_mondiale" / millesime.isoformat(), bruts)
        if not table.empty:
            table.to_parquet(dossier_propre / "banque_mondiale.parquet", index=False)
            rapport = qualite.couverture(table, pays, [i.code for i in indicateurs], annee_debut, annee_fin)
            rapport.to_csv(dossier_propre / "couverture_banque_mondiale.csv", index=False)
            print(f"  {len(table)} observations.\n" + qualite.resume_texte(rapport))
        toutes_erreurs["banque_mondiale"] = erreurs

    if "fmi" in sources:
        indicateurs = config.INDICATEURS_FMI
        print(f"FMI (WEO) : {len(indicateurs)} indicateurs, {len(pays)} pays…")
        table, bruts, erreurs = fmi.collecter(session, pays, indicateurs, annee_debut, millesime)
        _archiver_brut(dossier_brut / "fmi_weo" / millesime.isoformat(), bruts)
        if not table.empty:
            # Un fichier par millésime : on garde l'historique des prévisions du FMI.
            table.to_parquet(dossier_propre / f"fmi_weo_{millesime.isoformat()}.parquet", index=False)
            observe = table[~table["est_prevision"]]
            rapport = qualite.couverture(observe, pays, [i.code for i in indicateurs], annee_debut, millesime.year - 1)
            rapport.to_csv(dossier_propre / "couverture_fmi.csv", index=False)
            nb_prev = int(table["est_prevision"].sum())
            print(f"  {len(table)} observations dont {nb_prev} prévisions FMI.\n" + qualite.resume_texte(rapport))
        toutes_erreurs["fmi"] = erreurs

    if "coups" in sources:
        print("Coups d'État (Powell & Thyne)…")
        try:
            table = coups.telecharger(session)
        except Exception as exc:  # noqa: BLE001 - source facultative, on signale et on continue
            toutes_erreurs["coups"] = {"powell_thyne": str(exc)}
        else:
            table.to_parquet(dossier_propre / "coups.parquet", index=False)
            print(f"  {len(table)} années de crise dans {table['iso3'].nunique()} pays africains.")
            toutes_erreurs["coups"] = {}

    if "comtrade" in sources:
        print(f"UN Comtrade : parts des matières dans les exportations, {len(pays)} pays (≈ 2 s par pays)…")
        table, erreurs = comtrade.collecter(session, pays)
        fichier = dossier_propre / "expositions.csv"
        if fichier.exists():  # on complète le fichier existant : une collecte partielle n'efface rien
            ancien = pd.read_csv(fichier)
            table = pd.concat([ancien[~ancien["iso3"].isin(table["iso3"])], table], ignore_index=True)
        if not table.empty:
            table.sort_values(["iso3", "matiere"]).to_csv(fichier, index=False)
            print(f"  {table['iso3'].nunique()} pays couverts au total ; les autres gardent la table indicative.")
        # Pays sans déclaration : information, pas une panne.
        toutes_erreurs["comtrade"] = erreurs

    for source, erreurs in toutes_erreurs.items():
        for code, message in erreurs.items():
            print(f"ERREUR {source} / {code} : {message}", file=sys.stderr)
    return toutes_erreurs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collecte des données macroéconomiques (phase 1).")
    parser.add_argument("--source", choices=["banque_mondiale", "fmi", "coups", "comtrade", "toutes"], default="toutes")
    parser.add_argument("--pays", nargs="+", help="Codes ISO3 (par défaut : les 54 pays africains)")
    parser.add_argument("--pilotes", action="store_true", help="Seulement les 8 pays pilotes")
    parser.add_argument("--annee-debut", type=int, default=config.ANNEE_DEBUT)
    parser.add_argument("--annee-fin", type=int, default=date.today().year - 1)
    args = parser.parse_args(argv)

    sources = ["banque_mondiale", "fmi", "coups", "comtrade"] if args.source == "toutes" else [args.source]
    if args.pays:
        pays = [p.upper() for p in args.pays]
    elif args.pilotes:
        pays = list(config.PAYS_PILOTES)
    else:
        pays = config.PAYS_AFRIQUE
    erreurs = executer(sources, pays, args.annee_debut, args.annee_fin)
    nb_attendus = sum(
        {
            "banque_mondiale": len(config.INDICATEURS_BANQUE_MONDIALE),
            "fmi": len(config.INDICATEURS_FMI),
            "coups": 1,
            "comtrade": len(pays),
        }[s]
        for s in sources
    )
    nb_erreurs = sum(len(e) for e in erreurs.values())
    if nb_erreurs == nb_attendus:
        print("Échec : aucun indicateur n'a pu être collecté.", file=sys.stderr)
        print("Si le site bloque la collecte automatique, téléchargez les fichiers à la main puis :\n"
              "  python -m simulateur.importer FICHIER  (voir la section « Importer » du README)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
