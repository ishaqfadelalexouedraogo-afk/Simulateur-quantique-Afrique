"""Point d'entrée des phases 2 et 3 : estimation, simulation, scénarios, graphiques et backtesting.

Usage :
    python -m simulateur.prevision                          # données réelles (après la phase 1)
    python -m simulateur.prevision --demo                   # données FICTIVES, pour tester
    python -m simulateur.prevision --scenario cobalt=-30 crise:COD=2027
    python -m simulateur.prevision --sans-contexte          # modèle de la phase 2 seul
"""

from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from simulateur import config
from simulateur.modele import chocs_communs, demo, dette, donnees, evaluation, graphiques, simulation, validation
from simulateur.modele.exogenes import Contexte, Scenario
from simulateur.modele.preparation import ajuster

MENTION_DEMO = "DONNÉES FICTIVES – démonstration"


def projeter(modele, contexte, iso3, horizon, nb_trajectoires, scenario, facteurs=None, avec_trajectoires=False):
    """Même graine pour la référence et le scénario : les écarts ne viennent que des hypothèses.

    Ce qui est commun au continent (prix mondiaux, facteur commun) est tiré avec une graine qui ne
    dépend que de l'année de départ : la trajectoire n° i décrit le même monde pour tous les pays."""
    graine = zlib.crc32(iso3.encode())
    post = modele.pays[iso3]
    exo = None
    if contexte is not None:
        exo = contexte.simuler(
            iso3, post.derniere_annee, horizon, nb_trajectoires, np.random.default_rng(graine), scenario,
            rng_commun=np.random.default_rng(post.derniere_annee), facteur=modele.facteur_commun,
        )
    traj = simulation.simuler(modele, iso3, horizon, nb_trajectoires, graine=graine, exogenes=exo)
    premiere = post.derniere_annee + 1
    crises = exo[:, :, 1] if exo is not None else None
    # Dette publique (phase 9) : identité comptable sur les trajectoires de croissance et d'inflation.
    finances = None
    if modele.dette is not None:
        finances = modele.dette.simuler(
            iso3, post.derniere_annee, traj[:, :, donnees.NOMS.index("croissance")],
            traj[:, :, donnees.NOMS.index("inflation")], crises, np.random.default_rng([graine, 9]),
        )

    def _probas(t, f):
        p = simulation.probabilites(t, iso3, premiere, crises)
        return p if f is None else pd.concat([p, dette.probabilites(f, iso3, premiere)], ignore_index=True)

    if facteurs is not None:
        brutes = _probas(traj, finances)
        traj = evaluation.appliquer_recalibration(traj, facteurs, donnees.NOMS)
        if finances is not None:
            finances = evaluation.appliquer_recalibration(finances, facteurs, dette.NOMS_DETTE)
        probas = evaluation.appliquer_recalibration_probabilites(brutes, _probas(traj, finances), facteurs, premiere)
    else:
        probas = _probas(traj, finances)
    resume = simulation.resumer(traj, iso3, premiere)
    if finances is not None:
        resume = pd.concat([resume, dette.resumer(finances, iso3, premiere)], ignore_index=True)
    sortie = (resume, probas)
    return (*sortie, traj) if avec_trajectoires else sortie


def agreger_continent(modele, trajectoires: dict[str, np.ndarray]) -> pd.DataFrame:
    """Agrégats continentaux, sur les pays qui partent de la même année (la plus fréquente)."""
    if not trajectoires:
        return pd.DataFrame()
    departs = pd.Series({p: modele.pays[p].derniere_annee for p in trajectoires})
    depart = int(departs.mode().max())
    retenus = departs.index[departs == depart]
    j = donnees.NOMS.index("croissance")
    return chocs_communs.agregats(
        {p: trajectoires[p][:, :, j] < 0 for p in retenus}, {p: trajectoires[p][:, :, j] for p in retenus}, depart + 1
    )


def executer(
    dossier_propre: Path,
    dossier_resultats: Path,
    horizon: int = 5,
    nb_trajectoires: int = 10_000,
    pays: list[str] | None = None,
    backtest_depuis: int | None = 2010,
    est_demo: bool = False,
    avec_contexte: bool = True,
    scenario: Scenario | None = None,
    facteurs: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    panel = donnees.charger_panel(dossier_propre)
    if pays:
        panel = panel[panel.index.get_level_values("iso3").isin(pays)]
    contexte = Contexte.construire(dossier_propre) if avec_contexte else None
    if contexte is not None:
        for nom, description in contexte.sources.items():
            print(f"Contexte – {nom} : {description}")
    modele = ajuster(panel, contexte=contexte)
    ignores = sorted(set(panel.index.get_level_values("iso3")) - set(modele.pays))
    if ignores:
        print(f"Pays ignorés (moins de {modele.nb_obs_min} années consécutives complètes) : {', '.join(ignores)}")

    fmi = donnees.previsions_fmi(dossier_propre)
    resumes, probas, ecarts_resume, ecarts_probas = [], [], [], []
    dossier_resultats.mkdir(parents=True, exist_ok=True)
    mention = MENTION_DEMO if est_demo else None
    trajectoires = {}
    for iso3, post in modele.pays.items():
        resume, proba, trajectoires[iso3] = projeter(
            modele, contexte, iso3, horizon, nb_trajectoires, None, facteurs, avec_trajectoires=True
        )
        resumes.append(resume)
        probas.append(proba)
        nom = config.nom_pays(iso3)
        periode = f"{post.derniere_annee + 1}-{post.derniere_annee + horizon}"
        fmi_pays = fmi[fmi["iso3"] == iso3] if not fmi.empty else None
        historique = panel.loc[iso3]
        if contexte is not None and contexte.finances is not None and iso3 in contexte.finances.index.get_level_values("iso3"):
            historique = historique.join(contexte.finances.loc[iso3], how="outer")
        graphiques.eventail(
            historique, resume, f"{nom} – prévisions probabilistes {periode}",
            dossier_resultats / "graphiques" / f"{iso3}.png", fmi_pays, mention,
        )
        if scenario is not None and not scenario.est_reference:
            resume_s, proba_s = projeter(modele, contexte, iso3, horizon, nb_trajectoires, scenario, facteurs)
            graphiques.eventail(
                historique, resume_s, f"{nom} – scénario « {scenario.nom} » {periode}",
                dossier_resultats / "graphiques" / f"{iso3}_{scenario.nom}.png", fmi_pays, mention,
            )
            cles = ["iso3", "annee", "variable"]
            ecart = resume_s.merge(resume, on=cles, suffixes=("_scenario", "_reference"))
            ecart["ecart_mediane"] = ecart["q50_scenario"] - ecart["q50_reference"]
            ecarts_resume.append(ecart[cles + ["q50_reference", "q50_scenario", "ecart_mediane"]])
            ep = proba_s.merge(proba, on=["iso3", "annee", "evenement"], suffixes=("_scenario", "_reference"))
            ep["ecart"] = ep["probabilite_scenario"] - ep["probabilite_reference"]
            ecarts_probas.append(ep)
        print(f"  {iso3} : {post.nb_obs} années d'estimation, départ {post.derniere_annee}")

    sorties = {
        "previsions": pd.concat(resumes, ignore_index=True).round(2),
        "probabilites": pd.concat(probas, ignore_index=True).round(3),
    }
    if ecarts_resume:
        sorties[f"scenario_{scenario.nom}_previsions"] = pd.concat(ecarts_resume, ignore_index=True).round(2)
        sorties[f"scenario_{scenario.nom}_probabilites"] = pd.concat(ecarts_probas, ignore_index=True).round(3)
    if contexte is not None:
        r = contexte.risque
        sorties["modele_risque_politique"] = pd.DataFrame(
            {
                "parametre": ["constante", "stabilite_wgi", "crise_recente", "part_coups_reussis", "nb_obs", "nb_crises"],
                "valeur": [*np.round(r.beta, 3), round(r.part_reussis, 3), r.nb_obs, r.nb_crises],
            }
        )
        noms_exo = ["termes_echange", "crise_politique"]
        if modele.facteur_commun is not None:
            noms_exo += chocs_communs.NOMS_FACTEURS
            f = modele.facteur_commun
            sorties["facteur_commun"] = f.resume()
            sorties["continent"] = agreger_continent(modele, trajectoires).round(3)
            print(f"Chocs communs : crises continentales repérées {f.annees_crise or 'aucune'} ; "
                  f"probabilité annuelle d'une crise continentale {f.p_crise:.1%}")
        g = pd.DataFrame(modele.B_commun[1 + len(donnees.NOMS) :], index=noms_exo, columns=donnees.NOMS)
        sorties["effets_exogenes"] = g.round(3).rename_axis("exogene").reset_index()
        if modele.dette is not None:
            sorties["modele_dette"] = modele.dette.resume()

    if backtest_depuis is not None:
        print(f"Backtesting depuis {backtest_depuis} (ré-estimation chaque année)…")
        detail = validation.backtester(panel, backtest_depuis, horizon=min(horizon, 3), contexte=contexte)
        sorties["backtest_detail"] = detail
        sorties["backtest"] = validation.synthese(detail)

    for nom, table in sorties.items():
        table.to_csv(dossier_resultats / f"{nom}.csv", index=False)
    return sorties


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prévisions probabilistes (phases 2 et 3).")
    parser.add_argument("--demo", action="store_true", help="Utiliser des données FICTIVES générées localement")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--trajectoires", type=int, default=10_000)
    parser.add_argument("--pays", nargs="+", help="Codes ISO3 (par défaut : tous les pays disponibles)")
    parser.add_argument("--backtest-depuis", type=int, default=2010)
    parser.add_argument("--sans-backtest", action="store_true")
    parser.add_argument(
        "--recalibrer", action="store_true",
        help="Élargir les intervalles selon les facteurs de la phase 4 (python -m simulateur.valider)",
    )
    parser.add_argument("--sans-contexte", action="store_true", help="Ignorer matières premières et géopolitique")
    parser.add_argument(
        "--scenario", nargs="+", default=[], metavar="HYPOTHESE",
        help="Ex. : cobalt=-30 petrole=+20 crise:COD=2027",
    )
    args = parser.parse_args(argv)

    try:
        scenario = Scenario.depuis_texte(args.scenario) if args.scenario else None
    except ValueError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2

    if args.demo:
        dossier_propre = config.DOSSIER_DONNEES / "demo"
        dossier_resultats = config.DOSSIER_DONNEES / "resultats_demo"
        demo.ecrire(dossier_propre)
        print(f"ATTENTION : {MENTION_DEMO}. Les résultats ne décrivent aucun pays réel.")
    else:
        dossier_propre = config.DOSSIER_PROPRE
        dossier_resultats = config.DOSSIER_DONNEES / "resultats"

    facteurs = None
    if args.recalibrer:
        fichier = config.DOSSIER_DONNEES / ("validation_demo" if args.demo else "validation") / "facteurs_recalibration.csv"
        if not fichier.exists():
            print(f"Erreur : {fichier} introuvable. Lancez d'abord « python -m simulateur.valider »"
                  + (" --demo" if args.demo else "") + ".", file=sys.stderr)
            return 1
        facteurs = pd.read_csv(fichier)
        print(f"Recalibration : facteurs de {fichier}")

    try:
        sorties = executer(
            dossier_propre,
            dossier_resultats,
            args.horizon,
            args.trajectoires,
            [p.upper() for p in args.pays] if args.pays else None,
            None if args.sans_backtest else args.backtest_depuis,
            args.demo,
            not args.sans_contexte,
            scenario,
            facteurs,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    if "effets_exogenes" in sorties:
        print("\nEffets estimés (moyenne des pays) des matières premières et des crises politiques :")
        print(sorties["effets_exogenes"].to_string(index=False))
    if scenario is not None:
        cle = f"scenario_{scenario.nom}_previsions"
        if cle in sorties:
            premiere = sorties[cle].groupby(["iso3", "variable"]).first().reset_index()
            print(f"\nScénario « {scenario.nom} », écart de la médiane la première année :")
            print(premiere.pivot(index="iso3", columns="variable", values="ecart_mediane").to_string())
    if "backtest" in sorties and not sorties["backtest"].empty:
        print("\nCalibration hors échantillon (cible : couverture_90 ≈ 0,90) :")
        print(sorties["backtest"].to_string(index=False))
    print(f"\nRésultats écrits dans {dossier_resultats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
