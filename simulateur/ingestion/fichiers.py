"""Import de fichiers téléchargés à la main (quand les API refusent la collecte automatique).

Formats reconnus automatiquement, tels que les sites officiels les fournissent :
- Banque mondiale : CSV « API_… » de data.worldbank.org (seul ou dans le ZIP téléchargé), et
  exports DataBank (WDI, indicateurs de gouvernance WGI) en CSV ou Excel ;
- FMI : base World Economic Outlook (WEO), en Excel ou en texte tabulé (les anciens « .xls » du
  FMI sont en réalité du texte) ;
- Prix des matières premières : « Pink Sheet » de la Banque mondiale (feuille annuelle ou
  mensuelle), ou un CSV simple annee, matiere, prix ;
- Coups d'État : fichier de Powell et Thyne ;
- Format générique (pour la BAD, la BCEAO, la BEAC…) : CSV avec les colonnes
  iso3, indicateur, annee, valeur, où `indicateur` est un code de la Banque mondiale ou du FMI
  utilisé par l'outil (voir data/propre/catalogue_indicateurs.csv).
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from simulateur import config
from simulateur.ingestion import coups

RE_ANNEE = re.compile(r"^\s*(\d{4})(?:\.0)?(?:\s*\[YR\d{4}\])?\s*$")
RE_MOIS = re.compile(r"^\s*(\d{4})M(\d{2})\s*$")
VALEURS_MANQUANTES = {"", "..", "n/a", "na", "--", "-", "…", "nan", "none"}
MOIS_WEO = {"jan": 1, "apr": 4, "jul": 7, "oct": 10}

# Colonnes de la Pink Sheet (noms en minuscules) → matières de l'outil. Le cobalt, le lithium,
# le manganèse, l'uranium et les diamants n'y figurent pas : ils gardent leurs volatilités par défaut.
PINK_SHEET = {
    "crude oil, average": "petrole",
    "natural gas, europe": "gaz",
    "coal, australian": "charbon",
    "gold": "or",
    "platinum": "platine",
    "copper": "cuivre",
    "aluminum": "bauxite",  # l'aluminium sert d'indicateur pour la bauxite
    "iron ore, cfr spot": "minerai_fer",
    "phosphate rock": "phosphate",
    "cocoa": "cacao",
    "coffee, robusta": "cafe",  # l'Afrique exporte surtout du robusta
    "cotton, a index": "coton",
}


# Prix mondiaux du FMI (portail data.imf.org, ligne « World ») → matières de l'outil.
PRIX_FMI = {
    "POILAPSP": "petrole", "PNGASEU": "gaz", "PCOALAU": "charbon", "PURAN": "uranium",
    "PCOPP": "cuivre", "PALUM": "bauxite", "PIORECR": "minerai_fer",
    "PCOCO": "cacao", "PCOFFROB": "cafe", "PCOTTIND": "coton",
}


class FormatInconnu(ValueError):
    pass


@dataclass
class Import:
    type: str  # banque_mondiale, fmi_weo, prix, coups
    table: pd.DataFrame
    ignores: list[str]
    millesime: date | None = None
    source_millesime: str | None = None  # « contenu » si la date vient du fichier lui-même


# --- Lecture brute ----------------------------------------------------------------------------


def _texte(octets: bytes) -> str:
    if octets[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return octets.decode("utf-16")
    for encodage in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return octets.decode(encodage)
        except UnicodeDecodeError:
            continue
    return octets.decode("latin-1", errors="replace")


def _lignes_texte(texte: str) -> list[list[str]]:
    echantillon = "\n".join(texte.splitlines()[:50])
    try:
        separateur = csv.Sniffer().sniff(echantillon, delimiters=",;\t").delimiter
    except csv.Error:
        separateur = "\t" if echantillon.count("\t") > echantillon.count(",") else ","
    return [ligne for ligne in csv.reader(io.StringIO(texte), delimiter=separateur)]


def _feuilles(chemin: Path, octets: bytes) -> list[tuple[str, list[list]]]:
    """Toutes les feuilles (ou le texte) du fichier, en listes de lignes."""
    suffixe = chemin.suffix.lower()
    if suffixe == ".zip":
        with zipfile.ZipFile(io.BytesIO(octets)) as z:
            noms = [n for n in z.namelist() if n.lower().endswith((".csv", ".xlsx", ".xls", ".txt"))]
            # ZIP de la Banque mondiale : les fichiers « Metadata_… » ne contiennent pas de données.
            noms = [n for n in noms if not Path(n).name.lower().startswith("metadata")] or noms
            return [f for n in noms for f in _feuilles(Path(n), z.read(n))]
    if suffixe in (".xlsx", ".xlsm", ".xls"):
        try:
            classeur = pd.read_excel(io.BytesIO(octets), sheet_name=None, header=None, dtype=object)
            return [(nom, t.where(t.notna(), "").values.tolist()) for nom, t in classeur.items()]
        except Exception:  # noqa: BLE001 - les « .xls » du FMI sont souvent du texte tabulé
            pass
    return [(chemin.name, _lignes_texte(_texte(octets)))]


def _cellule(v) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def _nombre(v) -> float:
    if isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
        return float(v)
    t = _cellule(v).replace("\u00a0", "").replace(" ", "")
    if t.lower() in VALEURS_MANQUANTES:
        return np.nan
    # « 1,105.3 » (séparateur de milliers du FMI) ou « 5,9 » (virgule décimale française).
    t = t.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", t) else t.replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return np.nan


def _entete(lignes: list[list], requis: list[str], max_lignes: int = 40) -> int | None:
    """Indice de la première ligne qui contient toutes les colonnes `requis` (casse ignorée)."""
    for i, ligne in enumerate(lignes[:max_lignes]):
        cellules = {_cellule(c).lower() for c in ligne}
        if all(r.lower() in cellules for r in requis):
            return i
    return None


def _tableau(lignes: list[list], i_entete: int) -> pd.DataFrame:
    entete = [_cellule(c) for c in lignes[i_entete]]
    corps = [list(l) + [""] * (len(entete) - len(l)) for l in lignes[i_entete + 1 :] if any(_cellule(c) for c in l)]
    return pd.DataFrame([l[: len(entete)] for l in corps], columns=entete)


def _colonnes_annees(t: pd.DataFrame) -> dict[str, int]:
    return {c: int(m[1]) for c in t.columns if (m := RE_ANNEE.match(str(c)))}


def _en_long(t: pd.DataFrame, col_pays: str, col_indicateur: str, garde: list[str] = ()) -> pd.DataFrame:
    annees = _colonnes_annees(t)
    long = t.melt(id_vars=[col_pays, col_indicateur, *garde], value_vars=list(annees), var_name="col", value_name="v")
    long["annee"] = long["col"].map(annees)
    long["valeur"] = long["v"].map(_nombre)
    long = long.rename(columns={col_pays: "iso3", col_indicateur: "indicateur"})
    long["iso3"] = long["iso3"].map(_cellule).str.upper()
    long["indicateur"] = long["indicateur"].map(_cellule)
    return long.dropna(subset=["valeur"])


# --- Formats ----------------------------------------------------------------------------------

CODES_BM = {i.code for i in config.INDICATEURS_BANQUE_MONDIALE}
CODES_FMI = {i.code for i in config.INDICATEURS_FMI}


def _filtrer(long: pd.DataFrame, codes: set[str]) -> tuple[pd.DataFrame, list[str]]:
    ignores = sorted(set(long["indicateur"]) - codes)
    long = long[long["indicateur"].isin(codes) & long["iso3"].isin(config.PAYS_AFRIQUE)]
    return long, ignores


def _banque_mondiale(t: pd.DataFrame, col_indicateur: str) -> Import:
    long, ignores = _filtrer(_en_long(t, "Country Code", col_indicateur), CODES_BM)
    table = long.assign(source="banque_mondiale_import")[["iso3", "indicateur", "annee", "valeur", "source"]]
    return Import("banque_mondiale", table.astype({"annee": "int64"}).reset_index(drop=True), ignores)


def millesime_depuis_nom(nom: str) -> date | None:
    """« WEOApr2025all.xlsx » → 1er avril 2025."""
    m = re.search(r"WEO\s*_?(Jan|Apr|Jul|Oct)[a-z]*\s*_?(\d{4})", nom, re.IGNORECASE)
    return date(int(m[2]), MOIS_WEO[m[1].lower()[:3]], 1) if m else None


def _fmi_weo(t: pd.DataFrame, nom: str, millesime: date | None) -> Import:
    millesime = millesime or millesime_depuis_nom(nom) or date.today()
    col_fin = next((c for c in t.columns if c.lower().startswith("estimates start after")), None)
    garde = [col_fin] if col_fin else []
    long, ignores = _filtrer(_en_long(t, "ISO", "WEO Subject Code", garde), CODES_FMI)
    if col_fin:
        fin = long[col_fin].map(_nombre)
        valide = fin > 1900
        long["est_prevision"] = np.where(valide, long["annee"] > fin, long["annee"] >= millesime.year)
    else:
        long["est_prevision"] = long["annee"] >= millesime.year
    table = long.assign(source="fmi_weo_import", millesime=millesime.isoformat())
    table = table[["iso3", "indicateur", "annee", "valeur", "source", "est_prevision", "millesime"]]
    table = table.astype({"annee": "int64", "valeur": "float64", "est_prevision": "bool"})
    return Import("fmi_weo", table.reset_index(drop=True), ignores, millesime)


def _premiere_annee(v) -> float:
    """« 2024 » → 2024 ; « FY2024/25 » → 2024 (choix prudent : l'année suivante reste une prévision)."""
    m = re.search(r"(\d{4})", _cellule(v))
    return float(m[1]) if m else np.nan


def _fmi_portail(t: pd.DataFrame, millesime: date | None) -> list[Import]:
    """Export CSV du nouveau portail de données du FMI (data.imf.org, jeu « WEO ») : une ligne par
    série « PAYS.INDICATEUR.A ». Donne les 5 indicateurs de l'outil et les prix mondiaux."""
    if millesime is None and "PUBLICATION_DATE" in t.columns:
        dates = t["PUBLICATION_DATE"].map(_cellule).str[:10]
        dates = dates[dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}")]
        millesime = date.fromisoformat(dates.iloc[0]) if len(dates) else None
    imp_source = "contenu" if millesime else None
    millesime = millesime or date.today()
    parties = t["SERIES_CODE"].map(_cellule).str.split(".", expand=True)
    t = t.assign(iso=parties[0].str.upper(), code=parties[1], fin=t["LATEST_ACTUAL_ANNUAL_DATA"].map(_premiere_annee))
    if parties.shape[1] > 2:
        t = t[parties[2].isin(["A", None])]
    sortie = []

    long, ignores = _filtrer(_en_long(t, "iso", "code", ["fin"]), CODES_FMI)
    valide = long["fin"] > 1900
    long["est_prevision"] = np.where(valide, long["annee"] > long["fin"], long["annee"] >= millesime.year)
    table = long.assign(source="fmi_portail_import", millesime=millesime.isoformat())
    table = table[["iso3", "indicateur", "annee", "valeur", "source", "est_prevision", "millesime"]]
    table = table.astype({"annee": "int64", "valeur": "float64", "est_prevision": "bool"})
    imp = Import("fmi_weo", table.reset_index(drop=True), [f"{len(ignores)} autres indicateurs du FMI"] if ignores else [], millesime)
    imp.source_millesime = imp_source
    sortie.append(imp)

    prix = _en_long(t[t["code"].isin(PRIX_FMI) & (t["iso"] == "G001")], "iso", "code")
    if len(prix):
        # Les prix publiés au-delà de l'année écoulée sont des projections : on ne les garde pas.
        prix = prix[prix["annee"] < millesime.year]
        prix = pd.DataFrame({"annee": prix["annee"], "matiere": prix["indicateur"].map(PRIX_FMI), "prix": prix["valeur"]})
        prix = prix[prix["prix"] > 0].astype({"annee": "int64"}).reset_index(drop=True)
        absentes = sorted((set(PINK_SHEET.values()) | set(PRIX_FMI.values())) - set(prix["matiere"]))
        sortie.append(Import("prix", prix, [f"pas de prix FMI pour : {', '.join(absentes)}"] if absentes else []))
    return sortie


def _pink_sheet(lignes: list[list]) -> Import | None:
    for i, ligne in enumerate(lignes[:40]):
        noms = [_cellule(c).lower() for c in ligne]
        if not any(n.startswith("crude oil") for n in noms):
            continue
        colonnes = {j: PINK_SHEET[n] for j, n in enumerate(noms) if n in PINK_SHEET}
        lignes_prix = []
        for l in lignes[i + 1 :]:
            premiere = _cellule(l[0]) if l else ""
            if m := RE_MOIS.match(premiere):
                annee = int(m[1])
            elif m := RE_ANNEE.match(premiere):
                annee = int(m[1])
            else:
                continue
            for j, matiere in colonnes.items():
                if j < len(l) and (v := _nombre(l[j])) == v and v > 0:
                    lignes_prix.append({"annee": annee, "matiere": matiere, "prix": v})
        if not lignes_prix:
            continue
        # Feuille mensuelle : moyenne annuelle ; feuille annuelle : inchangée.
        table = pd.DataFrame(lignes_prix).groupby(["annee", "matiere"], as_index=False)["prix"].mean()
        absentes = sorted(set(PINK_SHEET.values()) - set(table["matiere"]))
        return Import("prix", table, [f"colonne absente : {a}" for a in absentes])
    return None


COLONNES_DATA360 = ["REF_AREA", "INDICATOR", "TIME_PERIOD", "OBS_VALUE"]


def _est_data360(chemin: Path) -> bool:
    if chemin.suffix.lower() not in (".csv", ".txt"):
        return False
    with open(chemin, encoding="utf-8-sig", errors="replace") as f:
        entete = f.readline()
    return all(f'"{c}"' in entete or f"{c}," in entete or f",{c}" in entete for c in COLONNES_DATA360)


# Codes Data360 → codes de l'outil. WGI : « GOV_WGI_PV » + mesure « WGI_EST » → « PV.EST ».
# WDI : « WB_WDI_NY_GDP_MKTP_KD_ZG » → « NY.GDP.MKTP.KD.ZG » (les points deviennent des « _ »).
CODES_BM_DATA360 = {"WB_WDI_" + c.replace(".", "_"): c for c in CODES_BM}


def _data360(chemin: Path) -> Import:
    """Export CSV de la plateforme Data360 de la Banque mondiale (format SDMX, une observation par
    ligne). Ces fichiers sont lourds (100 Mo pour les WGI du monde entier) : lecture par colonnes."""
    entete = pd.read_csv(chemin, nrows=0, encoding="utf-8-sig").columns
    colonnes = [*COLONNES_DATA360, *(["COMP_BREAKDOWN_1"] if "COMP_BREAKDOWN_1" in entete else [])]
    t = pd.read_csv(chemin, usecols=colonnes, dtype=str, encoding="utf-8-sig")
    t = t[t["REF_AREA"].str.upper().isin(config.PAYS_AFRIQUE)]
    mesure = t["COMP_BREAKDOWN_1"] if "COMP_BREAKDOWN_1" in t else pd.Series("", index=t.index)
    wgi = t["INDICATOR"].str.fullmatch(r"GOV_WGI_[A-Z]{2}")
    code = pd.Series(np.nan, index=t.index, dtype=object)
    # Seule l'estimation (−2,5 à +2,5) est gardée : pas le rang 0-100, l'erreur type ni les bornes.
    code[wgi & (mesure == "WGI_EST")] = t["INDICATOR"].str[-2:] + ".EST"
    code[~wgi] = t["INDICATOR"].map(CODES_BM_DATA360)
    ignores = sorted(set(t.loc[code.isna() & ~wgi, "INDICATOR"]) | set(code.dropna()) - CODES_BM)
    t = t.assign(indicateur=code, iso3=t["REF_AREA"].str.upper(),
                 annee=pd.to_numeric(t["TIME_PERIOD"].str[:4], errors="coerce"),
                 valeur=t["OBS_VALUE"].map(_nombre))
    t = t[t["indicateur"].isin(CODES_BM)].dropna(subset=["annee", "valeur"])
    table = t.assign(source="banque_mondiale_import")[["iso3", "indicateur", "annee", "valeur", "source"]]
    table = table.drop_duplicates(["iso3", "indicateur", "annee"], keep="last")
    return Import("banque_mondiale", table.astype({"annee": "int64"}).reset_index(drop=True), ignores)


def lire_fichier(chemin: Path, millesime: date | None = None) -> list[Import]:
    """Reconnaît le format et renvoie les tables normalisées (une par feuille utile)."""
    if _est_data360(chemin):
        return [_data360(chemin)]
    octets = chemin.read_bytes()
    resultats: list[Import] = []
    for nom_feuille, lignes in _feuilles(chemin, octets):
        lignes = [list(l) for l in lignes]
        if (i := _entete(lignes, ["Country Code", "Indicator Code"])) is not None:
            resultats.append(_banque_mondiale(_tableau(lignes, i), "Indicator Code"))
        elif (i := _entete(lignes, ["Country Code", "Series Code"])) is not None:
            resultats.append(_banque_mondiale(_tableau(lignes, i), "Series Code"))
        elif (i := _entete(lignes, ["ISO", "WEO Subject Code"])) is not None:
            resultats.append(_fmi_weo(_tableau(lignes, i), chemin.name, millesime))
        elif (i := _entete(lignes, ["SERIES_CODE", "LATEST_ACTUAL_ANNUAL_DATA"])) is not None:
            resultats += _fmi_portail(_tableau(lignes, i), millesime)
        elif (i := _entete(lignes, ["iso3", "indicateur", "annee", "valeur"])) is not None:
            resultats += _generique(_tableau(lignes, i), millesime)
        elif (i := _entete(lignes, ["annee", "matiere", "prix"])) is not None:
            t = _tableau(lignes, i)
            t = pd.DataFrame({"annee": t["annee"].map(_nombre), "matiere": t["matiere"].map(_cellule),
                              "prix": t["prix"].map(_nombre)}).dropna()
            ignores = sorted(set(t["matiere"]) - set(PINK_SHEET.values()) - _matieres_connues())
            resultats.append(Import("prix", t.astype({"annee": "int64"}), ignores))
        elif (pink := _pink_sheet(lignes)) is not None:
            resultats.append(pink)
        elif (i := _entete(lignes, ["ccode", "year", "coup"])) is not None:
            resultats.append(Import("coups", coups.lire(_tableau(lignes, i).to_csv(index=False)), []))
    if not resultats:
        raise FormatInconnu(
            f"{chemin.name} : format non reconnu. Formats acceptés : CSV/ZIP/Excel de la Banque mondiale "
            "(WDI, WGI, Data360), base WEO du FMI, Pink Sheet, fichier de Powell et Thyne, ou CSV générique "
            "iso3, indicateur, annee, valeur."
        )
    return resultats


def _matieres_connues() -> set[str]:
    from simulateur.modele.ressources import MATIERES

    return set(MATIERES)


def _generique(t: pd.DataFrame, millesime: date | None) -> list[Import]:
    t = t.rename(columns=str.lower)
    long = pd.DataFrame({
        "iso3": t["iso3"].map(_cellule).str.upper(), "indicateur": t["indicateur"].map(_cellule),
        "annee": t["annee"].map(_nombre), "valeur": t["valeur"].map(_nombre),
    }).dropna(subset=["annee", "valeur"]).astype({"annee": "int64"})
    ignores = sorted(set(long["indicateur"]) - CODES_BM - CODES_FMI)
    long = long[long["iso3"].isin(config.PAYS_AFRIQUE)]
    sortie = []
    bm = long[long["indicateur"].isin(CODES_BM)]
    if len(bm):
        sortie.append(Import("banque_mondiale", bm.assign(source="import_generique").reset_index(drop=True), ignores))
    fmi = long[long["indicateur"].isin(CODES_FMI)]
    if len(fmi):
        m = millesime or date.today()
        fmi = fmi.assign(source="import_generique", est_prevision=fmi["annee"] >= m.year, millesime=m.isoformat())
        sortie.append(Import("fmi_weo", fmi.reset_index(drop=True), ignores, m))
    if not sortie:
        raise FormatInconnu(f"Aucun code d'indicateur reconnu. Codes ignorés : {', '.join(ignores) or 'aucun'}")
    return sortie


# --- Écriture dans data/propre ----------------------------------------------------------------


def _fusionner(ancien: Path, nouveau: pd.DataFrame, cles: list[str], lire, ecrire) -> pd.DataFrame:
    if ancien.exists():
        nouveau = pd.concat([lire(ancien), nouveau], ignore_index=True).drop_duplicates(cles, keep="last")
    ecrire(nouveau, ancien)
    return nouveau


def enregistrer(imp: Import, dossier_propre: Path) -> Path:
    """Fusionne avec les données déjà présentes : une valeur importée remplace l'ancienne."""
    dossier_propre.mkdir(parents=True, exist_ok=True)
    parquet = (pd.read_parquet, lambda t, p: t.to_parquet(p, index=False))
    if imp.type == "banque_mondiale":
        chemin = dossier_propre / "banque_mondiale.parquet"
        _fusionner(chemin, imp.table, ["iso3", "indicateur", "annee"], *parquet)
    elif imp.type == "fmi_weo":
        chemin = dossier_propre / f"fmi_weo_{imp.millesime.isoformat()}.parquet"
        _fusionner(chemin, imp.table, ["iso3", "indicateur", "annee"], *parquet)
    elif imp.type == "prix":
        chemin = dossier_propre / "prix_matieres.csv"
        # Une matière importée remplace toute la série existante (et non année par année) : deux
        # sources peuvent exprimer un prix dans des unités différentes (cacao en $/kg ou en $/t),
        # et les mélanger créerait de faux krachs.
        table = imp.table
        if chemin.exists():
            ancien = pd.read_csv(chemin)
            table = pd.concat([ancien[~ancien["matiere"].isin(table["matiere"])], table], ignore_index=True)
        table.sort_values(["matiere", "annee"]).to_csv(chemin, index=False)
    elif imp.type == "coups":
        chemin = dossier_propre / "coups.parquet"
        imp.table.to_parquet(chemin, index=False)
    else:  # pragma: no cover
        raise ValueError(imp.type)
    return chemin


def resumer(imp: Import) -> str:
    t = imp.table
    if t.empty:
        return f"{imp.type} : aucune ligne utile (pays africains et codes de l'outil)."
    annees = f"{int(t['annee'].min())}–{int(t['annee'].max())}"
    if imp.type == "prix":
        return f"prix : {t['matiere'].nunique()} matières ({', '.join(sorted(t['matiere'].unique()))}), {annees}"
    if imp.type == "coups":
        return f"coups d'État : {len(t)} années de crise, {t['iso3'].nunique()} pays, {annees}"
    texte = f"{imp.type} : {len(t)} valeurs, {t['iso3'].nunique()} pays, {t['indicateur'].nunique()} indicateurs, {annees}"
    if imp.type == "fmi_weo":
        texte += f", millésime {imp.millesime.isoformat()} ({int(t['est_prevision'].sum())} valeurs de prévision)"
    return texte
