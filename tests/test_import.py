"""Import de fichiers téléchargés à la main : un test par format officiel reproduit."""

import io
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

from simulateur import importer
from simulateur.ingestion import fichiers
from simulateur.modele import donnees, dette

ANNEES = list(range(2018, 2024))


def _csv_api_banque_mondiale(code="NY.GDP.MKTP.KD.ZG"):
    """CSV « API_… » de data.worldbank.org : 4 lignes de métadonnées, virgule finale."""
    lignes = ['"Data Source","World Development Indicators",', "",
              '"Last Updated Date","2025-01-28",', "",
              ",".join(f'"{c}"' for c in ["Country Name", "Country Code", "Indicator Name", "Indicator Code", *map(str, ANNEES)]) + ","]
    for nom, iso, base in [("Cote d'Ivoire", "CIV", 6.0), ("Nigeria", "NGA", 2.5), ("France", "FRA", 1.0)]:
        valeurs = [f'"{base + i / 10}"' if i != 2 else '""' for i in range(len(ANNEES))]
        lignes.append(",".join([f'"{nom}"', f'"{iso}"', '"GDP growth (annual %)"', f'"{code}"', *valeurs]) + ",")
    return "\n".join(lignes) + "\n"


def test_banque_mondiale_csv_et_zip(tmp_path):
    csv_ = tmp_path / "API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2_1.csv"
    csv_.write_text(_csv_api_banque_mondiale(), encoding="utf-8-sig")
    (imp,) = fichiers.lire_fichier(csv_)
    assert imp.type == "banque_mondiale"
    assert set(imp.table["iso3"]) == {"CIV", "NGA"}  # la France est écartée
    assert len(imp.table) == 2 * (len(ANNEES) - 1)  # valeur vide ignorée
    assert imp.table.set_index(["iso3", "annee"]).loc[("CIV", 2018), "valeur"] == 6.0

    zip_ = tmp_path / "API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2.zip"
    with zipfile.ZipFile(zip_, "w") as z:
        z.writestr("Metadata_Country_API_NY.csv", '"Country Code","Region"\n"CIV","Sub-Saharan Africa"\n')
        z.writestr("API_NY.GDP.MKTP.KD.ZG_DS2_en_csv_v2.csv", _csv_api_banque_mondiale())
    (imp_zip,) = fichiers.lire_fichier(zip_)
    pd.testing.assert_frame_equal(imp_zip.table, imp.table)


def test_databank_wgi_avec_points_et_pied_de_page(tmp_path):
    f = tmp_path / "Data_Extract_From_Worldwide_Governance_Indicators.csv"
    f.write_text(
        "Country Name,Country Code,Series Name,Series Code,1996 [YR1996],2022 [YR2022]\n"
        "Burkina Faso,BFA,Political Stability and Absence of Violence,PV.EST,-0.31,-2.08\n"
        "Burkina Faso,BFA,Some other series,XX.ABC,1,2\n"
        "Mali,MLI,Political Stability and Absence of Violence,PV.EST,..,-2.3\n"
        "\n\nData from database: Worldwide Governance Indicators\nLast Updated: 09/27/2024\n"
    )
    (imp,) = fichiers.lire_fichier(f)
    t = imp.table.set_index(["iso3", "annee"])["valeur"]
    assert t[("BFA", 2022)] == -2.08 and ("MLI", 1996) not in t.index
    assert imp.ignores == ["XX.ABC"]


def _weo_lignes():
    entete = ["WEO Country Code", "ISO", "WEO Subject Code", "Country", "Subject Descriptor", "Units", "Scale",
              *map(str, range(2020, 2027)), "Estimates Start After"]
    lignes = [entete]
    for iso, code, valeurs, fin in [
        ("CIV", "NGDP_RPCH", ["0.7", "7.1", "6.2", "6.5", "6.0", "6.3", "6.4"], "2023"),
        ("ZMB", "GGXWDG_NGDP", ["140.2", "1,105.3", "n/a", "--", "110.0", "100.0", "95.0"], "2022"),
        ("FRA", "NGDP_RPCH", ["-7.5"] * 7, "2023"),
        ("CIV", "LP", ["27"] * 7, "2023"),
    ]:
        lignes.append(["662", iso, code, "x", "y", "Percent", "", *valeurs, fin])
    lignes.append(["International Monetary Fund, World Economic Outlook Database, April 2025"])
    return lignes


def test_weo_texte_tabule_utf16(tmp_path):
    f = tmp_path / "WEOApr2025all.xls"  # les « .xls » du FMI sont du texte tabulé
    f.write_bytes("\n".join("\t".join(l) for l in _weo_lignes()).encode("utf-16"))
    (imp,) = fichiers.lire_fichier(f)
    assert imp.type == "fmi_weo" and imp.millesime == date(2025, 4, 1)
    t = imp.table.set_index(["iso3", "indicateur", "annee"])
    assert t.loc[("ZMB", "GGXWDG_NGDP", 2021), "valeur"] == 1105.3  # séparateur de milliers
    assert ("ZMB", "GGXWDG_NGDP", 2022) not in t.index  # n/a
    assert not t.loc[("CIV", "NGDP_RPCH", 2023), "est_prevision"]
    assert t.loc[("CIV", "NGDP_RPCH", 2024), "est_prevision"]  # après « Estimates Start After »
    assert t.loc[("ZMB", "GGXWDG_NGDP", 2024), "est_prevision"]
    assert "FRA" not in t.index.get_level_values("iso3") and imp.ignores == ["LP"]


def test_weo_excel_et_chaine_complete(tmp_path):
    f = tmp_path / "WEOOct2024all.xlsx"
    lignes = _weo_lignes()
    pd.DataFrame(lignes[1:-1], columns=lignes[0]).to_excel(f, index=False)
    dossier = tmp_path / "propre"
    assert importer.main([str(f), "--dossier", str(dossier)]) == 0
    fichier = dossier / "fmi_weo_2024-10-01.parquet"
    assert fichier.exists()
    # Les modules de l'outil lisent directement ce millésime.
    previsions = donnees.previsions_fmi(dossier)
    assert set(previsions["variable"]) == {"croissance", "dette"}
    assert dette.charger_finances(dossier).loc[("ZMB", 2020), "dette"] == 140.2


def _pink_sheet_lignes(mensuel=False):
    noms = ["", "Crude oil, average", "Natural gas, Europe", "Gold", "Cocoa", "Coffee, Robusta", "Copper", "Beef"]
    lignes = [["World Bank Commodity Price Data (The Pink Sheet)"], ["Annual prices, nominal US dollars"], [],
              noms, ["", "($/bbl)", "($/mmbtu)", "($/troy oz)", "($/kg)", "($/kg)", "($/mt)", "($/kg)"],
              ["", "CRUDE_PETRO", "NGAS_EUR", "GOLD", "COCOA", "COFFEE_ROBUS", "COPPER", "BEEF"]]
    periodes = [f"2020M{m:02d}" for m in (1, 2)] + ["2021M01"] if mensuel else [2020, 2021]
    for i, p in enumerate(periodes):
        lignes.append([p, 40 + i, "…", 1800 + i, 2.4, 1.5, 6000 + 100 * i, 4.5])
    return lignes


@pytest.mark.parametrize("mensuel", [False, True])
def test_pink_sheet(tmp_path, mensuel):
    f = tmp_path / "CMO-Historical-Data.xlsx"
    with pd.ExcelWriter(f) as w:
        pd.DataFrame([["Description"]]).to_excel(w, sheet_name="Description", header=False, index=False)
        pd.DataFrame(_pink_sheet_lignes(mensuel)).to_excel(w, sheet_name="Annual Prices (Nominal)", header=False, index=False)
    (imp,) = fichiers.lire_fichier(f)
    t = imp.table.set_index(["annee", "matiere"])["prix"]
    assert set(t.index.get_level_values("matiere")) == {"petrole", "or", "cacao", "cafe", "cuivre"}
    assert t[(2020, "petrole")] == (40.5 if mensuel else 40)  # moyenne des mois
    assert any("gaz" in x for x in imp.ignores)  # colonne vide (« … ») signalée


def test_coups_et_generique(tmp_path):
    f = tmp_path / "powell_thyne_coups_final.txt"
    f.write_text("country\tccode\tyear\tmonth\tday\tcoup\n"
                 "Burkina Faso\t439\t2022\t1\t24\t2\nBurkina Faso\t439\t2022\t9\t30\t2\n"
                 "Mali\t432\t2021\t5\t24\t1\nThailand\t800\t2014\t5\t22\t2\n")
    (imp,) = fichiers.lire_fichier(f)
    assert imp.type == "coups"
    assert set(map(tuple, imp.table[["iso3", "annee"]].to_numpy())) == {("BFA", 2022), ("MLI", 2021)}

    g = tmp_path / "bceao.csv"
    g.write_text("iso3;indicateur;annee;valeur\nsen;FP.CPI.TOTL.ZG;2023;5,9\nSEN;GGXWDG_NGDP;2023;75.1\nSEN;XYZ;2023;1\n")
    imports = {i.type: i for i in fichiers.lire_fichier(g, millesime=date(2025, 4, 1))}
    assert imports["banque_mondiale"].table["valeur"].item() == 5.9  # virgule décimale
    assert imports["fmi_weo"].table["iso3"].item() == "SEN"
    assert "XYZ" in imports["banque_mondiale"].ignores


def test_fusion_remplace_les_valeurs_existantes(tmp_path):
    dossier = tmp_path / "propre"
    existant = pd.DataFrame({"iso3": ["CIV", "CIV"], "indicateur": ["NY.GDP.MKTP.KD.ZG"] * 2, "annee": [2018, 2010],
                             "valeur": [99.0, 3.0], "source": "banque_mondiale"})
    dossier.mkdir()
    existant.to_parquet(dossier / "banque_mondiale.parquet", index=False)
    f = tmp_path / "API_x.csv"
    f.write_text(_csv_api_banque_mondiale())
    assert importer.main([str(f), "--dossier", str(dossier)]) == 0
    t = pd.read_parquet(dossier / "banque_mondiale.parquet").set_index(["iso3", "annee"])["valeur"]
    assert t[("CIV", 2018)] == 6.0 and t[("CIV", 2010)] == 3.0  # remplacée / conservée
    panel = donnees.charger_panel(dossier)
    assert np.isclose(panel.loc[("NGA", 2019), "croissance"], 2.6)


def test_format_inconnu(tmp_path, capsys):
    f = tmp_path / "autre.csv"
    f.write_text("a,b\n1,2\n")
    assert importer.main([str(f), "--dossier", str(tmp_path / "p")]) == 1
    assert "format non reconnu" in capsys.readouterr().err


def test_portail_fmi(tmp_path):
    """Export CSV du nouveau portail data.imf.org (jeu WEO) : séries « PAYS.CODE.A »."""
    entete = "DATASET,SERIES_CODE,COUNTRY,INDICATOR,PUBLICATION_DATE,LATEST_ACTUAL_ANNUAL_DATA,2023,2024,2025,2026"
    lignes = [
        entete,
        'IMF.RES:WEO(9.0.0),CIV.NGDP_RPCH.A,Côte d\'Ivoire,Growth,2026-10-13T02:00:00Z,2024,6.6,6.0,6.5,6.0',
        'IMF.RES:WEO(9.0.0),ETH.PCPIPCH.A,Ethiopia,Inflation,2026-10-13T02:00:00Z,FY2024/25,30.2,21.0,13.0,10.0',
        'IMF.RES:WEO(9.0.0),FRA.NGDP_RPCH.A,France,Growth,2026-10-13T02:00:00Z,2025,1.1,1.1,0.9,1.0',
        'IMF.RES:WEO(9.0.0),CIV.NGDP.A,Côte d\'Ivoire,Nominal GDP,2026-10-13T02:00:00Z,2024,1,2,3,4',
        'IMF.RES:WEO(9.0.0),G001.PCOCO.A,World,Cocoa,2026-10-13T02:00:00Z,,3300,7800,"8,100.5",6000',
    ]
    chemin = tmp_path / "dataset_IMF.RES_WEO_9.0.0.csv"
    chemin.write_text("\ufeff" + "\n".join(lignes), encoding="utf-8")
    imports = fichiers.lire_fichier(chemin)
    fmi = next(i for i in imports if i.type == "fmi_weo")
    assert fmi.millesime == date(2026, 10, 13) and fmi.source_millesime == "contenu"
    t = fmi.table.set_index(["iso3", "indicateur", "annee"])
    assert set(t.index.get_level_values("iso3")) == {"CIV", "ETH"}  # France et PIB nominal ignorés
    assert not t.loc[("CIV", "NGDP_RPCH", 2024), "est_prevision"] and t.loc[("CIV", "NGDP_RPCH", 2025), "est_prevision"]
    assert t.loc[("ETH", "PCPIPCH", 2025), "est_prevision"]  # exercice 2024/25 : 2025 reste une prévision
    prix = next(i for i in imports if i.type == "prix").table
    assert prix["annee"].max() == 2025  # 2026 est une projection
    assert prix.set_index("annee").loc[2025, "prix"] == pytest.approx(8100.5)

    # Une matière réimportée remplace toute sa série (pas de mélange d'unités entre sources).
    (tmp_path / "propre").mkdir()
    pd.DataFrame({"annee": [2020, 2021], "matiere": "cacao", "prix": [2.4, 2.5]}).to_csv(tmp_path / "propre" / "prix_matieres.csv", index=False)
    for imp in imports:
        fichiers.enregistrer(imp, tmp_path / "propre")
    cacao = pd.read_csv(tmp_path / "propre" / "prix_matieres.csv")
    assert cacao["prix"].min() > 1000 and len(cacao) == 3


def test_data360_banque_mondiale(tmp_path):
    """Export CSV de Data360 (WGI) : seule l'estimation −2,5 à +2,5 est gardée."""
    entete = '"STRUCTURE","REF_AREA","INDICATOR","COMP_BREAKDOWN_1","TIME_PERIOD","OBS_VALUE","REF_AREA_LABEL"'
    lignes = [
        entete,
        '"datastructure","MLI","GOV_WGI_PV","WGI_EST","2025","-2.5023","Mali"',
        '"datastructure","MLI","GOV_WGI_PV","WGI_SC","2025","3.3","Mali"',
        '"datastructure","MLI","GOV_WGI_VA","WGI_EST","2025","-1.4","Mali"',
        '"datastructure","FRA","GOV_WGI_PV","WGI_EST","2025","0.3","France"',
        '"datastructure","BWA","WB_WDI_NY_GDP_MKTP_KD_ZG","_Z","2024","1.0","Botswana"',
    ]
    chemin = tmp_path / "WB_WGI.csv"
    chemin.write_text("\n".join(lignes), encoding="utf-8")
    (imp,) = fichiers.lire_fichier(chemin)
    t = imp.table.set_index(["iso3", "indicateur", "annee"])["valeur"]
    assert t.to_dict() == {("MLI", "PV.EST", 2025): pytest.approx(-2.5023), ("BWA", "NY.GDP.MKTP.KD.ZG", 2024): 1.0}
    assert imp.ignores == ["VA.EST"]


def test_sans_base_des_coups_le_risque_garde_son_apriori(tmp_path):
    """Avec la stabilité WGI mais sans base des coups, le modèle ne doit pas conclure qu'il n'y a
    jamais de coup d'État : il garde l'a priori, différencié par la stabilité politique."""
    from simulateur.modele import geopolitique
    from simulateur.modele.exogenes import Contexte

    pays = ["MLI", "BWA"]
    pd.DataFrame({
        "iso3": np.repeat(pays, 20), "indicateur": "PV.EST", "annee": np.tile(range(2005, 2025), 2),
        "valeur": np.repeat([-2.5, 1.1], 20), "source": "test",
    }).to_parquet(tmp_path / "banque_mondiale.parquet", index=False)
    ctx = Contexte.construire(tmp_path)
    assert not ctx.crises_connues
    np.testing.assert_allclose(ctx.risque.beta, geopolitique.APRIORI_MOYENNE)
    assert ctx.risque.probabilite(-2.5, 0) > 5 * ctx.risque.probabilite(1.1, 0)
