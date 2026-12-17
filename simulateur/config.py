"""Configuration de la phase 1 : pays pilotes et catalogue des indicateurs."""

from dataclasses import dataclass
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_DONNEES = RACINE / "data"
DOSSIER_BRUT = DOSSIER_DONNEES / "brut"
DOSSIER_PROPRE = DOSSIER_DONNEES / "propre"

ANNEE_DEBUT = 1990

# Pays pilotes (code ISO 3166-1 alpha-3) et profil justifiant leur choix.
PAYS_PILOTES: dict[str, dict[str, str]] = {
    "CIV": {"nom": "Côte d'Ivoire", "profil": "Économie diversifiée, UEMOA (franc CFA)"},
    "BFA": {"nom": "Burkina Faso", "profil": "Or, instabilité sécuritaire, UEMOA/AES"},
    "NGA": {"nom": "Nigeria", "profil": "Pétrole, change flottant, grande économie"},
    "COD": {"nom": "RD Congo", "profil": "Cobalt, cuivre, coltan, conflits"},
    "ZAF": {"nom": "Afrique du Sud", "profil": "Platine, manganèse, économie avancée"},
    "ETH": {"nom": "Éthiopie", "profil": "Restructuration de dette, conflit"},
    "MAR": {"nom": "Maroc", "profil": "Phosphates, économie diversifiée"},
    "GIN": {"nom": "Guinée", "profil": "Bauxite, transition politique"},
}

# Les 54 pays africains, avec leur sous-région (classification M49 des Nations unies).
REGIONS = {
    "Afrique du Nord": ["DZA", "EGY", "LBY", "MAR", "SDN", "TUN"],
    "Afrique de l'Ouest": ["BEN", "BFA", "CPV", "CIV", "GMB", "GHA", "GIN", "GNB", "LBR", "MLI", "MRT", "NER",
                           "NGA", "SEN", "SLE", "TGO"],
    "Afrique centrale": ["AGO", "CMR", "CAF", "TCD", "COG", "COD", "GNQ", "GAB", "STP"],
    "Afrique de l'Est": ["BDI", "COM", "DJI", "ERI", "ETH", "KEN", "MDG", "MWI", "MUS", "MOZ", "RWA", "SYC",
                         "SOM", "SSD", "TZA", "UGA", "ZMB", "ZWE"],
    "Afrique australe": ["BWA", "SWZ", "LSO", "NAM", "ZAF"],
}
NOMS_PAYS = {
    "DZA": "Algérie", "AGO": "Angola", "BEN": "Bénin", "BWA": "Botswana", "BFA": "Burkina Faso",
    "BDI": "Burundi", "CPV": "Cap-Vert", "CMR": "Cameroun", "CAF": "Centrafrique", "TCD": "Tchad",
    "COM": "Comores", "COG": "Congo", "COD": "RD Congo", "CIV": "Côte d'Ivoire", "DJI": "Djibouti",
    "EGY": "Égypte", "GNQ": "Guinée équatoriale", "ERI": "Érythrée", "SWZ": "Eswatini", "ETH": "Éthiopie",
    "GAB": "Gabon", "GMB": "Gambie", "GHA": "Ghana", "GIN": "Guinée", "GNB": "Guinée-Bissau",
    "KEN": "Kenya", "LSO": "Lesotho", "LBR": "Liberia", "LBY": "Libye", "MDG": "Madagascar",
    "MWI": "Malawi", "MLI": "Mali", "MRT": "Mauritanie", "MUS": "Maurice", "MAR": "Maroc",
    "MOZ": "Mozambique", "NAM": "Namibie", "NER": "Niger", "NGA": "Nigeria", "RWA": "Rwanda",
    "STP": "Sao Tomé-et-Principe", "SEN": "Sénégal", "SYC": "Seychelles", "SLE": "Sierra Leone",
    "SOM": "Somalie", "ZAF": "Afrique du Sud", "SSD": "Soudan du Sud", "SDN": "Soudan", "TZA": "Tanzanie",
    "TGO": "Togo", "TUN": "Tunisie", "UGA": "Ouganda", "ZMB": "Zambie", "ZWE": "Zimbabwe",
}
REGION_DU_PAYS = {iso3: region for region, liste in REGIONS.items() for iso3 in liste}
PAYS_AFRIQUE = sorted(NOMS_PAYS)


def nom_pays(iso3: str) -> str:
    return NOMS_PAYS.get(iso3, iso3)


@dataclass(frozen=True)
class Indicateur:
    code: str
    libelle: str
    pilier: str  # "macro", "ressources" ou "gouvernance"
    unite: str
    source_api: int | None = None  # paramètre "source" de l'API Banque mondiale (ex. 3 = WGI)


# Indicateurs Banque mondiale (World Development Indicators + Worldwide Governance Indicators).
INDICATEURS_BANQUE_MONDIALE: list[Indicateur] = [
    # Macroéconomie
    Indicateur("NY.GDP.MKTP.KD.ZG", "Croissance du PIB réel", "macro", "% annuel"),
    Indicateur("NY.GDP.PCAP.KD", "PIB par habitant (USD constants 2015)", "macro", "USD"),
    Indicateur("FP.CPI.TOTL.ZG", "Inflation (prix à la consommation)", "macro", "% annuel"),
    Indicateur("PA.NUS.FCRF", "Taux de change officiel", "macro", "monnaie locale / USD"),
    Indicateur("BN.CAB.XOKA.GD.ZS", "Solde du compte courant", "macro", "% du PIB"),
    Indicateur("FI.RES.TOTL.MO", "Réserves totales", "macro", "mois d'importations"),
    Indicateur("DT.DOD.DECT.GN.ZS", "Dette extérieure totale", "macro", "% du RNB"),
    Indicateur("NE.EXP.GNFS.ZS", "Exportations de biens et services", "macro", "% du PIB"),
    Indicateur("BX.KLT.DINV.WD.GD.ZS", "Investissements directs étrangers (entrées nettes)", "macro", "% du PIB"),
    Indicateur("NV.AGR.TOTL.ZS", "Agriculture, valeur ajoutée", "macro", "% du PIB"),
    Indicateur("SP.POP.TOTL", "Population totale", "macro", "habitants"),
    # Ressources naturelles
    Indicateur("NY.GDP.TOTL.RT.ZS", "Rentes totales des ressources naturelles", "ressources", "% du PIB"),
    Indicateur("NY.GDP.MINR.RT.ZS", "Rentes minières", "ressources", "% du PIB"),
    Indicateur("NY.GDP.PETR.RT.ZS", "Rentes pétrolières", "ressources", "% du PIB"),
    Indicateur("TX.VAL.FUEL.ZS.UN", "Carburants", "ressources", "% des exportations de marchandises"),
    Indicateur("TX.VAL.MMTL.ZS.UN", "Minerais et métaux", "ressources", "% des exportations de marchandises"),
    # Gouvernance (WGI, estimation de -2,5 à +2,5)
    Indicateur("PV.EST", "Stabilité politique et absence de violence", "gouvernance", "score -2,5 à 2,5", 3),
    Indicateur("GE.EST", "Efficacité des pouvoirs publics", "gouvernance", "score -2,5 à 2,5", 3),
    Indicateur("RL.EST", "État de droit", "gouvernance", "score -2,5 à 2,5", 3),
    Indicateur("CC.EST", "Maîtrise de la corruption", "gouvernance", "score -2,5 à 2,5", 3),
]

# Indicateurs FMI (World Economic Outlook via l'API DataMapper).
# Ils incluent les prévisions officielles du FMI : c'est la référence que le simulateur doit battre.
INDICATEURS_FMI: list[Indicateur] = [
    Indicateur("NGDP_RPCH", "Croissance du PIB réel", "macro", "% annuel"),
    Indicateur("PCPIPCH", "Inflation moyenne", "macro", "% annuel"),
    Indicateur("GGXWDG_NGDP", "Dette publique brute", "macro", "% du PIB"),
    Indicateur("GGXCNL_NGDP", "Solde budgétaire des administrations publiques", "macro", "% du PIB"),
    Indicateur("BCA_NGDPD", "Solde du compte courant", "macro", "% du PIB"),
]
