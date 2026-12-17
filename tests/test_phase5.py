"""Tests de la phase 5 : données du tableau de bord et fichier HTML autonome."""

import json
import re

import pytest

from simulateur.config import PAYS_PILOTES
from simulateur import config, tableau_de_bord
from simulateur.ingestion.coups import COW_VERS_ISO3
from simulateur.modele import demo


@pytest.fixture(scope="module")
def donnees_tableau(tmp_path_factory):
    dossier = tmp_path_factory.mktemp("propre")
    demo.ecrire(dossier, pays=list(PAYS_PILOTES))
    return tableau_de_bord.construire_donnees(
        dossier, horizon=3, nb_trajectoires=200, est_demo=True, pays_retenus=["COD", "MAR"]
    )


def test_grille_couvre_les_54_pays_sans_collision():
    grille = tableau_de_bord.GRILLE_AFRIQUE
    assert set(grille) == set(COW_VERS_ISO3.values()) == set(config.NOMS_PAYS)
    assert len(set(grille.values())) == 54  # une case par pays


def test_donnees_du_tableau(donnees_tableau):
    d = donnees_tableau
    assert set(d["pays"]) == {"COD", "MAR"}
    assert d["demo"] and "FICTIVES" in d["mention"]
    pays = d["pays"]["COD"]
    assert len(pays["scenarios"]) == 4 * len(tableau_de_bord.CHOCS_PRIX)
    ref = pays["scenarios"]["0|0|0"]
    assert set(ref["q"]) == {"croissance", "inflation", "compte_courant"}
    assert len(ref["q"]["croissance"]["q50"]) == 3
    crise = ref["p"]["Crise politique (coup ou tentative)"]
    assert len(crise["annuel"]) == 3 and 0 <= crise["periode"] <= 1
    # Crise forcée la première année : probabilité 1 cette année-là.
    assert pays["scenarios"]["0|1|0"]["p"]["Crise politique (coup ou tentative)"]["annuel"][0] == 1.0
    # Une baisse des prix du cuivre et du cobalt réduit la croissance médiane de la RD Congo.
    assert pays["scenarios"]["-50|0|0"]["q"]["croissance"]["q50"][0] < ref["q"]["croissance"]["q50"][0]


def test_html_autonome_et_sur(donnees_tableau, tmp_path):
    d = json.loads(json.dumps(donnees_tableau))
    d["pays"]["COD"]["profil"] = "</script><script>alert(1)</script>"  # donnée hostile
    chemin = tableau_de_bord.ecrire_html(d, tmp_path / "tdb.html")
    html = chemin.read_text(encoding="utf-8")
    assert "/*__DONNEES__*/" not in html
    assert "</script><script>alert(1)" not in html  # « </ » échappé : la donnée ne ferme pas la balise
    assert html.count("</script>") == 1
    assert not re.search(r'<(script|link)[^>]+(src|href)="https?:', html)  # aucune ressource externe
    charge = re.search(r"const D = (\{.*?\});\n", html, re.S).group(1)
    assert json.loads(charge.replace("<\\/", "</"))["pays"]["COD"]["nom"] == "RD Congo"
