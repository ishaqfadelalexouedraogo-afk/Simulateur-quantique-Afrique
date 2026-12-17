"""Réglages communs aux tests."""

import pytest

from simulateur.modele import preparation


@pytest.fixture(autouse=True, scope="session")
def _histoire_complete():
    """Les tests vérifient que le modèle retrouve des effets plantés dans des séries fictives
    courtes (2 à 8 pays) : on leur donne toute l'histoire. La fenêtre glissante, réglée pour
    les données réelles, a son propre test."""
    ancienne = preparation.FENETRE_ANNEES
    preparation.FENETRE_ANNEES = None
    yield
    preparation.FENETRE_ANNEES = ancienne
