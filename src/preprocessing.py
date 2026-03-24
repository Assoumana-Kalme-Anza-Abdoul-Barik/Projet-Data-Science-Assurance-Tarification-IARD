"""
preprocessing.py
----------------
Feature engineering pour la tarification IARD.
- Plafonnement de Nb_Sinistres
- Création des tranches d'âge (véhicule & conducteur)
- Encodage One-Hot + ajout de la constante statsmodels
- Construction des matrices X / y pour fréquence et sévérité
"""

import pandas as pd
import statsmodels.api as sm


# --------------------------------------------------------------------------- #
# Nettoyage / recodage
# --------------------------------------------------------------------------- #

def cap_sinistres(df: pd.DataFrame, cap: int = 4) -> pd.DataFrame:
    """
    Regroupe les contrats ayant ≥ `cap` sinistres dans la catégorie `cap`.
    Opère sur une copie.

    Parameters
    ----------
    df : pd.DataFrame  — base des contrats
    cap : int          — seuil de plafonnement (défaut = 4)

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    df['Nb_Sinistres'] = df['Nb_Sinistres'].apply(lambda x: cap if x >= cap else x)
    return df


def add_tranche_age_vehicule(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute la colonne 'Tranche_Age_Vehicule' (tranches en années).
    Opère sur une copie.
    """
    df = df.copy()
    bins   = [0,   2,   5,  10,  15,  20, 100]
    labels = ['0-2 ans', '3-5 ans', '6-10 ans',
              '11-15 ans', '16-20 ans', '20+ ans']
    df['Tranche_Age_Vehicule'] = pd.cut(
        df['Age_Vehicule'],
        bins=bins,
        labels=labels,
        right=True,
        include_lowest=True,
    )
    return df


def add_tranche_age_conducteur(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute la colonne 'Tranche_Age_Conducteur'.
    Opère sur une copie.
    """
    df = df.copy()
    bins   = [17,  25,  35,  45,  55,  65, 100]
    labels = ['18-24 ans', '25-34 ans', '35-44 ans',
              '45-54 ans', '55-64 ans', '65+ ans']
    df['Tranche_Age_Conducteur'] = pd.cut(
        df['Age_Conducteur'],
        bins=bins,
        labels=labels,
        right=True,
    )
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applique l'ensemble du pipeline de preprocessing :
    1. Plafonnement Nb_Sinistres à 4
    2. Tranches d'âge véhicule et conducteur

    Parameters
    ----------
    df : pd.DataFrame  — base des contrats brute

    Returns
    -------
    pd.DataFrame  — base enrichie
    """
    df = cap_sinistres(df)
    df = add_tranche_age_vehicule(df)
    df = add_tranche_age_conducteur(df)
    return df


# --------------------------------------------------------------------------- #
# Construction des matrices pour la modélisation
# --------------------------------------------------------------------------- #

def build_XY_frequence(df: pd.DataFrame):
    """
    Construit X encodé (One-Hot + constante + Exposition)
    et y (Nb_Sinistres) pour le modèle de fréquence.

    Parameters
    ----------
    df : pd.DataFrame  — base des contrats après prepare_features()

    Returns
    -------
    X_encoded : pd.DataFrame
    y         : pd.Series
    """
    X = df.drop(columns=['ID_Police', 'Nb_Sinistres', 'Exposition'])
    y = df['Nb_Sinistres']

    X_encoded = pd.get_dummies(X, drop_first=True)
    X_encoded = sm.add_constant(X_encoded)
    X_encoded['Exposition'] = df['Exposition'].values

    return X_encoded, y


def build_XY_severite(df: pd.DataFrame, target: str = 'Montant_Sinistre'):
    """
    Construit X encodé et y pour le modèle de sévérité.

    Parameters
    ----------
    df     : pd.DataFrame  — base de sévérité
    target : str           — nom de la variable cible (défaut = 'Montant_Sinistre')

    Returns
    -------
    X_encoded : pd.DataFrame
    y         : pd.Series
    """
    X = df.drop(columns=['ID_Police', target])
    y = df[target]

    X_encoded = pd.get_dummies(X, drop_first=True)
    X_encoded = sm.add_constant(X_encoded)

    return X_encoded, y
