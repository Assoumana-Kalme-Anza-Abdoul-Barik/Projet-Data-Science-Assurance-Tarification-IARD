"""
data.py
-------
Chargement et renommage des bases OpenML pour la tarification IARD.
Fournit : df_contrats, df_sinistres, df_severite
"""

from sklearn.datasets import fetch_openml
import pandas as pd


# --------------------------------------------------------------------------- #
# Dictionnaires de renommage
# --------------------------------------------------------------------------- #

COLUMNS_CONTRATS = {
    'IDpol':       'ID_Police',
    'ClaimNb':     'Nb_Sinistres',
    'Exposure':    'Exposition',
    'Area':        'Zone',
    'VehPower':    'Puissance_Fiscale',
    'VehAge':      'Age_Vehicule',
    'DrivAge':     'Age_Conducteur',
    'BonusMalus':  'Bonus_Malus',
    'VehBrand':    'Marque_Vehicule',
    'VehGas':      'Carburant',
    'Density':     'Densite_Population',
    'Region':      'Region_France',
}

COLUMNS_SINISTRES = {
    'IDpol':        'ID_Police',
    'ClaimAmount':  'Montant_Sinistre',
}

REGION_NAMES = {
    'R11': "Île-de-France",
    'R21': "Champagne-Ardenne",
    'R22': "Picardie",
    'R23': "Haute-Normandie",
    'R24': "Centre-Val de Loire",
    'R25': "Bourgogne",
    'R26': "Basse-Normandie",
    'R31': "Nord-Pas-de-Calais",
    'R41': "Lorraine",
    'R42': "Alsace",
    'R43': "Franche-Comté",
    'R52': "Pays de la Loire",
    'R53': "Bretagne",
    'R54': "Poitou-Charentes",
    'R72': "Aquitaine",
    'R73': "Midi-Pyrénées",
    'R74': "Limousin",
    'R82': "Rhône-Alpes",
    'R83': "Auvergne",
    'R91': "Languedoc-Roussillon",
    'R93': "Provence-Alpes-Côte d'Azur",
    'R94': "Corse",
}


# --------------------------------------------------------------------------- #
# Fonctions de chargement
# --------------------------------------------------------------------------- #

def load_contrats() -> pd.DataFrame:
    """
    Charge la base des contrats (OpenML id=41214),
    renomme les colonnes et traduit les codes région.

    Returns
    -------
    pd.DataFrame
        Base des contrats renommée.
    """
    print("Chargement de la Base des Contrats (OpenML 41214)...")
    df = fetch_openml(data_id=41214, as_frame=True).data
    df.rename(columns=COLUMNS_CONTRATS, inplace=True)
    df['Region_France'] = df['Region_France'].map(REGION_NAMES)
    print(f"  → {len(df):,} lignes chargées.")
    return df


def load_sinistres() -> pd.DataFrame:
    """
    Charge la base des sinistres bruts (OpenML id=41215)
    et renomme les colonnes clés.

    Returns
    -------
    pd.DataFrame
        Base des sinistres renommée.
    """
    print("Chargement de la Base des Sinistres (OpenML 41215)...")
    df = fetch_openml(data_id=41215, as_frame=True).data
    df.rename(columns=COLUMNS_SINISTRES, inplace=True)
    print(f"  → {len(df):,} lignes chargées.")
    return df


def build_severite(df_contrats: pd.DataFrame,
                   df_sinistres: pd.DataFrame) -> pd.DataFrame:
    """
    Construit la base de sévérité par jointure interne
    des montants de sinistres sur les facteurs de risque des contrats.
    Les colonnes cibles de fréquence (Nb_Sinistres, Exposition) sont exclues
    pour éviter toute fuite de données.

    Parameters
    ----------
    df_contrats : pd.DataFrame
        Base des contrats (issue de load_contrats).
    df_sinistres : pd.DataFrame
        Base des sinistres (issue de load_sinistres).

    Returns
    -------
    pd.DataFrame
        Base de sévérité prête pour la modélisation.
    """
    df = pd.merge(
        left=df_sinistres,
        right=df_contrats.drop(columns=['Nb_Sinistres', 'Exposition']),
        on='ID_Police',
        how='inner',
    )
    print(f"Base de Sévérité construite : {len(df):,} sinistres.")
    return df


def load_all():
    """
    Charge et retourne les trois bases dans l'ordre :
    df_contrats, df_sinistres, df_severite.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
    """
    df_contrats  = load_contrats()
    df_sinistres = load_sinistres()
    df_severite  = build_severite(df_contrats, df_sinistres)
    return df_contrats, df_sinistres, df_severite


# --------------------------------------------------------------------------- #
# Exécution directe (test rapide)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    df_c, df_s, df_sev = load_all()
    print("\n--- df_contrats ---")
    df_c.info()
    print("\n--- df_sinistres ---")
    df_s.info()
    print("\n--- df_severite ---")
    df_sev.info()
