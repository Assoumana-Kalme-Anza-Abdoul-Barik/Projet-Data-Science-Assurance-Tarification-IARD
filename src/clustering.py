"""
clustering.py
-------------
Segmentation du portefeuille par clustering non supervisé.
Utilisé dans notebooks/02_clustering.ipynb pour identifier
des profils de risque homogènes avant la tarification.

Méthodes implémentées :
  - K-Means
  - Gaussian Mixture Model (GMM)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


# --------------------------------------------------------------------------- #
# Préparation des données pour le clustering
# --------------------------------------------------------------------------- #

CLUSTERING_FEATURES = [
    'Age_Conducteur',
    'Age_Vehicule',
    'Puissance_Fiscale',
    'Bonus_Malus',
    'Densite_Population',
    'Exposition',
]


def prepare_clustering_data(df: pd.DataFrame,
                             features: list = None) -> tuple:
    """
    Sélectionne et standardise les variables numériques pour le clustering.

    Parameters
    ----------
    df       : pd.DataFrame  — base des contrats
    features : list | None   — colonnes à utiliser (défaut = CLUSTERING_FEATURES)

    Returns
    -------
    X_scaled : np.ndarray       — données standardisées
    scaler   : StandardScaler   — scaler ajusté (pour inverse_transform)
    """
    if features is None:
        features = CLUSTERING_FEATURES

    X = df[features].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


# --------------------------------------------------------------------------- #
# Sélection du nombre optimal de clusters
# --------------------------------------------------------------------------- #

def plot_elbow(X_scaled: np.ndarray,
               k_range: range = range(2, 11),
               figsize: tuple = (10, 4)) -> None:
    """
    Affiche la courbe d'inertie (méthode du coude) pour K-Means.

    Parameters
    ----------
    X_scaled : np.ndarray  — données standardisées
    k_range  : range       — plage de k à tester
    figsize  : tuple
    """
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init='auto')
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    plt.figure(figsize=figsize)
    plt.plot(list(k_range), inertias, marker='o', color='teal')
    plt.xlabel('Nombre de clusters k')
    plt.ylabel('Inertie')
    plt.title('Méthode du Coude — K-Means')
    plt.tight_layout()
    plt.show()


def plot_silhouette(X_scaled: np.ndarray,
                    k_range: range = range(2, 11),
                    figsize: tuple = (10, 4)) -> None:
    """
    Affiche les scores de silhouette pour différentes valeurs de k.
    """
    scores = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init='auto')
        labels = km.fit_predict(X_scaled)
        scores.append(silhouette_score(X_scaled, labels))

    plt.figure(figsize=figsize)
    plt.plot(list(k_range), scores, marker='o', color='steelblue')
    plt.xlabel('Nombre de clusters k')
    plt.ylabel('Score de Silhouette')
    plt.title('Score de Silhouette — K-Means')
    plt.tight_layout()
    plt.show()


# --------------------------------------------------------------------------- #
# K-Means
# --------------------------------------------------------------------------- #

def fit_kmeans(X_scaled: np.ndarray,
               n_clusters: int = 4,
               random_state: int = 42) -> KMeans:
    """
    Ajuste un K-Means et retourne le modèle ajusté.

    Parameters
    ----------
    X_scaled    : np.ndarray
    n_clusters  : int
    random_state: int

    Returns
    -------
    KMeans  — modèle ajusté (.labels_ disponible)
    """
    print(f"Ajustement K-Means avec k={n_clusters}...")
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init='auto')
    km.fit(X_scaled)
    sil = silhouette_score(X_scaled, km.labels_)
    print(f"  → Inertie : {km.inertia_:.1f} | Silhouette : {sil:.4f}")
    return km


# --------------------------------------------------------------------------- #
# Gaussian Mixture Model
# --------------------------------------------------------------------------- #

def fit_gmm(X_scaled: np.ndarray,
            n_components: int = 4,
            covariance_type: str = 'full',
            random_state: int = 42) -> GaussianMixture:
    """
    Ajuste un GMM et retourne le modèle ajusté.

    Parameters
    ----------
    X_scaled        : np.ndarray
    n_components    : int
    covariance_type : str  — 'full', 'tied', 'diag', 'spherical'
    random_state    : int

    Returns
    -------
    GaussianMixture  — modèle ajusté (.predict() disponible)
    """
    print(f"Ajustement GMM avec {n_components} composantes ({covariance_type})...")
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_state,
    )
    gmm.fit(X_scaled)
    labels = gmm.predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    print(f"  → BIC : {gmm.bic(X_scaled):.1f} | AIC : {gmm.aic(X_scaled):.1f} | Silhouette : {sil:.4f}")
    return gmm


# --------------------------------------------------------------------------- #
# Analyse des clusters
# --------------------------------------------------------------------------- #

def add_cluster_labels(df: pd.DataFrame,
                        labels: np.ndarray,
                        col_name: str = 'Cluster') -> pd.DataFrame:
    """
    Ajoute les labels de cluster au DataFrame original.

    Parameters
    ----------
    df       : pd.DataFrame  — base des contrats (index aligné avec labels)
    labels   : np.ndarray    — labels issus de km.labels_ ou gmm.predict()
    col_name : str

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()
    df[col_name] = labels
    return df


def cluster_profile(df: pd.DataFrame,
                    features: list = None,
                    cluster_col: str = 'Cluster') -> pd.DataFrame:
    """
    Calcule le profil moyen de chaque cluster (moyenne des features numériques
    + fréquence de sinistres).

    Returns
    -------
    pd.DataFrame  — tableau de profils, index = cluster
    """
    if features is None:
        features = CLUSTERING_FEATURES + ['Nb_Sinistres']

    profile = df.groupby(cluster_col)[features].mean().round(3)
    profile['Nb_Contrats'] = df.groupby(cluster_col).size()
    return profile
