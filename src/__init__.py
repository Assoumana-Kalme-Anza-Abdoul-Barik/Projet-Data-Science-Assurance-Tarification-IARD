"""
src/
----
Package source du projet Tarification IARD.

Modules :
  data          — chargement et renommage des bases OpenML
  preprocessing — feature engineering et construction des matrices
  glm           — modèles fréquence (ZIP, ZINB, Tweedie) et sévérité (Gamma)
  clustering    — segmentation K-Means / GMM
"""

from .data import load_contrats, load_sinistres, build_severite, load_all
from .preprocessing import prepare_features, build_XY_frequence, build_XY_severite
from .glm import fit_zip, fit_zinb, fit_tweedie, fit_gamma_severite, compute_prime_pure
from .clustering import fit_kmeans, fit_gmm, add_cluster_labels, cluster_profile

__all__ = [
    # data
    "load_contrats", "load_sinistres", "build_severite", "load_all",
    # preprocessing
    "prepare_features", "build_XY_frequence", "build_XY_severite",
    # glm
    "fit_zip", "fit_zinb", "fit_tweedie", "fit_gamma_severite", "compute_prime_pure",
    # clustering
    "fit_kmeans", "fit_gmm", "add_cluster_labels", "cluster_profile",
]
