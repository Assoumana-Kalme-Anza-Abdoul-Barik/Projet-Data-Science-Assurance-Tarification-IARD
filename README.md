# Tarification IARD — Modélisation Fréquence-Sévérité

Projet de tarification en assurance automobile (IARD) basé sur la méthode actuarielle standard Fréquence × Sévérité, appliquée aux données OpenML **freMTPL2freq** (id 41214) et **freMTPL2sev** (id 41215).

## Objectif

Estimer la **Prime Pure** individuelle :

$$\text{Prime Pure} = \mathbb{E}[\text{Fréquence} \mid X] \times \mathbb{E}[\text{Sévérité} \mid X]$$

## Structure du projet

```
iard-tarification/
├── data/
│   ├── raw/          # données OpenML brutes (ne jamais modifier)
│   └── processed/    # données nettoyées/transformées
├── notebooks/
│   ├── 01_exploration.ipynb      # EDA, qualité, bivariées, corrélations
│   ├── 02_clustering.ipynb       # K-Means / GMM — profils de risque
│   └── 03_glm_tarification.ipynb # ZIP, ZINB, Tweedie, GLM Gamma, Prime Pure
├── src/
│   ├── __init__.py
│   ├── data.py           # chargement OpenML et renommage
│   ├── preprocessing.py  # feature engineering, tranches d'âge, matrices X/y
│   ├── clustering.py     # K-Means, GMM, profils de clusters
│   └── glm.py            # modèles fréquence et sévérité, prime pure
├── outputs/              # résultats, graphiques, primes exportées
├── requirements.txt
└── README.md
```

## Données

| Base            | OpenML ID | Contenu                            |
|-----------------|-----------|------------------------------------|
| freMTPL2freq    | 41214     | 678 013 contrats, facteurs de risque |
| freMTPL2sev     | 41215     | 26 639 sinistres avec montants      |

Les données sont chargées automatiquement via `sklearn.datasets.fetch_openml` — aucun téléchargement manuel n'est nécessaire.

## Modèles implémentés

| Étape       | Modèle                          | Librairie     |
|-------------|---------------------------------|---------------|
| Fréquence   | ZIP (Zero-Inflated Poisson)     | statsmodels   |
| Fréquence   | ZINB (Zero-Inflated Neg. Binom) | statsmodels   |
| Fréquence   | GLM Tweedie                     | statsmodels   |
| Sévérité    | GLM Gamma (lien log)            | statsmodels   |
| Clustering  | K-Means                         | scikit-learn  |
| Clustering  | Gaussian Mixture Model (GMM)    | scikit-learn  |

## Résultats clés

- Fréquence de sinistres : **~4%**
- Modèle de fréquence retenu : **ZINB** (meilleur AIC)
- Modèle de sévérité : **GLM Gamma**
- Variable la plus discriminante : **Bonus-Malus**

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation rapide

```python
from src import load_all, prepare_features, build_XY_frequence
from src.glm import fit_zinb, fit_gamma_severite, compute_prime_pure

df_contrats, df_sinistres, df_severite = load_all()
df_contrats = prepare_features(df_contrats)
X, y = build_XY_frequence(df_contrats)
model = fit_zinb(X, y)
```

## Auteur

**Abdoul Barik ASSOUMANA**  
Master 2 Économétrie & Statistiques — ISFA, Lyon  
[LinkedIn](https://www.linkedin.com/in/abdoul-barik-assoumana-601a35291/) | [GitHub](https://github.com/Assoumana-Kalme-Anza-Abdoul-Barik)
