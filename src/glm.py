"""
glm.py
------
Modèles actuariels de tarification Fréquence-Sévérité.

Fréquence :
  - ZIP  (Zero-Inflated Poisson)
  - ZINB (Zero-Inflated Negative Binomial)
  - GLM  Tweedie (alternative actuarielle sans double processus)

Sévérité :
  - GLM  Gamma  (coût moyen conditionnel)

Chaque fonction retourne l'objet résultat statsmodels ajusté,
ce qui donne accès à .summary(), .predict(), .params, etc.
"""

import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.count_model import (
    ZeroInflatedPoisson,
    ZeroInflatedNegativeBinomialP,
)


# --------------------------------------------------------------------------- #
# Modèles de Fréquence
# --------------------------------------------------------------------------- #

def fit_zip(X: pd.DataFrame, y: pd.Series, maxiter: int = 50):
    """
    Ajuste un modèle Zero-Inflated Poisson (ZIP).

    Parameters
    ----------
    X       : pd.DataFrame  — matrice des prédicteurs (constante incluse)
    y       : pd.Series     — nombre de sinistres (variable cible)
    maxiter : int           — nombre maximum d'itérations (défaut = 50)

    Returns
    -------
    ZeroInflatedPoissonResults
    """
    print("Ajustement du modèle ZIP (Zero-Inflated Poisson)...")
    model = ZeroInflatedPoisson(
        endog=y,
        exog=X,
        exog_infl=X,
        inflation='logit',
    ).fit(maxiter=maxiter, disp=False)
    print("  → ZIP ajusté. AIC :", round(model.aic, 2))
    return model


def fit_zinb(X: pd.DataFrame, y: pd.Series, maxiter: int = 50):
    """
    Ajuste un modèle Zero-Inflated Negative Binomial (ZINB).

    Parameters
    ----------
    X       : pd.DataFrame
    y       : pd.Series
    maxiter : int

    Returns
    -------
    ZeroInflatedNegativeBinomialPResults
    """
    print("Ajustement du modèle ZINB (Zero-Inflated Negative Binomial)...")
    model = ZeroInflatedNegativeBinomialP(
        endog=y,
        exog=X,
        exog_infl=X,
        inflation='logit',
    ).fit(maxiter=maxiter, disp=False)
    print("  → ZINB ajusté. AIC :", round(model.aic, 2))
    return model


def fit_tweedie(X: pd.DataFrame, y: pd.Series, var_power: float = 1.5):
    """
    Ajuste un GLM Tweedie (alternative actuarielle au modèle double processus).
    var_power=1.5 correspond à un Compound Poisson-Gamma, standard pour la
    modélisation fréquence/coût globale.

    Parameters
    ----------
    X         : pd.DataFrame
    y         : pd.Series
    var_power : float — puissance de la variance Tweedie (défaut = 1.5)

    Returns
    -------
    GLMResultsWrapper
    """
    print(f"Ajustement du GLM Tweedie (var_power={var_power})...")
    model = sm.GLM(
        endog=y,
        exog=X,
        family=sm.families.Tweedie(
            link=sm.families.links.log(),
            var_power=var_power,
        ),
    ).fit()
    print("  → Tweedie ajusté. AIC :", round(model.aic, 2))
    return model


def compare_frequence_models(zip_model, zinb_model, tweedie_model) -> pd.DataFrame:
    """
    Retourne un tableau comparatif AIC / Log-Likelihood
    pour les trois modèles de fréquence.

    Parameters
    ----------
    zip_model     : résultat ZIP
    zinb_model    : résultat ZINB
    tweedie_model : résultat Tweedie

    Returns
    -------
    pd.DataFrame
    """
    results = {
        'ZIP':     {'AIC': zip_model.aic,     'Log-Likelihood': zip_model.llf},
        'ZINB':    {'AIC': zinb_model.aic,    'Log-Likelihood': zinb_model.llf},
        'Tweedie': {'AIC': tweedie_model.aic, 'Log-Likelihood': tweedie_model.llf},
    }
    df = pd.DataFrame(results).T.sort_values('AIC')
    return df


# --------------------------------------------------------------------------- #
# Modèle de Sévérité
# --------------------------------------------------------------------------- #

def fit_gamma_severite(X: pd.DataFrame, y: pd.Series):
    """
    Ajuste un GLM Gamma avec lien logarithmique pour la sévérité.
    Seuls les sinistres (y > 0) sont utilisés.

    Parameters
    ----------
    X : pd.DataFrame  — matrice des prédicteurs (constante incluse)
    y : pd.Series     — montant du sinistre

    Returns
    -------
    GLMResultsWrapper
    """
    mask = y > 0
    print(f"Ajustement GLM Gamma sur {mask.sum():,} sinistres non nuls...")
    model = sm.GLM(
        endog=y[mask],
        exog=X[mask],
        family=sm.families.Gamma(link=sm.families.links.log()),
    ).fit()
    print("  → GLM Gamma ajusté. AIC :", round(model.aic, 2))
    return model


# --------------------------------------------------------------------------- #
# Prime Pure
# --------------------------------------------------------------------------- #

def compute_prime_pure(freq_model, sev_model,
                       X_freq: pd.DataFrame,
                       X_sev: pd.DataFrame) -> pd.Series:
    """
    Calcule la prime pure individuelle :
        Prime Pure = E[Fréquence | X] × E[Sévérité | X]

    Parameters
    ----------
    freq_model : modèle de fréquence ajusté (ZIP, ZINB ou Tweedie)
    sev_model  : modèle de sévérité ajusté (GLM Gamma)
    X_freq     : pd.DataFrame — matrice de prédicteurs fréquence
    X_sev      : pd.DataFrame — matrice de prédicteurs sévérité

    Returns
    -------
    pd.Series — prime pure prédite pour chaque assuré
    """
    freq_pred = freq_model.predict(X_freq)
    sev_pred  = sev_model.predict(X_sev)

    # Aligner les index si nécessaire
    prime_pure = freq_pred.values * sev_pred.values
    return pd.Series(prime_pure, name='Prime_Pure')
