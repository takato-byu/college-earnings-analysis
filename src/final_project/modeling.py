
import statsmodels.formula.api as smf


def fit_earnings_model(df, formula, cluster=True):
    """
    Fit an OLS regression model.

    Parameters
    ----------
    df : pandas.DataFrame
        Analysis dataset.
    formula : str
        Statsmodels regression formula.
    cluster : bool
        Whether to use university-clustered standard errors.

    Returns
    -------
    statsmodels regression results
    """
    model = smf.ols(
        formula=formula,
        data=df
    )

    if cluster:
        if "UNITID" not in df.columns:
            raise ValueError("UNITID is required for clustering.")

        result = model.fit(
            cov_type="cluster",
            cov_kwds={"groups": df["UNITID"]}
        )
    else:
        result = model.fit()

    return result


import numpy as np
import pandas as pd


def compare_models(models):
    """
    Compare fitted regression models.

    Parameters
    ----------
    models : dict
        Dictionary of fitted statsmodels results.

    Returns
    -------
    pandas.DataFrame
        Model comparison statistics.
    """
    results = []

    for name, model in models.items():
        rmse = np.sqrt(np.mean(model.resid ** 2))

        results.append({
            "Model": name,
            "N": int(model.nobs),
            "R_squared": model.rsquared,
            "Adjusted_R_squared": model.rsquared_adj,
            "RMSE": rmse,
            "AIC": model.aic,
            "BIC": model.bic
        })

    return pd.DataFrame(results).set_index("Model")
