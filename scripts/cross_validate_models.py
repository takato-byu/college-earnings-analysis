
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error

from final_project import load_data, clean_data
import statsmodels.formula.api as smf


df = clean_data(
    load_data(
        "data/processed/final_earnings_dataset_provisional.csv"
    )
)

df["log_total_fte"] = np.log(df["total_fte"])

formulas = {
    "M1": "median_earnings_4yr ~ C(major_category)",
    "M2": (
        "median_earnings_4yr ~ C(major_category) "
        "+ C(institution_type)"
    ),
    "M3": (
        "median_earnings_4yr ~ C(major_category) "
        "+ C(institution_type) "
        "+ admission_rate "
        "+ instructional_expenditure_per_fte "
        "+ log_total_fte"
    )
}

# Fix categorical levels across all folds
for col in ["major_category", "institution_type"]:
    df[col] = pd.Categorical(
        df[col],
        categories=sorted(df[col].unique())
    )

cv = GroupKFold(n_splits=5)
results = []

for fold, (train_idx, test_idx) in enumerate(
    cv.split(df, groups=df["UNITID"]),
    start=1
):
    train = df.iloc[train_idx]
    test = df.iloc[test_idx]

    for name, formula in formulas.items():
        model = smf.ols(
            formula=formula,
            data=train
        ).fit()

        predictions = model.predict(test)

        rmse = np.sqrt(
            mean_squared_error(
                test["median_earnings_4yr"],
                predictions
            )
        )

        results.append({
            "Model": name,
            "Fold": fold,
            "RMSE": rmse
        })

results_df = pd.DataFrame(results)

print("\n=== Cross-Validation Results ===")
print(
    results_df.groupby("Model")["RMSE"]
    .agg(["mean", "std"])
    .round(2)
)
