
import numpy as np

from final_project import (
    load_data,
    clean_data,
    fit_earnings_model,
    compare_models
)

# Load and clean data
df = load_data(
    "data/processed/final_earnings_dataset_provisional.csv"
)

df = clean_data(df)

# Log-transform university size
df["log_total_fte"] = np.log(df["total_fte"])

# Define regression formulas
formulas = {
    "M1": (
        "median_earnings_4yr ~ C(major_category)"
    ),
    "M2": (
        "median_earnings_4yr ~ "
        "C(major_category) + C(institution_type)"
    ),
    "M3": (
        "median_earnings_4yr ~ "
        "C(major_category) + C(institution_type) "
        "+ admission_rate "
        "+ instructional_expenditure_per_fte "
        "+ log_total_fte"
    )
}

# Fit models
models = {}

for name, formula in formulas.items():
    models[name] = fit_earnings_model(
        df,
        formula,
        cluster=True
    )

    print(f"\n{'=' * 20} {name} {'=' * 20}")
    print(models[name].summary())

# Compare models
comparison = compare_models(models)

print("\n=== Model Comparison ===")
print(comparison.round(4))

