
import numpy as np
import pandas as pd

from final_project import (
    load_data,
    clean_data,
    fit_earnings_model
)


# ----------------------------------------
# 1. Load and prepare data
# ----------------------------------------

df = load_data(
    "data/processed/final_earnings_dataset_provisional.csv"
)

df = clean_data(df).copy()

df["log_total_fte"] = np.log(df["total_fte"])


# ----------------------------------------
# 2. Define full regression model
# ----------------------------------------

formula = (
    "median_earnings_4yr ~ "
    "C(major_category) "
    "+ C(institution_type) "
    "+ admission_rate "
    "+ instructional_expenditure_per_fte "
    "+ log_total_fte"
)


# ----------------------------------------
# 3. Fit original model
# ----------------------------------------

original_model = fit_earnings_model(
    df,
    formula,
    cluster=True
)


# ----------------------------------------
# 4. Identify high-expenditure universities
# ----------------------------------------

university_expenditure = (
    df.groupby("UNITID")[
        "instructional_expenditure_per_fte"
    ]
    .first()
)

threshold = university_expenditure.quantile(0.99)

high_expenditure_ids = university_expenditure[
    university_expenditure > threshold
].index

print("\n=== High-Expenditure Universities ===")
print(f"99th percentile threshold: ${threshold:,.2f}")
print(f"Universities excluded: {len(high_expenditure_ids)}")
print(f"UNITIDs excluded: {list(high_expenditure_ids)}")


# ----------------------------------------
# 5. Remove these universities
# ----------------------------------------

df_filtered = df[
    ~df["UNITID"].isin(high_expenditure_ids)
].copy()

print("\n=== Sample Sizes ===")
print(
    f"Original: {len(df)} programs, "
    f"{df['UNITID'].nunique()} universities"
)

print(
    f"Filtered: {len(df_filtered)} programs, "
    f"{df_filtered['UNITID'].nunique()} universities"
)


# ----------------------------------------
# 6. Fit sensitivity model
# ----------------------------------------

sensitivity_model = fit_earnings_model(
    df_filtered,
    formula,
    cluster=True
)


# ----------------------------------------
# 7. Compare key coefficients
# ----------------------------------------

variables = [
    "C(institution_type)[T.Public]",
    "admission_rate",
    "instructional_expenditure_per_fte",
    "log_total_fte"
]

results = []

for variable in variables:
    results.append({
        "Variable": variable,
        "Original_Coefficient":
            original_model.params[variable],
        "Original_P_value":
            original_model.pvalues[variable],
        "Filtered_Coefficient":
            sensitivity_model.params[variable],
        "Filtered_P_value":
            sensitivity_model.pvalues[variable]
    })

comparison = pd.DataFrame(results)

print("\n=== Sensitivity Analysis Results ===")
print(comparison.round(4).to_string(index=False))


# ----------------------------------------
# 8. Compare model fit
# ----------------------------------------

print("\n=== Model Fit ===")

print(
    f"Original M3 R²: "
    f"{original_model.rsquared:.4f}"
)

print(
    f"Filtered M3 R²: "
    f"{sensitivity_model.rsquared:.4f}"
)
