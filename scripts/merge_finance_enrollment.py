
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# 1. Load cleaned datasets
finance = pd.read_csv(
    ROOT / "data/processed/ipeds_finance_clean.csv"
)

enrollment = pd.read_csv(
    ROOT / "data/processed/ipeds_enrollment_clean.csv"
)

# 2. Select relevant enrollment columns
enrollment = enrollment[
    ["UNITID", "undergraduate_fte",
     "graduate_fte", "professional_fte", "total_fte"]
].copy()

# 3. Merge by institution ID
merged = finance.merge(
    enrollment,
    on="UNITID",
    how="left",
    validate="one_to_one",
    indicator=True
)

# 4. Evaluate merge coverage
print("=== Finance + Enrollment Merge ===")
print("Finance institutions:", len(finance))
print("Enrollment institutions:", len(enrollment))

print("\nMerge Status:")
print(merged["_merge"].value_counts())

# 5. Calculate provisional expenditure per FTE
merged["instructional_expenditure_per_fte"] = (
    merged["instructional_expenditure"]
    / merged["total_fte"]
)

merged["instructional_expenditure_per_fte"] = (
    merged["instructional_expenditure_per_fte"]
    .replace([np.inf, -np.inf], np.nan)
)

# 6. Inspect data quality
print("\nMissing Total FTE:")
print(merged["total_fte"].isna().sum())

print("\nMissing Expenditure per FTE:")
print(
    merged["instructional_expenditure_per_fte"]
    .isna().sum()
)

print("\nExpenditure per FTE Summary:")
print(
    merged["instructional_expenditure_per_fte"]
    .describe()
)

# 7. Check unusual values
print("\nInstitutions with FTE below 10:")
print((merged["total_fte"] < 10).sum())

print("\nInstitutions with zero expenditure:")
print((merged["instructional_expenditure"] == 0).sum())

# 8. Save provisional merged dataset
merged = merged.drop(columns="_merge")

output = (
    ROOT / "data/processed/"
    "ipeds_finance_enrollment_provisional.csv"
)

merged.to_csv(output, index=False)

print("\nSaved:", output)
print("Final Shape:", merged.shape)
