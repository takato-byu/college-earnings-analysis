
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Load datasets
scorecard = pd.read_csv(
    ROOT / "data/processed/college_earnings_ipeds_enriched.csv"
)

finance = pd.read_csv(
    ROOT / "data/processed/ipeds_finance_enrollment_provisional.csv"
)

# Select finance variables
finance = finance[
    [
        "UNITID",
        "instructional_expenditure",
        "accounting_standard",
        "undergraduate_fte",
        "graduate_fte",
        "professional_fte",
        "total_fte",
        "instructional_expenditure_per_fte"
    ]
].copy()

# Validate keys
assert scorecard["UNITID"].notna().all()
assert finance["UNITID"].is_unique

# Merge program-level and institution-level data
merged = scorecard.merge(
    finance,
    on="UNITID",
    how="left",
    validate="many_to_one",
    indicator=True
)

print("=== Final Dataset Merge ===")
print("Original programs:", len(scorecard))
print("Original universities:", scorecard["UNITID"].nunique())

print("\nMerge Status:")
print(merged["_merge"].value_counts())

print("\nMatched universities:")
print(
    merged.loc[
        merged["_merge"] == "both", "UNITID"
    ].nunique()
)

print("\nMissing Values:")
print(
    merged[
        [
            "admission_rate",
            "instructional_expenditure_per_fte",
            "total_fte"
        ]
    ].isna().sum()
)

# Complete-case analysis sample
model_vars = [
    "median_earnings_4yr",
    "major_category",
    "institution_type",
    "admission_rate",
    "instructional_expenditure_per_fte",
    "total_fte"
]

complete = merged.dropna(subset=model_vars).copy()

print("\n=== Complete-Case Sample ===")
print("Programs:", len(complete))
print("Universities:", complete["UNITID"].nunique())

print("\nInstitution Types:")
print(complete["institution_type"].value_counts())

# Save merged data without dropping unmatched rows
merged = merged.drop(columns="_merge")

output = ROOT / "data/processed/final_earnings_dataset_provisional.csv"
merged.to_csv(output, index=False)

print("\nSaved:", output)
print("Final Shape:", merged.shape)
