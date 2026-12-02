
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data/processed/final_earnings_dataset_provisional.csv"
)

model_vars = [
    "median_earnings_4yr",
    "major_category",
    "institution_type",
    "admission_rate",
    "instructional_expenditure_per_fte",
    "total_fte"
]

complete = df.dropna(subset=model_vars).copy()

print("=== Analysis Sample ===")
print("Programs:", len(complete))
print("Universities:", complete["UNITID"].nunique())

print("\n=== Descriptive Statistics ===")
print(
    complete[
        [
            "median_earnings_4yr",
            "admission_rate",
            "instructional_expenditure_per_fte",
            "total_fte"
        ]
    ].describe().round(2)
)

print("\n=== Potential Data Quality Issues ===")
print(
    "Zero instructional expenditure:",
    (complete["instructional_expenditure"] == 0).sum()
)

print(
    "FTE below 10:",
    (complete["total_fte"] < 10).sum()
)

print(
    "Expenditure per FTE above $100,000:",
    (
        complete["instructional_expenditure_per_fte"]
        > 100000
    ).sum()
)

print("\n=== Largest Expenditure per FTE ===")
print(
    complete[
        [
            "university",
            "instructional_expenditure_per_fte",
            "total_fte"
        ]
    ]
    .drop_duplicates(subset="university")
    .sort_values(
        "instructional_expenditure_per_fte",
        ascending=False
    )
    .head(10)
    .to_string(index=False)
)

print("\n=== University-Level Institution Types ===")
print(
    complete[
        ["UNITID", "institution_type"]
    ]
    .drop_duplicates()
    ["institution_type"]
    .value_counts()
)
