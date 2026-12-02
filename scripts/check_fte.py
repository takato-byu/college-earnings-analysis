
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data/raw/efia2023.csv",
    low_memory=False
)

final = pd.read_csv(
    ROOT / "data/processed/final_earnings_dataset_provisional.csv"
)

# Restrict to universities in the analysis sample
model_vars = [
    "median_earnings_4yr",
    "major_category",
    "institution_type",
    "admission_rate",
    "instructional_expenditure_per_fte",
    "total_fte"
]

analysis_ids = (
    final.dropna(subset=model_vars)["UNITID"].unique()
)

fte = df[df["UNITID"].isin(analysis_ids)].copy()

cols = [
    "FTEUG", "FTEGD", "FTEDPP",
    "EFTEUG", "EFTEGD"
]

for col in cols:
    fte[col] = pd.to_numeric(
        fte[col], errors="coerce"
    )

print("=== FTE Validation ===")
print("Universities:", len(fte))

print("\nMissing Components:")
print(fte[cols].isna().sum())

print("\nReported vs Estimated Undergraduate FTE:")
print(
    (fte["FTEUG"] - fte["EFTEUG"])
    .describe()
)

print("\nReported vs Estimated Graduate FTE:")
print(
    (fte["FTEGD"] - fte["EFTEGD"])
    .describe()
)

print("\nUniversities with Professional FTE:")
print(fte["FTEDPP"].notna().sum())

print("\nProfessional FTE Examples:")
print(
    fte.loc[
        fte["FTEDPP"].notna(),
        ["UNITID", "FTEUG", "FTEGD", "FTEDPP"]
    ].head(15).to_string(index=False)
)


print("\n=== Missing Graduate FTE ===")

print(
    fte.loc[
        fte["FTEGD"].isna(),
        [
            "UNITID",
            "FTEUG",
            "FTEGD",
            "FTEDPP",
            "XFTEGD",
            "XFTEDPP"
        ]
    ].to_string(index=False)
)

print("\n=== Graduate FTE Reporting Flags ===")
print(fte["XFTEGD"].value_counts(dropna=False))

print("\n=== Professional FTE Reporting Flags ===")
print(fte["XFTEDPP"].value_counts(dropna=False))

print("\n=== Reported vs Estimated Differences ===")

print(
    "Undergraduate universities with differences:",
    (fte["FTEUG"] != fte["EFTEUG"]).sum()
)

valid_grad = fte[
    fte["FTEGD"].notna()
    & fte["EFTEGD"].notna()
]

print(
    "Graduate universities with differences:",
    (
        valid_grad["FTEGD"]
        != valid_grad["EFTEGD"]
    ).sum()
)
