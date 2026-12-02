
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Load GASB and FASB datasets
gasb = pd.read_csv(
    ROOT / "data/raw/f2223_f1a.csv",
    low_memory=False
)

fasb = pd.read_csv(
    ROOT / "data/raw/f2223_f2.csv",
    low_memory=False
)

# Check for overlapping institutions
overlap = set(gasb["UNITID"]) & set(fasb["UNITID"])
print("Overlapping institutions:", len(overlap))

# Prepare GASB instructional expenditures
gasb_clean = gasb[
    ["UNITID", "F1C011"]
].copy()

gasb_clean = gasb_clean.rename(
    columns={"F1C011": "instructional_expenditure"}
)

gasb_clean["accounting_standard"] = "GASB"

# Prepare FASB instructional expenditures
fasb_clean = fasb[
    ["UNITID", "F2E011"]
].copy()

fasb_clean = fasb_clean.rename(
    columns={"F2E011": "instructional_expenditure"}
)

fasb_clean["accounting_standard"] = "FASB"

# Combine finance datasets
finance = pd.concat(
    [gasb_clean, fasb_clean],
    ignore_index=True
)

# Convert expenditures to numeric
finance["instructional_expenditure"] = pd.to_numeric(
    finance["instructional_expenditure"],
    errors="coerce"
)

# Treat negative expenditure values as invalid
finance.loc[
    finance["instructional_expenditure"] < 0,
    "instructional_expenditure"
] = float("nan")

# Validate university IDs
assert finance["UNITID"].notna().all()
assert finance["UNITID"].is_unique, (
    "Duplicate UNITIDs found. Check accounting datasets."
)

# Inspect the cleaned data
print("\n=== Finance Summary ===")
print("Shape:", finance.shape)
print("Unique universities:", finance["UNITID"].nunique())

print("\nAccounting Standards:")
print(finance["accounting_standard"].value_counts())

print("\nInstructional Expenditure Summary:")
print(finance["instructional_expenditure"].describe())

print("\nMissing Expenditures:")
print(finance["instructional_expenditure"].isna().sum())

# Save processed data
output = ROOT / "data/processed/ipeds_finance_clean.csv"
output.parent.mkdir(parents=True, exist_ok=True)

finance.to_csv(output, index=False)

print("\nSaved:", output)
