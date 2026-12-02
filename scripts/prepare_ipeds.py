
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Load IPEDS Admissions data
ipeds = pd.read_csv(
    ROOT / "data/raw/adm2023.csv",
    encoding="latin1"
)

# Select relevant columns
cols = [
    "UNITID",
    "APPLCN",
    "ADMSSN",
    "ENRLT",
    "SATVR50",
    "SATMT50"
]

ipeds_clean = ipeds[cols].copy()

# Convert values to numeric
for col in cols:
    ipeds_clean[col] = pd.to_numeric(
        ipeds_clean[col],
        errors="coerce"
    )

# Calculate admission rate
ipeds_clean["admission_rate"] = (
    ipeds_clean["ADMSSN"] / ipeds_clean["APPLCN"]
)

# Invalid denominators and rates
ipeds_clean.loc[
    (ipeds_clean["APPLCN"] <= 0)
    | ~ipeds_clean["admission_rate"].between(0, 1),
    "admission_rate"
] = float("nan")

# Inspect results
print("=== IPEDS Admissions Cleaned ===")
print("Shape:", ipeds_clean.shape)

print("\nAdmission Rate Summary:")
print(ipeds_clean["admission_rate"].describe())

print("\nMissing Admission Rates:")
print(ipeds_clean["admission_rate"].isna().sum())

# Save cleaned data
output = ROOT / "data/processed/ipeds_admissions_clean.csv"
output.parent.mkdir(parents=True, exist_ok=True)

ipeds_clean.to_csv(output, index=False)

print("\nSaved:", output)
