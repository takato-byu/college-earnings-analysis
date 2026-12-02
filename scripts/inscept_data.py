from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Load IPEDS Admissions data
ipeds = pd.read_csv(
    ROOT / "data/raw/adm2023.csv",
    encoding="latin1"
)

print("=== IPEDS Admissions 2023 ===")

# Dataset dimensions
print("Shape:", ipeds.shape)

# Column names
print("\nColumns:")
print(ipeds.columns.tolist())

# First five rows
print("\nFirst five rows:")
print(ipeds.head())

# Check institution identifiers
print("\nUnique institutions:")
print(ipeds["UNITID"].nunique())

# Check missing values
print("\nMissing values:")
print(ipeds.isna().sum().sort_values(ascending=False).head(15))