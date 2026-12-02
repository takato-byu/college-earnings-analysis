
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

enrollment = pd.read_csv(
    ROOT / "data/raw/efia2023.csv",
    encoding="latin1",
    low_memory=False
)

print("=== IPEDS Instructional Activity 2023 ===")
print("Shape:", enrollment.shape)

print("\nColumns:")
print(enrollment.columns.tolist())

print("\nFirst Five Rows:")
print(enrollment.head().to_string(index=False))

print("\nUnique Universities:")
print(enrollment["UNITID"].nunique())

print("\nDuplicate UNITIDs:")
print(enrollment["UNITID"].duplicated().sum())

print("\nMissing Values:")
print(
    enrollment.isna()
    .sum()
    .sort_values(ascending=False)
    .head(15)
)
