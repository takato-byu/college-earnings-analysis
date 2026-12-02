
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

scorecard = pd.read_csv(
    ROOT / "data/raw/college_earnings_clean.csv"
)

print("=== College Scorecard ===")
print("Shape:", scorecard.shape)

print("\nColumn Names:")
print(scorecard.columns.tolist())

print("\nFirst Five Rows:")
print(scorecard.head())

print("\nUnique Universities:")
for col in ["UNITID", "institution_id", "id"]:
    if col in scorecard.columns:
        print(f"{col}: {scorecard[col].nunique()}")
