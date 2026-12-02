
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

files = {
    "GASB (Public)": "f2223_f1a.csv",
    "FASB (Private nonprofit / some public)": "f2223_f2.csv"
}

for name, filename in files.items():

    df = pd.read_csv(
        ROOT / "data/raw" / filename,
        encoding="latin1",
        low_memory=False
    )

    print(f"\n=== {name} ===")
    print("Shape:", df.shape)

    print("\nFirst 30 Columns:")
    print(df.columns[:30].tolist())

    print("\nUnique Universities:")
    print(df["UNITID"].nunique())

    print("\nPossible Instructional Expenditure Columns:")
    keywords = ["INSTR", "EXP", "E0", "F1", "F2"]

    matches = [
        col for col in df.columns
        if any(k in col.upper() for k in keywords)
    ]

    print(matches[:80])

    print("\nFirst Five Rows (Selected Columns):")
    print(df.iloc[:5, :10].to_string(index=False))
