
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Load IPEDS Instructional Activity data
df = pd.read_csv(
    ROOT / "data/raw/efia2023.csv",
    low_memory=False
)

# Select relevant variables
cols = [
    "UNITID",
    "FTEUG",
    "FTEGD",
    "FTEDPP",
    "EFTEUG",
    "EFTEGD"
]

enrollment = df[cols].copy()

# Convert to numeric
for col in cols:
    enrollment[col] = pd.to_numeric(
        enrollment[col],
        errors="coerce"
    )

# Negative enrollment values are invalid
fte_cols = [
    "FTEUG", "FTEGD", "FTEDPP",
    "EFTEUG", "EFTEGD"
]

for col in fte_cols:
    enrollment.loc[
        enrollment[col] < 0, col
    ] = float("nan")

# Reported FTE is preferred
enrollment["undergraduate_fte"] = enrollment["FTEUG"]
enrollment["graduate_fte"] = enrollment["FTEGD"]
enrollment["professional_fte"] = enrollment["FTEDPP"]

# Inspect component availability
print("=== FTE Component Availability ===")
print(
    enrollment[
        ["undergraduate_fte",
         "graduate_fte",
         "professional_fte"]
    ].notna().sum()
)

# Calculate total FTE only when the undergraduate
# FTE is available. Missing graduate/professional
# values are temporarily treated as zero.
# This assumption must be validated later.
enrollment["total_fte"] = (
    enrollment[
        ["undergraduate_fte",
         "graduate_fte",
         "professional_fte"]
    ].fillna(0).sum(axis=1)
)

enrollment.loc[
    enrollment["undergraduate_fte"].isna()
    | (enrollment["total_fte"] <= 0),
    "total_fte"
] = float("nan")

# Check results
print("\n=== Enrollment Summary ===")
print("Shape:", enrollment.shape)

print("\nTotal FTE Summary:")
print(enrollment["total_fte"].describe())

print("\nMissing Total FTE:")
print(enrollment["total_fte"].isna().sum())

print("\nUnique Universities:")
print(enrollment["UNITID"].nunique())

assert enrollment["UNITID"].is_unique

# Save cleaned data
output = ROOT / "data/processed/ipeds_enrollment_clean.csv"
output.parent.mkdir(parents=True, exist_ok=True)

enrollment.to_csv(output, index=False)

print("\nSaved:", output)
