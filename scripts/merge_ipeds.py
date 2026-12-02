
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# 1. Load datasets
scorecard = pd.read_csv(
    ROOT / "data/raw/college_earnings_clean.csv"
)

ipeds = pd.read_csv(
    ROOT / "data/processed/ipeds_admissions_clean.csv"
)

# 2. Standardize institution identifiers
scorecard = scorecard.rename(columns={"unitid": "UNITID"})

scorecard["UNITID"] = pd.to_numeric(
    scorecard["UNITID"], errors="coerce"
)
ipeds["UNITID"] = pd.to_numeric(
    ipeds["UNITID"], errors="coerce"
)

# 3. Keep relevant IPEDS variables
ipeds = ipeds[
    ["UNITID", "admission_rate", "SATVR50", "SATMT50"]
].copy()

# 4. Validate institution identifiers
assert scorecard["UNITID"].notna().all()
assert ipeds["UNITID"].notna().all()
assert ipeds["UNITID"].is_unique

# 5. Merge datasets
merged = scorecard.merge(
    ipeds,
    on="UNITID",
    how="left",
    validate="many_to_one",
    indicator=True
)

# 6. Evaluate merge results
print("=== Merge Results ===")
print("Original programs:", len(scorecard))
print("Original universities:", scorecard["UNITID"].nunique())

print("\nMerge Status:")
print(merged["_merge"].value_counts())

matched = merged["_merge"] == "both"

print("\nMatched universities:",
      merged.loc[matched, "UNITID"].nunique())

print("Matched programs:", matched.sum())

print("\nAdmission Rate Missing:",
      merged["admission_rate"].isna().sum())

# 7. Remove merge indicator
merged = merged.drop(columns="_merge")

# 8. Save new enriched dataset
output = ROOT / "data/processed/college_earnings_ipeds_enriched.csv"

output.parent.mkdir(parents=True, exist_ok=True)
merged.to_csv(output, index=False)

print("\nSaved:", output)
print("Final Shape:", merged.shape)


# Identify unmatched universities
unmatched = scorecard.loc[
    ~scorecard["UNITID"].isin(ipeds["UNITID"]),
    ["UNITID", "university", "institution_type"]
].drop_duplicates()

print("\n=== Unmatched Universities ===")
print(unmatched.to_string(index=False))

print("\nUnmatched by Institution Type:")
print(unmatched["institution_type"].value_counts())


# University-level match rate by institution type
universities = scorecard[
    ["UNITID", "university", "institution_type"]
].drop_duplicates(subset="UNITID")

universities["matched"] = universities["UNITID"].isin(
    ipeds["UNITID"]
)

summary = (
    universities.groupby("institution_type")
    .agg(
        total_universities=("UNITID", "count"),
        matched_universities=("matched", "sum")
    )
)

summary["match_rate"] = (
    summary["matched_universities"]
    / summary["total_universities"]
    * 100
)

print("\n=== Match Rate by Institution Type ===")
print(summary.round(2))

