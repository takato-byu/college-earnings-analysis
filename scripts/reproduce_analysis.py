
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_INPUTS = [
    "data/raw/college_earnings_clean.csv",
    "data/raw/adm2023.csv",
    "data/raw/f2223_f1a.csv",
    "data/raw/f2223_f2.csv",
    "data/raw/efia2023.csv",
]

STEPS = [
    "prepare_ipeds.py",
    "prepare_finance.py",
    "prepare_enrollment.py",
    "merge_ipeds.py",
    "merge_finance_enrollment.py",
    "merge_final_data.py",
    "validate_final_data.py",
    "run_models.py",
    "cross_validate_models.py",
    "sensitivity_analysis.py",
    "plot_earnings.py",
    "plot_coefficients.py",
    "plot_model_comparison.py",
]


def main():
    print("=== Checking Required Input Files ===", flush=True)

    missing = [
        name for name in REQUIRED_INPUTS
        if not (ROOT / name).is_file()
    ]

    if missing:
        print("Missing required input files:", flush=True)
        for name in missing:
            print(f"  - {name}", flush=True)
        sys.exit(1)

    print("All required input files found.", flush=True)

    for step in STEPS:
        print(f"\n=== Running {step} ===", flush=True)

        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / step)],
            cwd=ROOT,
            check=True
        )

    print("\n=== Reproduction Complete ===", flush=True)


if __name__ == "__main__":
    main()
