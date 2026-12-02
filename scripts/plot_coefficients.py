
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from final_project import (
    load_data,
    clean_data,
    fit_earnings_model,
    plot_institutional_coefficients
)


df = load_data(
    "data/processed/final_earnings_dataset_provisional.csv"
)

df = clean_data(df).copy()
df["log_total_fte"] = np.log(df["total_fte"])

formula = (
    "median_earnings_4yr ~ "
    "C(major_category) "
    "+ C(institution_type) "
    "+ admission_rate "
    "+ instructional_expenditure_per_fte "
    "+ log_total_fte"
)

model = fit_earnings_model(
    df,
    formula,
    cluster=True
)

output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)

fig = plot_institutional_coefficients(
    model,
    save_path=output_dir / "institutional_coefficients.png"
)

plt.show()

print("Figure saved to figures/institutional_coefficients.png")
