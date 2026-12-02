
from pathlib import Path

import matplotlib.pyplot as plt

from final_project import (
    load_data,
    clean_data,
    plot_earnings_by_major
)


# Load data
df = load_data(
    "data/processed/final_earnings_dataset_provisional.csv"
)

df = clean_data(df)

# Create output directory
output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)

# Generate figure
fig = plot_earnings_by_major(
    df,
    save_path=output_dir / "earnings_by_major.png"
)

plt.show()

print("Figure saved to figures/earnings_by_major.png")

