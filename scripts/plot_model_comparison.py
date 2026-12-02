
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from final_project import plot_model_comparison


comparison = pd.DataFrame({
    "Model": ["M1", "M2", "M3"],
    "R_squared": [0.4639, 0.4722, 0.5553],
    "CV_RMSE": [16525.44, 16444.02, 15548.27]
})

output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)

fig = plot_model_comparison(
    comparison,
    save_path=output_dir / "model_comparison.png"
)

plt.show()

print("Figure saved to figures/model_comparison.png")
