
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from final_project.visualization import plot_earnings_by_major


def test_plot_earnings_by_major(tmp_path):
    df = pd.DataFrame({
        "major_category": [
            "Engineering",
            "Engineering",
            "Business",
            "Business"
        ],
        "median_earnings_4yr": [
            90000,
            100000,
            60000,
            70000
        ]
    })

    save_path = tmp_path / "test_figure.png"

    fig = plot_earnings_by_major(
        df,
        save_path=save_path
    )

    assert save_path.exists()
    assert len(fig.axes[0].patches) == 2

    plt.close(fig)


import numpy as np
import pandas as pd

from final_project.visualization import (
    plot_institutional_coefficients,
    plot_model_comparison
)


def test_plot_model_comparison(tmp_path):
    comparison = pd.DataFrame({
        "Model": ["M1", "M2", "M3"],
        "R_squared": [0.46, 0.47, 0.56],
        "CV_RMSE": [16500, 16400, 15500]
    })

    save_path = tmp_path / "model_comparison.png"

    fig = plot_model_comparison(
        comparison,
        save_path=save_path
    )

    assert save_path.exists()
    assert len(fig.axes) == 2

    plt.close(fig)


def test_plot_institutional_coefficients(tmp_path):
    from final_project import fit_earnings_model

    rng = np.random.default_rng(42)
    n = 60

    df = pd.DataFrame({
        "UNITID": np.repeat(np.arange(12), 5),
        "median_earnings_4yr": rng.normal(65000, 10000, n),
        "major_category": np.tile(
            ["Business", "Engineering", "Health", "Math", "Other"],
            12
        ),
        "institution_type": np.repeat(
            ["Public", "Private nonprofit"], 30
        ),
        "admission_rate": rng.uniform(0.2, 0.95, n),
        "instructional_expenditure_per_fte":
            rng.uniform(5000, 30000, n),
        "total_fte": rng.integers(1000, 30000, n)
    })

    df["log_total_fte"] = np.log(df["total_fte"])

    formula = (
        "median_earnings_4yr ~ "
        "C(major_category) + C(institution_type) "
        "+ admission_rate "
        "+ instructional_expenditure_per_fte "
        "+ log_total_fte"
    )

    model = fit_earnings_model(df, formula, cluster=True)

    save_path = tmp_path / "coefficients.png"

    fig = plot_institutional_coefficients(
        model,
        save_path=save_path
    )

    assert save_path.exists()
    assert len(fig.axes) == 1

    plt.close(fig)
