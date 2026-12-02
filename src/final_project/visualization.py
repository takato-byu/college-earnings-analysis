
import matplotlib.pyplot as plt
import pandas as pd


def plot_earnings_by_major(df, save_path=None):
    """
    Plot median program-level earnings by major category.

    Parameters
    ----------
    df : pandas.DataFrame
        Data containing major_category and median_earnings_4yr.
    save_path : str or Path, optional
        Path to save the figure.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure.
    """

    summary = (
        df.groupby("major_category")["median_earnings_4yr"]
        .median()
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        summary.index,
        summary.values,
        color="steelblue"
    )

    ax.set_xlabel("Median Program Earnings (USD)")
    ax.set_ylabel("Major Category")
    ax.set_title(
        "Graduate Earnings Four Years After Completion\n"
        "by College Major"
    )

    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, pos: f"${x:,.0f}")
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    return fig


import numpy as np


def plot_institutional_coefficients(model, save_path=None):
    """
    Plot institutional coefficients with 95% confidence intervals.

    Parameters
    ----------
    model : statsmodels regression result
        Fitted regression model.
    save_path : str or Path, optional
        Output image path.

    Returns
    -------
    matplotlib.figure.Figure
        Generated figure.
    """

    variables = {
        "C(institution_type)[T.Public]": (
            "Public vs. Private Nonprofit", 1
        ),
        "admission_rate": (
            "Admission Rate (+10 pp)", 0.1
        ),
        "instructional_expenditure_per_fte": (
            "Instructional Spending (+$1,000/FTE)", 1000
        ),
        "log_total_fte": (
            "University Size (2x FTE)", np.log(2)
        )
    }

    confidence_intervals = model.conf_int()

    rows = []

    for variable, (label, scale) in variables.items():
        coefficient = model.params[variable] * scale
        lower = confidence_intervals.loc[variable, 0] * scale
        upper = confidence_intervals.loc[variable, 1] * scale

        rows.append({
            "Variable": label,
            "Coefficient": coefficient,
            "Lower": lower,
            "Upper": upper
        })

    results = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 6))

    y_positions = np.arange(len(results))

    ax.errorbar(
        results["Coefficient"],
        y_positions,
        xerr=[
            results["Coefficient"] - results["Lower"],
            results["Upper"] - results["Coefficient"]
        ],
        fmt="o",
        color="navy",
        ecolor="steelblue",
        capsize=5,
        markersize=7
    )

    ax.axvline(
        0,
        color="gray",
        linestyle="--",
        linewidth=1
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(results["Variable"])

    ax.invert_yaxis()

    ax.set_xlabel("Estimated Difference in Median Earnings (USD)")
    ax.set_title(
        "Institutional Characteristics and Graduate Earnings\n"
        "95% Confidence Intervals (University-Clustered SE)"
    )

    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, pos: f"${x:,.0f}")
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_model_comparison(comparison, save_path=None):
    """
    Compare model fit and cross-validation performance.

    Parameters
    ----------
    comparison : pandas.DataFrame
        Columns: Model, R_squared, CV_RMSE.
    save_path : str or Path, optional
        Path for saving the figure.

    Returns
    -------
    matplotlib.figure.Figure
    """
    required = {"Model", "R_squared", "CV_RMSE"}
    missing = required - set(comparison.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    models = comparison["Model"]

    axes[0].bar(
        models,
        comparison["R_squared"],
        color="steelblue"
    )
    axes[0].set_title("In-Sample Model Fit")
    axes[0].set_ylabel("R-squared")
    axes[0].set_ylim(0, 0.7)

    axes[1].bar(
        models,
        comparison["CV_RMSE"],
        color="darkorange"
    )
    axes[1].set_title("Out-of-Sample Prediction Error")
    axes[1].set_ylabel("5-Fold Group CV RMSE (USD)")
    axes[1].yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, pos: f"${x:,.0f}")
    )

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Comparison of Graduate Earnings Models",
        fontsize=14
    )

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig
