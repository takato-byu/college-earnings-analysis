
from pathlib import Path
import pandas as pd


def load_data(file_path):
    """
    Load a CSV dataset into a pandas DataFrame.

    Parameters
    ----------
    file_path : str or Path
        Path to the CSV file.

    Returns
    -------
    pandas.DataFrame
        Loaded dataset.
    """
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    return pd.read_csv(file_path)


def clean_data(df):
    """
    Prepare the merged college earnings dataset
    for regression analysis.

    Parameters
    ----------
    df : pandas.DataFrame
        Merged program-level dataset.

    Returns
    -------
    pandas.DataFrame
        Complete-case analysis dataset.
    """
    required_columns = [
        "UNITID",
        "median_earnings_4yr",
        "major_category",
        "institution_type",
        "admission_rate",
        "instructional_expenditure_per_fte",
        "total_fte"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    cleaned = df.dropna(
        subset=required_columns
    ).copy()

    return cleaned
