
import pandas as pd
import pytest

from final_project import load_data, clean_data


def test_load_data(tmp_path):
    test_file = tmp_path / "sample.csv"

    pd.DataFrame({
        "major": ["Statistics", "Economics"],
        "earnings": [75000, 68000]
    }).to_csv(test_file, index=False)

    result = load_data(test_file)

    assert result.shape == (2, 2)
    assert result["major"].tolist() == [
        "Statistics", "Economics"
    ]


def test_load_data_missing_file(tmp_path):
    missing_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_data(missing_file)


def test_clean_data():
    df = pd.DataFrame({
        "UNITID": [1001, 1002, 1003],
        "median_earnings_4yr": [60000, 70000, 80000],
        "major_category": ["Business", "Engineering", "Math"],
        "institution_type": ["Public", "Public", "Private"],
        "admission_rate": [0.7, None, 0.5],
        "instructional_expenditure_per_fte": [
            10000, 12000, 15000
        ],
        "total_fte": [20000, 15000, 10000]
    })

    result = clean_data(df)

    assert len(result) == 2
    assert result["UNITID"].tolist() == [1001, 1003]
    assert len(df) == 3


def test_clean_data_missing_columns():
    df = pd.DataFrame({
        "UNITID": [1001],
        "median_earnings_4yr": [60000]
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        clean_data(df)
