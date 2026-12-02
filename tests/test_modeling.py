
import pandas as pd
import pytest

from final_project import fit_earnings_model, compare_models


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "UNITID": [1, 1, 2, 2, 3, 3, 4, 4],
        "major_category": [
            "Business", "Engineering",
            "Business", "Engineering",
            "Business", "Engineering",
            "Business", "Engineering"
        ],
        "median_earnings_4yr": [
            60000, 90000,
            65000, 95000,
            62000, 92000,
            68000, 98000
        ]
    })


def test_fit_earnings_model(sample_data):
    model = fit_earnings_model(
        sample_data,
        "median_earnings_4yr ~ C(major_category)",
        cluster=False
    )

    assert model.nobs == 8
    assert 0 <= model.rsquared <= 1


def test_fit_clustered_model(sample_data):
    model = fit_earnings_model(
        sample_data,
        "median_earnings_4yr ~ C(major_category)",
        cluster=True
    )

    assert model.nobs == 8
    assert model.cov_type == "cluster"


def test_missing_cluster_id(sample_data):
    df = sample_data.drop(columns="UNITID")

    with pytest.raises(ValueError, match="UNITID"):
        fit_earnings_model(
            df,
            "median_earnings_4yr ~ C(major_category)",
            cluster=True
        )


def test_compare_models(sample_data):
    model1 = fit_earnings_model(
        sample_data,
        "median_earnings_4yr ~ 1",
        cluster=False
    )

    model2 = fit_earnings_model(
        sample_data,
        "median_earnings_4yr ~ C(major_category)",
        cluster=False
    )

    comparison = compare_models({
        "M1": model1,
        "M2": model2
    })

    assert comparison.shape == (2, 6)
    assert comparison.loc["M2", "R_squared"] >= comparison.loc["M1", "R_squared"]
    assert comparison.loc["M1", "N"] == 8
