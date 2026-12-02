# Beyond College Majors: How Institutional Characteristics Relate to Graduate Earnings

## Project Overview

This project investigates how college majors and institutional characteristics are associated with graduates' median earnings four years after program completion.

Using program-level earnings data from the U.S. Department of Education's College Scorecard and institutional data from the Integrated Postsecondary Education Data System (IPEDS), the project examines whether university characteristics provide additional explanatory and predictive value beyond students' fields of study.

The analysis is conducted in Python using a reusable package that supports data loading, cleaning, regression modeling, model comparison, and visualization.

## Research Question

**How are college majors and institutional characteristics associated with graduates' median earnings four years after completion?**

The institutional characteristics considered are:

- Institution type (public or private nonprofit)
- Admission rate
- Instructional expenditure per full-time equivalent (FTE) student
- University size, measured by total FTE enrollment

## Data

The project combines two federal higher education data sources:

1. **College Scorecard:** Program-level median earnings four years after completion, field of study, and institutional identifiers.
2. **IPEDS:** Institutional admissions, finance, and enrollment information.

The integrated dataset contains 2,369 program-level observations. The complete-case regression sample includes 2,277 programs across 106 universities.

The outcome variable, `median_earnings_4yr`, represents the median earnings of graduates within a particular program, rather than the earnings of individual students.

## Methods

Three ordinary least squares (OLS) regression models are estimated:

- **M1:** College major categories
- **M2:** College major categories and institution type
- **M3:** College major categories, institution type, admission rate, instructional expenditure per FTE, and log-transformed total FTE enrollment

Standard errors are clustered at the university level to account for dependence among programs within the same institution.

Predictive performance is evaluated using five-fold cross-validation with universities assigned to separate folds, preventing programs from the same university from appearing in both training and validation sets.

A sensitivity analysis excludes universities above the 99th percentile of instructional expenditure per FTE.

## Key Results

| Model | R² | Mean CV RMSE |
|---|---:|---:|
| M1 | 0.4639 | $16,525.44 |
| M2 | 0.4722 | $16,444.02 |
| M3 | 0.5553 | $15,548.27 |

The full model achieved the highest in-sample R² and the lowest average cross-validation RMSE.

Relative to M1, M3 reduced average cross-validation RMSE by approximately 5.9%.

In the full model, instructional expenditure per FTE was positively associated with graduate earnings, while admission rate was negatively associated with earnings, conditional on the other included predictors.

The sensitivity analysis retained the positive instructional expenditure association after excluding two high-expenditure universities, although the coefficient magnitude increased substantially.

These findings describe associations and should not be interpreted as causal effects.

## Visualizations

The project generates three main figures:

- `figures/earnings_by_major.png`: Program-level median earnings by major category.
- `figures/institutional_coefficients.png`: Institutional regression coefficients with 95% confidence intervals.
- `figures/model_comparison.png`: Comparison of model fit and cross-validation performance.

## Installation

The project uses Python and the `uv` package manager.

Clone the repository and navigate to the project directory:

```bash
git clone <REPOSITORY_URL>
cd final-project
```

Install dependencies:

```bash
uv sync
```

## Running the Analysis

The following commands assume that the required processed dataset is available at `data/processed/final_earnings_dataset_provisional.csv`.

Fit and compare the regression models:

```bash
uv run python scripts/run_models.py
```

Run university-grouped cross-validation:

```bash
uv run python scripts/cross_validate_models.py
```

Run the sensitivity analysis:

```bash
uv run python scripts/sensitivity_analysis.py
```

Generate visualizations:

```bash
uv run python scripts/plot_earnings.py
uv run python scripts/plot_coefficients.py
uv run python scripts/plot_model_comparison.py
```

## Testing

Run the automated test suite:

```bash
uv run pytest -v
```

The current test suite contains 11 tests covering data loading, cleaning, regression modeling, model comparison, and visualization.

## Limitations

This study uses observational, program-level data and does not establish causal relationships.

Program-level earnings may reflect differences in student composition, geography, labor markets, and other factors not included in the models.

The analysis is also restricted to institutions and programs with the necessary earnings and institutional information. Consequently, the findings may not generalize to all U.S. colleges and universities.

## Data Sources

- U.S. Department of Education — College Scorecard
- National Center for Education Statistics — Integrated Postsecondary Education Data System (IPEDS)

## Author

Takato Migita

Brigham Young University