# Freight Rate Prediction Challenge

See `freight-rate-ml-assessment-1-.pdf` for the assessment instructions.

## Environment

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The supplied CSVs currently live at the repository root. `src.eda` also supports the documented `data/` layout.

## Data quality EDA

```bash
python -m src.eda
```

This creates figures under `reports/figures/` and prints quality counts and feature-only train/validation analysis. See `docs/data_quality.md` for cleaning decisions. The cleaner in `src/cleaning.py` must be fitted on train rows only; it does not alter targets.

## Assessment submission

1. Train and validate using a chronological split of `train_test.csv`.
2. Predict every row in `validation.csv` and fill `validation_predictions_template.csv` as `validation_predictions.csv`.
3. Predict the fixed December inputs in `december_chart_inputs.csv`.
4. Run the provided scorer:

```bash
python score.py --predictions validation_predictions.csv --december-predictions december_chart_inputs.csv
```

The scorer validates both files and creates `scorer_results/candidate_december.png`. `score.py` is the provided, unchanged scorer.
