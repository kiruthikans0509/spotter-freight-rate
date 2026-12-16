# Freight Rate Prediction Challenge

See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions.

## Environment

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The supplied CSVs live in `data/`.

## Data quality EDA

```bash
python -m src.eda
```

This creates figures under `reports/figures/` and prints quality counts and feature-only train/validation analysis. See `docs/data_quality.md` for cleaning decisions. The cleaner in `src/cleaning.py` must be fitted on train rows only; it does not alter targets.

## Diagnostic analysis

```bash
python -m src.quote_signal_analysis
```

This diagnostic uses only `data/train_test.csv` labels and reads validation features only. It runs the requested small time-honest Ridge comparisons, writes quote-signal figures, and creates no final model or predictions. Validation regime signs are speculative.

## Assessment submission

1. Train and validate using a chronological split of `data/train_test.csv`.
2. Predict every row in `data/validation.csv` and fill `data/validation_predictions_template.csv` as `validation_predictions.csv`.
3. Predict the fixed December inputs in `data/december_chart_inputs.csv`.
4. Run the provided scorer:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer validates both files and creates `scorer_results/candidate_december.png`. `score.py` is the provided, unchanged scorer.
