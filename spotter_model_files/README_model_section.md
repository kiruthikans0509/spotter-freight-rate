## Modeling pipeline

```bash
pip install -r requirements.txt
python -m src.validate     # forward-in-time CV and model comparison (about 3 min), writes outputs/cv_*.csv
python -m src.predict      # fits final model, writes validation_predictions.csv and outputs/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv
```

Data files go in `data/` as `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`.
Results and decisions: `docs/modeling_results.md`.
