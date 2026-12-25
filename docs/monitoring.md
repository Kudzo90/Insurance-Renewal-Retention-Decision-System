# Monitoring workflow

## What it checks

`src/monitor.py` compares a reference batch with a later current batch and writes a JSON summary. It reports row counts, schema differences, per-feature missingness changes, reference-binned numerical/categorical population stability index (PSI), score-distribution change, and target prevalence change. When the current batch contains both a binary target and prediction score, it also reports ROC AUC, average precision, and Brier score.

The project uses review bands of PSI below 0.10 (low change), 0.10–0.25 (review), and at least 0.25 (large change). These are local demonstration heuristics, not universal thresholds. A real service should set thresholds from historical variation, sample size, data contracts, and business context, then assign an owner and investigation action to each alert.

## Synthetic time-based demo

The demo trains a logistic model on synthetic rows before 2023, scores 2023 as the reference batch, and scores 2024 as the current batch:

```bash
python3 -m src.generate_data --output data/generated/renewals.csv
python3 -m src.prepare_monitoring_demo --input data/generated/renewals.csv
python3 -m src.monitor \
  --reference data/generated/monitor-reference.csv \
  --current data/generated/monitor-current.csv \
  --target not_renewed \
  --score predicted_probability \
  --output reports/generated/monitoring.json
```

In the current seeded run, score PSI is 0.004 (low change), synthetic lapse prevalence is 13.7% in 2023 and 14.8% in 2024, and 2024 ROC AUC is 0.606. Those values only demonstrate the report mechanics. The generator has an authored outcome formula and does not represent measured market behavior or real drift.

## Interpretation

- Feature or score drift is a prompt to investigate, not proof that model quality has worsened.
- Outcome prevalence and predictive metrics can be reported only after labels arrive and the outcome window is complete.
- Do not automatically retrain when PSI changes. First check schema changes, data pipelines, product/process changes, label maturity, and metric uncertainty.
- The `eudirectlapse` snapshot cannot support this temporal monitoring comparison because it has no documented dates or repeated periods.
- No customer action or causal intervention impact is inferred from these reports.
