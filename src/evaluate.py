"""Train and evaluate simple renewal-risk models with a chronological holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "not_renewed"
DATE = "renewal_date"
NUMERIC = [
    "tenure_years",
    "premium_change_pct",
    "claims_last_year",
    "service_contacts",
    "missed_payments",
]
CATEGORICAL = ["product_tier", "region"]
FEATURES = NUMERIC + CATEGORICAL


def top_capacity_metrics(y_true: pd.Series, scores, capacity: float = 0.10) -> dict[str, float]:
    """Report targeting metrics at a fixed review capacity (not intervention lift)."""
    count = max(1, int(len(y_true) * capacity))
    ranked = pd.Series(scores, index=y_true.index).nlargest(count).index
    selected = y_true.loc[ranked]
    positives = int(y_true.sum())
    return {
        "capacity_fraction": capacity,
        "selected_count": count,
        "precision_at_capacity": float(selected.mean()),
        "recall_at_capacity": float(selected.sum() / positives) if positives else 0.0,
    }


def evaluate(input_path: Path, output_path: Path, test_year: int = 2024) -> dict:
    frame = pd.read_csv(input_path, parse_dates=[DATE])
    required = set(FEATURES + [TARGET, DATE])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Input is missing required columns: {', '.join(missing)}")
    if frame[TARGET].isna().any() or not set(frame[TARGET].unique()).issubset({0, 1}):
        raise ValueError(f"{TARGET} must contain only non-null 0/1 values")

    train = frame[frame[DATE].dt.year < test_year].copy()
    test = frame[frame[DATE].dt.year == test_year].copy()
    if train.empty or test.empty:
        raise ValueError(f"Need rows before {test_year} and rows in {test_year} for a time split")
    if train[TARGET].nunique() < 2 or test[TARGET].nunique() < 2:
        raise ValueError("Both train and test splits must contain both outcome classes")

    y_train, y_test = train[TARGET], test[TARGET]
    numeric_transform = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical_transform = Pipeline(
        [("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]
    )
    preprocessing = ColumnTransformer(
        [("numeric", numeric_transform, NUMERIC), ("categorical", categorical_transform, CATEGORICAL)]
    )

    models = {
        "prevalence_baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": Pipeline(
            [
                ("preprocess", preprocessing),
                ("model", LogisticRegression(max_iter=1_000, random_state=42)),
            ]
        ),
    }
    X_train, X_test = train[FEATURES], test[FEATURES]
    results = {
        "project_notice": "Synthetic demonstration only; metrics are not evidence of real-world performance or intervention impact.",
        "target": TARGET,
        "time_split": {
            "train_before_year": test_year,
            "test_year": test_year,
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
        },
        "test_prevalence": float(y_test.mean()),
        "models": {},
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        results["models"][name] = {
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "average_precision": float(average_precision_score(y_test, probabilities)),
            "brier_score": float(brier_score_loss(y_test, probabilities)),
            "top_10_percent": top_capacity_metrics(y_test, probabilities),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/generated/renewals.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/generated/evaluation.json"))
    parser.add_argument("--test-year", type=int, default=2024)
    args = parser.parse_args()
    results = evaluate(args.input, args.output, test_year=args.test_year)
    print(f"Wrote synthetic demonstration metrics to {args.output}")
    for model_name, metrics in results["models"].items():
        print(f"{model_name}: ROC AUC={metrics['roc_auc']:.3f}; average precision={metrics['average_precision']:.3f}")
    print("These metrics do not establish real-world performance or intervention impact.")


if __name__ == "__main__":
    main()
