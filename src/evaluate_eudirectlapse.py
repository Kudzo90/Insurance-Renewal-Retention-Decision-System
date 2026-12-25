"""Evaluate lapse risk on eudirectlapse using a stratified random holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "lapse"
# Keep direct policyholder characteristics out of the benchmark model; they can be
# inspected separately during the data card and appropriate group-level audit.
EXCLUDED_FEATURES = {"polholder_age", "polholder_gender", "polholder_job", "vehicl_region"}


def bootstrap_intervals(y_true: pd.Series, probabilities: np.ndarray, seed: int, replicates: int = 1_000) -> dict:
    """Stratified row-bootstrap intervals, conditional on this fitted model and holdout."""
    values = y_true.to_numpy(dtype=int)
    positive = np.flatnonzero(values == 1)
    negative = np.flatnonzero(values == 0)
    rng = np.random.default_rng(seed)
    samples = {key: [] for key in ("roc_auc", "average_precision", "brier_score", "top_10_lift")}
    for _ in range(replicates):
        indices = np.concatenate(
            [rng.choice(negative, size=len(negative), replace=True), rng.choice(positive, size=len(positive), replace=True)]
        )
        sampled_y = values[indices]
        sampled_scores = probabilities[indices]
        count = max(1, int(len(indices) * 0.10))
        selected = np.argpartition(sampled_scores, -count)[-count:]
        rate = float(sampled_y[selected].mean())
        samples["roc_auc"].append(roc_auc_score(sampled_y, sampled_scores))
        samples["average_precision"].append(average_precision_score(sampled_y, sampled_scores))
        samples["brier_score"].append(brier_score_loss(sampled_y, sampled_scores))
        samples["top_10_lift"].append(1.0 if np.ptp(sampled_scores) == 0 else rate / sampled_y.mean())
    return {
        key: {"lower_2_5_pct": float(np.quantile(vals, 0.025)), "upper_97_5_pct": float(np.quantile(vals, 0.975))}
        for key, vals in samples.items()
    }


def evaluate(
    input_path: Path,
    output_path: Path,
    test_size: float = 0.25,
    seed: int = 42,
    predictions_output: Path | None = None,
) -> dict:
    frame = pd.read_csv(input_path)
    if TARGET not in frame:
        raise ValueError(f"Input must contain the {TARGET!r} target column")
    frame = frame.dropna(subset=[TARGET]).copy()
    y = frame.pop(TARGET)
    if y.dtype == "object":
        normalized = y.astype(str).str.strip().str.lower()
        mapping = {"0": 0, "1": 1, "false": 0, "true": 1, "no": 0, "yes": 1}
        y = normalized.map(mapping)
    if y.isna().any() or not set(pd.Series(y).unique()).issubset({0, 1}):
        raise ValueError("lapse must be encoded as binary 0/1 (or an equivalent true/false or yes/no value)")
    y = y.astype(int)
    if y.nunique() != 2:
        raise ValueError("lapse must contain both outcome classes")

    base_features = frame.drop(columns=[col for col in EXCLUDED_FEATURES if col in frame.columns]).copy()
    features = base_features.copy()
    # Express renewal pricing in comparable ratios as well as raw amounts.
    # These are usable only for the quote-time use case described in feature_policy.md.
    if {"prem_final", "prem_last"}.issubset(features.columns):
        denom = features["prem_last"].replace(0, float("nan"))
        features["premium_change_pct"] = (features["prem_final"] / denom) - 1
    if {"prem_final", "prem_market"}.issubset(features.columns):
        denom = features["prem_market"].replace(0, float("nan"))
        features["premium_vs_market_pct"] = (features["prem_final"] / denom) - 1
    if {"prem_final", "prem_pure"}.issubset(features.columns):
        denom = features["prem_pure"].replace(0, float("nan"))
        features["premium_vs_pure_pct"] = (features["prem_final"] / denom) - 1
    categorical = features.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [column for column in features.columns if column not in categorical]
    if not numeric and not categorical:
        raise ValueError("No usable feature columns were found")

    X_train, X_test, y_train, y_test = train_test_split(
        features, y, test_size=test_size, random_state=seed, stratify=y
    )
    transforms = []
    if numeric:
        transforms.append(
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric)
        )
    if categorical:
        transforms.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    preprocess = ColumnTransformer(transforms)
    base_categorical = base_features.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    base_numeric = [column for column in base_features.columns if column not in base_categorical]
    base_transforms = []
    if base_numeric:
        base_transforms.append(
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), base_numeric)
        )
    if base_categorical:
        base_transforms.append(
            (
                "categorical",
                Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]),
                base_categorical,
            )
        )
    base_preprocess = ColumnTransformer(base_transforms)
    logistic_search = GridSearchCV(
        Pipeline([("preprocess", clone(preprocess)), ("model", LogisticRegression(max_iter=1_000, random_state=seed))]),
        {"model__C": [0.03, 0.3, 3.0, 10.0]},
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        n_jobs=2,
    )
    forest_search = GridSearchCV(
        Pipeline(
            [
                ("preprocess", clone(preprocess)),
                ("model", RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)),
            ]
        ),
        {
            "model__max_depth": [6, 10],
            "model__min_samples_leaf": [20, 50],
            "model__max_features": ["sqrt"],
        },
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        n_jobs=2,
    )
    searches = {"logistic_regression_tuned": logistic_search, "random_forest_tuned": forest_search}

    results = {
        "dataset": "CASdatasets::eudirectlapse",
        "source_note": "One-year renewal-quote snapshot; calendar year is unknown and no temporal holdout is possible.",
        "split": {"method": "stratified_random", "test_fraction": test_size, "seed": seed},
        "rows": int(len(frame)),
        "excluded_features": sorted(EXCLUDED_FEATURES.intersection(frame.columns)),
        "target": TARGET,
        "test_prevalence": float(y_test.mean()),
        "feature_engineering": [
            "premium_change_pct=(prem_final/prem_last)-1",
            "premium_vs_market_pct=(prem_final/prem_market)-1",
            "premium_vs_pure_pct=(prem_final/prem_pure)-1",
        ],
        "tuning": {"method": "5-fold stratified CV on training split only", "selection_metric": "average_precision"},
        "uncertainty_method": "1,000 stratified bootstrap resamples of the fixed holdout; intervals are conditional on each fitted model and split.",
        "models": {},
        "interpretation_limit": "Predictive performance only; no causal intervention effect can be inferred.",
    }
    baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
    models = {
        "prevalence_baseline": baseline,
        "logistic_regression_reference": Pipeline(
            [("preprocess", base_preprocess), ("model", LogisticRegression(max_iter=1_000, random_state=seed))]
        ),
        "random_forest_reference": Pipeline(
            [
                ("preprocess", clone(base_preprocess)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=8,
                        min_samples_leaf=30,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    for name in list(models)[1:]:
        models[name].fit(base_features.loc[X_train.index], y_train)
    for name, search in searches.items():
        search.fit(X_train, y_train)
        models[name] = search.best_estimator_
        results.setdefault("selected_parameters", {})[name] = search.best_params_
        results.setdefault("training_cv_average_precision", {})[name] = float(search.best_score_)
        results.setdefault("training_cv_average_precision_std", {})[name] = float(
            search.cv_results_["std_test_score"][search.best_index_]
        )

    prediction_rows = pd.DataFrame({"lapse": y_test.to_numpy()}, index=y_test.index)
    for name, model in models.items():
        probabilities = model.predict_proba(X_test)[:, 1]
        prediction_rows[name] = probabilities
        intervals = results.setdefault("bootstrap_95_percent_intervals", {})
        intervals[name] = bootstrap_intervals(y_test, probabilities, seed=seed + len(intervals))
        capacity_count = max(1, int(len(y_test) * 0.10))
        if name == "prevalence_baseline":
            # Constant scores cannot rank cases. Report the expected result of
            # random selection at this capacity instead of arbitrary row order.
            selected_lapse_rate = float(y_test.mean())
            selected_recall = float(capacity_count / len(y_test))
        else:
            selected_index = pd.Series(probabilities, index=y_test.index).nlargest(capacity_count).index
            selected_lapse_rate = float(y_test.loc[selected_index].mean())
            selected_recall = float(y_test.loc[selected_index].sum() / y_test.sum())
        results["models"][name] = {
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "average_precision": float(average_precision_score(y_test, probabilities)),
            "brier_score": float(brier_score_loss(y_test, probabilities)),
            "top_10_percent": {
                "selected_count": capacity_count,
                "lapse_rate": selected_lapse_rate,
                "recall": selected_recall,
                "lift_over_prevalence": float(selected_lapse_rate / y_test.mean()),
            },
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if predictions_output is not None:
        predictions_output.parent.mkdir(parents=True, exist_ok=True)
        prediction_rows.rename_axis("source_row_index").reset_index().to_csv(predictions_output, index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/eudirectlapse.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/generated/eudirectlapse-evaluation.json"))
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("reports/generated/eudirectlapse-holdout-predictions.csv"),
        help="Local row-level labels and holdout scores for decision analysis; ignored by Git.",
    )
    args = parser.parse_args()
    result = evaluate(args.input, args.output, predictions_output=args.predictions_output)
    print(f"Wrote random-holdout benchmark to {args.output}")
    for name, metrics in result["models"].items():
        print(f"{name}: ROC AUC={metrics['roc_auc']:.3f}; average precision={metrics['average_precision']:.3f}")
    print("This is not future-period validation or evidence of intervention impact.")


if __name__ == "__main__":
    main()
