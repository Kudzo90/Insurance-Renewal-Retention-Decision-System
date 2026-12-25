"""Fit and save the reference logistic model for local batch-scoring demos."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluate_eudirectlapse import EXCLUDED_FEATURES, TARGET


def train(input_path: Path, artifact_path: Path, seed: int = 42) -> dict:
    frame = pd.read_csv(input_path)
    if TARGET not in frame:
        raise ValueError(f"Input must contain {TARGET!r}")
    frame = frame.dropna(subset=[TARGET])
    y = pd.to_numeric(frame.pop(TARGET), errors="coerce")
    if y.isna().any() or y.nunique() != 2 or not set(y.unique()).issubset({0, 1}):
        raise ValueError(f"{TARGET} must contain both binary classes encoded as 0/1")

    X = frame.drop(columns=[column for column in EXCLUDED_FEATURES if column in frame.columns])
    if X.empty:
        raise ValueError("No model features remain after the documented exclusions")
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [column for column in X.columns if column not in categorical]
    transforms = []
    if numeric:
        transforms.append(
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric)
        )
    if categorical:
        transforms.append(
            (
                "categorical",
                Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]),
                categorical,
            )
        )
    model = Pipeline(
        [
            ("preprocess", ColumnTransformer(transforms)),
            ("model", LogisticRegression(max_iter=1_000, random_state=seed)),
        ]
    )
    model.fit(X, y.astype(int))
    metadata = {
        "model_name": "eudirectlapse-logistic-reference",
        "model_version": "1.0.0-demo",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_rows": int(len(X)),
        "target": TARGET,
        "features": X.columns.tolist(),
        "excluded_features": sorted(EXCLUDED_FEATURES.intersection(frame.columns)),
        "training_data": "CASdatasets::eudirectlapse public one-year snapshot",
        "limitations": [
            "Portfolio demonstration only; not approved for customer decisions.",
            "No documented calendar dates or field-level capture timestamps.",
            "Model estimates lapse risk, not causal retention treatment effect.",
        ],
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, artifact_path)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/eudirectlapse.csv"))
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/generated/eudirectlapse-logistic.joblib"))
    args = parser.parse_args()
    metadata = train(args.input, args.artifact)
    print(json.dumps({"artifact": str(args.artifact), **metadata}, indent=2))


if __name__ == "__main__":
    main()
