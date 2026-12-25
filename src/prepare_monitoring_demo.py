"""Build synthetic chronological score batches for the monitoring demonstration."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluate import CATEGORICAL, DATE, FEATURES, NUMERIC, TARGET


def build(input_path: Path, reference_year: int, current_year: int, reference_output: Path, current_output: Path) -> None:
    frame = pd.read_csv(input_path, parse_dates=[DATE])
    required = set(FEATURES + [TARGET, DATE])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Synthetic input is missing required columns: {', '.join(missing)}")
    train = frame[frame[DATE].dt.year < reference_year]
    reference = frame[frame[DATE].dt.year == reference_year].copy()
    current = frame[frame[DATE].dt.year == current_year].copy()
    if train.empty or reference.empty or current.empty:
        raise ValueError("Training, reference, and current year partitions must all contain rows")

    preprocessing = ColumnTransformer(
        [
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
            (
                "categorical",
                Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]),
                CATEGORICAL,
            ),
        ]
    )
    model = Pipeline(
        [("preprocess", preprocessing), ("model", LogisticRegression(max_iter=1_000, random_state=42))]
    )
    model.fit(train[FEATURES], train[TARGET])
    for batch, output in ((reference, reference_output), (current, current_output)):
        batch["predicted_probability"] = model.predict_proba(batch[FEATURES])[:, 1]
        output.parent.mkdir(parents=True, exist_ok=True)
        batch.to_csv(output, index=False)
    print(f"Trained on synthetic years before {reference_year}: {len(train):,} rows")
    print(f"Wrote synthetic reference {reference_year}: {len(reference):,} rows to {reference_output}")
    print(f"Wrote synthetic current {current_year}: {len(current):,} rows to {current_output}")
    print("All records and outcomes are fictional; this is a monitoring mechanics demo.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/generated/renewals.csv"))
    parser.add_argument("--reference-year", type=int, default=2023)
    parser.add_argument("--current-year", type=int, default=2024)
    parser.add_argument("--reference-output", type=Path, default=Path("data/generated/monitor-reference.csv"))
    parser.add_argument("--current-output", type=Path, default=Path("data/generated/monitor-current.csv"))
    args = parser.parse_args()
    if args.reference_year >= args.current_year:
        parser.error("--reference-year must be earlier than --current-year")
    build(args.input, args.reference_year, args.current_year, args.reference_output, args.current_output)


if __name__ == "__main__":
    main()
