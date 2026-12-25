"""Score a feature-only CSV with a locally saved eudirectlapse demo model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd


def score(artifact_path: Path, input_path: Path, output_path: Path) -> int:
    bundle = joblib.load(artifact_path)
    frame = pd.read_csv(input_path)
    metadata = bundle["metadata"]
    if metadata["target"] in frame.columns:
        raise ValueError(f"Scoring input must not contain target column {metadata['target']!r}")
    missing = sorted(set(metadata["features"]) - set(frame.columns))
    if missing:
        raise ValueError(f"Scoring input is missing required columns: {', '.join(missing)}")

    probabilities = bundle["model"].predict_proba(frame[metadata["features"]])[:, 1]
    output = pd.DataFrame({"input_row_number": range(1, len(frame) + 1), "predicted_lapse_probability": probabilities})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return len(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/generated/eudirectlapse-logistic.joblib"))
    parser.add_argument("--input", type=Path, required=True, help="Feature-only CSV; do not include the lapse target")
    parser.add_argument("--output", type=Path, default=Path("reports/generated/eudirectlapse-scores.csv"))
    args = parser.parse_args()
    rows = score(args.artifact, args.input, args.output)
    print(f"Scored {rows:,} rows to {args.output}")
    print("Scores are demonstration outputs and are not approved for customer decisions.")


if __name__ == "__main__":
    main()
