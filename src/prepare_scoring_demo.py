"""Create a small feature-only CSV for the local batch-scoring demonstration."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.evaluate_eudirectlapse import EXCLUDED_FEATURES, TARGET


def prepare(input_path: Path, output_path: Path, rows: int = 100) -> int:
    frame = pd.read_csv(input_path)
    if TARGET not in frame:
        raise ValueError(f"Input must contain {TARGET!r} so it can be removed from the demo scoring file")
    features = frame.drop(columns=[TARGET, *[c for c in EXCLUDED_FEATURES if c in frame]])
    sample = features.head(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_path, index=False)
    return len(sample)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/eudirectlapse.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/generated/scoring-demo-input.csv"))
    parser.add_argument("--rows", type=int, default=100)
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be at least 1")
    count = prepare(args.input, args.output, args.rows)
    print(f"Wrote {count:,} feature-only demonstration rows to {args.output}")


if __name__ == "__main__":
    main()
