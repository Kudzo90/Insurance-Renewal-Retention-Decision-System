"""Write a compact, machine-readable EDA summary for either project dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def summarize(input_path: Path, kind: str) -> dict:
    frame = pd.read_csv(input_path)
    target = "lapse" if kind == "eudirectlapse" else "not_renewed"
    result = {
        "dataset_kind": kind,
        "input_file": input_path.name,
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "target": target,
        "missing_by_column": {
            column: {"count": int(count), "fraction": float(count / len(frame)) if len(frame) else 0.0}
            for column, count in frame.isna().sum().items()
        },
        "column_types": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "numeric_summary": {},
        "categorical_summary": {},
        "target_distribution": {},
        "duplicate_rows": int(frame.duplicated().sum()),
        "target_rate_by_category": {},
        "target_rate_by_numeric_bin": {},
    }

    numeric = frame.select_dtypes(include="number")
    if not numeric.empty:
        result["numeric_summary"] = {
            column: {key: float(value) for key, value in stats.items()}
            for column, stats in numeric.describe().to_dict().items()
        }

    categorical = frame.select_dtypes(exclude="number")
    for column in categorical:
        counts = frame[column].fillna("<missing>").astype(str).value_counts(dropna=False)
        result["categorical_summary"][column] = {
            "distinct_values": int(frame[column].nunique(dropna=True)),
            "top_values": {str(value): int(count) for value, count in counts.head(10).items()},
        }

    if target in frame:
        counts = frame[target].value_counts(dropna=False)
        result["target_distribution"] = {
            str(value): {"count": int(count), "fraction": float(count / len(frame)) if len(frame) else 0.0}
            for value, count in counts.items()
        }
    else:
        raise ValueError(f"Expected target column {target!r} for dataset kind {kind!r}")

    for column in categorical.columns:
        if column == target:
            continue
        grouped = frame.groupby(column, dropna=False)[target].agg(["count", "mean"])
        result["target_rate_by_category"][column] = {
            str(value if pd.notna(value) else "<missing>"): {
                "count": int(row["count"]),
                "target_rate": float(row["mean"]),
            }
            for value, row in grouped.iterrows()
        }

    for column in numeric.columns:
        if column == target or frame[column].nunique(dropna=True) < 3:
            continue
        bins = pd.qcut(frame[column], q=10, duplicates="drop")
        grouped = frame.groupby(bins, observed=True)[target].agg(["count", "mean"])
        result["target_rate_by_numeric_bin"][column] = {
            str(interval): {"count": int(row["count"]), "target_rate": float(row["mean"])}
            for interval, row in grouped.iterrows()
        }

    if {"prem_final", "prem_last"}.issubset(frame.columns):
        previous = frame["prem_last"].replace(0, pd.NA)
        change = frame["prem_final"] / previous - 1
        bins = pd.qcut(change, q=10, duplicates="drop")
        grouped = frame.assign(_premium_change_bin=bins).groupby("_premium_change_bin", observed=True)[target].agg(
            ["count", "mean"]
        )
        result["target_rate_by_numeric_bin"]["premium_change_pct"] = {
            str(interval): {"count": int(row["count"]), "target_rate": float(row["mean"])}
            for interval, row in grouped.iterrows()
        }

    if "renewal_date" in frame:
        dates = pd.to_datetime(frame["renewal_date"], errors="coerce")
        result["calendar_coverage"] = {
            "valid_dates": int(dates.notna().sum()),
            "min_date": dates.min().strftime("%Y-%m-%d") if dates.notna().any() else None,
            "max_date": dates.max().strftime("%Y-%m-%d") if dates.notna().any() else None,
            "rows_by_year": {str(key): int(value) for key, value in dates.dt.year.value_counts().sort_index().items()},
        }
    else:
        result["calendar_coverage"] = {
            "available": False,
            "note": "No renewal calendar date is documented; policy duration is not calendar time.",
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--kind", choices=["eudirectlapse", "synthetic"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.input, args.kind)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.kind} EDA summary to {args.output}")


if __name__ == "__main__":
    main()
