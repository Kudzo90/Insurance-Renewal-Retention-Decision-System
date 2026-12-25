"""Compare reference and current batches for schema, feature, score, and outcome changes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def population_stability_index(reference: pd.Series, current: pd.Series, numeric: bool) -> float | None:
    """Compute PSI with reference-defined bins/categories and small count smoothing."""
    ref = reference.dropna()
    cur = current.dropna()
    if ref.empty or cur.empty:
        return None
    if numeric:
        _, edges = pd.qcut(ref, q=10, retbins=True, duplicates="drop")
        edges = np.unique(edges)
        if len(edges) < 2:
            return 0.0 if cur.nunique() == 1 and cur.iloc[0] == ref.iloc[0] else None
        edges[0], edges[-1] = -np.inf, np.inf
        ref_bins = pd.cut(ref, bins=edges, include_lowest=True).astype(str)
        cur_bins = pd.cut(cur, bins=edges, include_lowest=True).astype(str)
        categories = sorted(set(ref_bins.unique()) | set(cur_bins.unique()))
    else:
        ref_bins = ref.astype(str)
        cur_bins = cur.astype(str)
        categories = sorted(set(ref_bins.unique()) | set(cur_bins.unique()))
    smoothing = 0.5
    ref_counts = ref_bins.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float) + smoothing
    cur_counts = cur_bins.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float) + smoothing
    ref_share = ref_counts / ref_counts.sum()
    cur_share = cur_counts / cur_counts.sum()
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_status(value: float | None) -> str:
    if value is None:
        return "not_computable"
    if value < 0.10:
        return "low_change"
    if value < 0.25:
        return "review"
    return "large_change"


def summarize(reference_path: Path, current_path: Path, target: str | None, score: str | None) -> dict:
    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)
    ignored = {column for column in (target, score) if column}
    ignored |= {column for column in reference if column.lower().endswith("date") or column.lower() == "date"}
    ref_features = set(reference.columns) - ignored
    current_features = set(current.columns) - ignored
    common = sorted(ref_features & current_features)

    result = {
        "notice": "Monitoring comparisons are descriptive; they do not establish cause or trigger automatic retraining.",
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "missing_columns_in_current": sorted(ref_features - current_features),
        "new_columns_in_current": sorted(current_features - ref_features),
        "feature_comparison_count": len(common),
        "features": {},
        "outcomes": None,
        "score_distribution": None,
        "threshold_note": "Project review bands: PSI <0.10 low change; 0.10–0.25 review; >=0.25 large change. These are heuristics, not universal alert thresholds.",
    }
    for column in common:
        numeric = pd.api.types.is_numeric_dtype(reference[column]) and pd.api.types.is_numeric_dtype(current[column])
        ref_missing = float(reference[column].isna().mean())
        current_missing = float(current[column].isna().mean())
        psi = population_stability_index(reference[column], current[column], numeric)
        result["features"][column] = {
            "type": "numeric" if numeric else "categorical",
            "reference_missing_fraction": ref_missing,
            "current_missing_fraction": current_missing,
            "missing_fraction_change": current_missing - ref_missing,
            "psi": psi,
            "psi_status": psi_status(psi),
        }

    if target and target in reference and target in current:
        if not set(reference[target].dropna().unique()).issubset({0, 1}) or not set(current[target].dropna().unique()).issubset({0, 1}):
            raise ValueError(f"Target {target!r} must be binary 0/1")
        ref_rate = float(reference[target].mean())
        current_rate = float(current[target].mean())
        result["outcomes"] = {
            "target": target,
            "reference_rate": ref_rate,
            "current_rate": current_rate,
            "absolute_rate_change": current_rate - ref_rate,
        }
        if score and score in current:
            labels = current[target].astype(int)
            probabilities = current[score].astype(float)
            if labels.nunique() == 2:
                result["outcomes"]["current_metrics"] = {
                    "roc_auc": float(roc_auc_score(labels, probabilities)),
                    "average_precision": float(average_precision_score(labels, probabilities)),
                    "brier_score": float(brier_score_loss(labels, probabilities)),
                }
    if score and score in reference and score in current:
        psi = population_stability_index(reference[score], current[score], numeric=True)
        result["score_distribution"] = {
            "reference_mean": float(reference[score].mean()),
            "current_mean": float(current[score].mean()),
            "reference_std": float(reference[score].std()),
            "current_std": float(current[score].std()),
            "psi": psi,
            "psi_status": psi_status(psi),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/generated/monitoring.json"))
    parser.add_argument("--target", default=None)
    parser.add_argument("--score", default=None)
    args = parser.parse_args()
    report = summarize(args.reference, args.current, args.target, args.score)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote batch monitoring summary to {args.output}")


if __name__ == "__main__":
    main()
