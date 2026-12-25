"""Illustrate outreach economics across model-ranked review capacities."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

TARGET = "lapse"
MODELS = ["logistic_regression_reference", "random_forest_reference"]
CAPACITIES = [0.05, 0.10, 0.20, 0.30]
RELATIVE_REDUCTIONS = [0.05, 0.10, 0.20]


def analyze(
    predictions_path: Path,
    output_path: Path,
    contact_cost: float = 10.0,
    contribution_margin: float = 500.0,
    cost_grid: list[float] | None = None,
    margin_grid: list[float] | None = None,
) -> dict:
    if contact_cost < 0 or contribution_margin <= 0:
        raise ValueError("contact_cost must be nonnegative and contribution_margin must be positive")
    frame = pd.read_csv(predictions_path)
    required = {TARGET, *MODELS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Prediction file is missing columns: {', '.join(missing)}")
    if frame.empty or not set(frame[TARGET].dropna().unique()).issubset({0, 1}):
        raise ValueError("Prediction file must contain non-empty binary lapse labels")
    prevalence = float(frame[TARGET].mean())
    cost_grid = cost_grid or [5.0, 10.0, 20.0]
    margin_grid = margin_grid or [300.0, 500.0, 1_000.0]
    if any(value < 0 for value in cost_grid) or any(value <= 0 for value in margin_grid):
        raise ValueError("Sensitivity contact costs must be nonnegative and margins must be positive")
    comparisons = []

    for model_name in ["random_selection", *MODELS]:
        for capacity in CAPACITIES:
            count = max(1, math.ceil(len(frame) * capacity))
            if model_name == "random_selection":
                lapse_rate = prevalence
                interval_count = len(frame)
            else:
                selected = frame.nlargest(count, model_name)
                lapse_rate = float(selected[TARGET].mean())
                interval_count = count
            z = 1.96
            denominator = 1 + z**2 / interval_count
            center = (lapse_rate + z**2 / (2 * interval_count)) / denominator
            half_width = (
                z
                * math.sqrt(lapse_rate * (1 - lapse_rate) / interval_count + z**2 / (4 * interval_count**2))
                / denominator
            )
            break_even_reduction = (
                contact_cost / (lapse_rate * contribution_margin) if lapse_rate > 0 else None
            )
            scenarios = []
            for relative_reduction in RELATIVE_REDUCTIONS:
                saved = count * lapse_rate * relative_reduction
                cost = count * contact_cost
                gross_value = saved * contribution_margin
                scenarios.append(
                    {
                        "assumed_relative_lapse_reduction": relative_reduction,
                        "expected_lapses_prevented": saved,
                        "contact_cost": cost,
                        "gross_contribution_value": gross_value,
                        "net_value_before_other_costs": gross_value - cost,
                    }
                )
            sensitivity = []
            for sensitivity_cost in cost_grid:
                for sensitivity_margin in margin_grid:
                    saved_at_10_pct = count * lapse_rate * 0.10
                    sensitivity.append(
                        {
                            "assumed_contact_cost_per_customer": sensitivity_cost,
                            "assumed_contribution_margin": sensitivity_margin,
                            "assumed_relative_lapse_reduction": 0.10,
                            "expected_lapses_prevented": saved_at_10_pct,
                            "net_value_before_other_costs": saved_at_10_pct * sensitivity_margin - count * sensitivity_cost,
                        }
                    )
            comparisons.append(
                {
                    "selection_method": model_name,
                    "capacity_fraction": capacity,
                    "contact_count": count,
                    "observed_holdout_lapse_rate": lapse_rate,
                    "observed_lapse_rate_wilson_95_interval": [max(0.0, center - half_width), min(1.0, center + half_width)],
                    "lift_over_random_selection": lapse_rate / prevalence if prevalence else None,
                    "break_even_relative_lapse_reduction": break_even_reduction,
                    "scenarios": scenarios,
                    "economic_sensitivity_at_10_pct_assumed_reduction": sensitivity,
                }
            )

    result = {
        "notice": "Retrospective holdout description plus hypothetical treatment and unit-economics assumptions. No causal effect is estimated.",
        "dataset": "CASdatasets::eudirectlapse",
        "holdout_rows": int(len(frame)),
        "holdout_lapse_prevalence": prevalence,
        "unit_economics_assumptions": {
            "contact_cost_per_customer": contact_cost,
            "contribution_margin_per_incrementally_retained_policy": contribution_margin,
            "currency": "EUR (illustrative; replace with approved business values)",
        },
        "sensitivity_ranges": {"contact_costs": cost_grid, "contribution_margins": margin_grid},
        "treatment_assumption": "Uniform relative reduction in lapse among contacted customers; this is hypothetical and not learned from the observational dataset.",
        "interpretation_limits": [
            "Observed lapse rates by selected capacity are descriptive holdout estimates, not future performance guarantees.",
            "Predicted lapse risk is not incremental treatment benefit; a randomized experiment is required to estimate outreach effect.",
            "Contribution margin is not premium revenue and must be supplied by the business.",
            "This holdout has informed model development and is not an independent final evaluation set.",
        ],
        "comparisons": comparisons,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("reports/generated/eudirectlapse-holdout-predictions.csv"),
    )
    parser.add_argument("--output", type=Path, default=Path("reports/generated/decision-analysis.json"))
    parser.add_argument("--contact-cost", type=float, default=10.0)
    parser.add_argument("--contribution-margin", type=float, default=500.0)
    parser.add_argument("--cost-grid", type=float, nargs="+", default=[5.0, 10.0, 20.0])
    parser.add_argument("--margin-grid", type=float, nargs="+", default=[300.0, 500.0, 1_000.0])
    args = parser.parse_args()
    result = analyze(
        args.predictions,
        args.output,
        args.contact_cost,
        args.contribution_margin,
        args.cost_grid,
        args.margin_grid,
    )
    print(f"Wrote hypothetical decision scenarios to {args.output}")
    print(f"Holdout lapse prevalence: {result['holdout_lapse_prevalence']:.1%}")
    print("No intervention effect is estimated by these calculations.")


if __name__ == "__main__":
    main()
