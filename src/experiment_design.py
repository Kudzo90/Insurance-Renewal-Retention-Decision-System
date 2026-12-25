"""Estimate equal-size arms for a two-sided two-proportion experiment."""

from __future__ import annotations

import argparse
import math
from statistics import NormalDist


def sample_size_per_arm(baseline: float, absolute_reduction: float, alpha: float, power: float) -> int:
    """Normal-approximation sample size for two independent proportions."""
    if not 0 < baseline < 1:
        raise ValueError("baseline must be between 0 and 1")
    if not 0 < absolute_reduction < baseline:
        raise ValueError("absolute_reduction must be positive and smaller than baseline")
    if not 0 < alpha < 1 or not 0.5 < power < 1:
        raise ValueError("alpha must be between 0 and 1; power must be between 0.5 and 1")

    treatment = baseline - absolute_reduction
    pooled = (baseline + treatment) / 2
    z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
    z_power = NormalDist().inv_cdf(power)
    numerator = (
        z_alpha * math.sqrt(2 * pooled * (1 - pooled))
        + z_power * math.sqrt(baseline * (1 - baseline) + treatment * (1 - treatment))
    ) ** 2
    return math.ceil(numerator / absolute_reduction**2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=float, default=0.128, help="Control lapse rate")
    parser.add_argument("--absolute-reduction", type=float, default=0.02, help="Minimum absolute lapse reduction")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--power", type=float, default=0.80)
    args = parser.parse_args()
    count = sample_size_per_arm(args.baseline, args.absolute_reduction, args.alpha, args.power)
    print(f"Approximate sample size: {count:,} per arm ({2 * count:,} total)")
    print("Normal approximation; adjust for clustering, attrition, and operational constraints.")


if __name__ == "__main__":
    main()
