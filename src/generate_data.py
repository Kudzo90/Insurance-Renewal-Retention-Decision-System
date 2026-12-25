"""Generate fictional, reproducible policy renewal records for development."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_dataset(rows: int = 12_000, seed: int = 42) -> pd.DataFrame:
    """Return synthetic renewal rows; these do not represent real customers."""
    if rows < 100:
        raise ValueError("rows must be at least 100")

    rng = np.random.default_rng(seed)
    months = pd.date_range("2022-01-01", "2024-12-01", freq="MS")
    renewal_date = rng.choice(months.to_numpy(), size=rows)
    tenure_years = rng.integers(0, 16, size=rows)
    premium_change_pct = np.clip(rng.normal(0.07, 0.09, size=rows), -0.20, 0.50)
    claims_last_year = rng.poisson(0.45, size=rows)
    service_contacts = rng.poisson(1.2, size=rows)
    missed_payments = rng.binomial(2, 0.07, size=rows)
    product_tier = rng.choice(["basic", "standard", "premium"], size=rows, p=[0.42, 0.40, 0.18])
    region = rng.choice(["north", "south", "east", "west"], size=rows)

    # A synthetic outcome relationship, intentionally simple and documented.
    tier_effect = pd.Series(product_tier).map({"basic": 0.18, "standard": 0.0, "premium": -0.12}).to_numpy()
    log_odds = (
        -2.25
        + 2.7 * premium_change_pct
        + 0.20 * claims_last_year
        + 0.15 * service_contacts
        + 0.75 * missed_payments
        - 0.035 * tenure_years
        + tier_effect
    )
    probability_not_renewed = 1 / (1 + np.exp(-log_odds))
    not_renewed = rng.binomial(1, probability_not_renewed)

    return pd.DataFrame(
        {
            "renewal_date": pd.to_datetime(renewal_date).strftime("%Y-%m-%d"),
            "tenure_years": tenure_years,
            "premium_change_pct": premium_change_pct.round(4),
            "claims_last_year": claims_last_year,
            "service_contacts": service_contacts,
            "missed_payments": missed_payments,
            "product_tier": product_tier,
            "region": region,
            "not_renewed": not_renewed,
        }
    ).sort_values("renewal_date", ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/generated/renewals.csv"))
    parser.add_argument("--rows", type=int, default=12_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = make_dataset(rows=args.rows, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    print(f"Wrote {len(data):,} synthetic rows to {args.output}")
    print("Reminder: these records and outcomes are fictional.")


if __name__ == "__main__":
    main()
