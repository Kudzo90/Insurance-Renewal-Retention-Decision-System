# Feature availability and leakage review

## Prediction moment

For this benchmark, the intended prediction moment is **when the insurer has prepared and presented a renewal quote, before the customer accepts or lapses**. The target is the documented binary `lapse` outcome. This is a working definition for the portfolio exercise.

The CASdatasets manual describes one-year vehicle renewal quotes and defines the columns, but does not document field capture timestamps, the precise lapse observation window, or the insurer's operational decision process. Therefore, field availability below is a hypothesis based on the field meaning, not verified production lineage. The model results remain provisional until a real insurer data dictionary and timestamp lineage are available.

## Current input review

| Fields | Initial assessment at quote time | Decision |
| --- | --- | --- |
| `policy_age`, `policy_nbcontract`, `policy_caruse` | Policy attributes plausibly known before a quote is offered. | Keep as candidate predictors; verify snapshot timing in a production setting. |
| `prem_final` | Described as the final renewal premium proposed to the policyholder. Likely available at quote time, but only after the price has been calculated. | Keep for the quote-time benchmark; exclude for any earlier pre-pricing use case. |
| `prem_last`, `prem_market`, `prem_pure`, `prem_freqperyear` | Premium and payment attributes. Definitions do not establish whether values were finalized before scoring or derived/updated after the lapse outcome. | Keep provisionally for the documented quote-time benchmark; specifically verify source timestamps and construction before production use. |
| `premium_change_pct`, `premium_vs_market_pct`, `premium_vs_pure_pct` | Derived ratios of the final premium to prior, market proxy, and technical premium. | Experimental features only; same timestamp verification is required for every source field. Current cross-validated versions did not improve the fixed holdout results. |
| `polholder_BMCevol` | Bonus/malus coefficient evolution. It may summarize prior policy experience, but its exact observation window is not stated. | Keep provisionally; verify that it uses only pre-quote information. |
| `polholder_diffdriver`, `vehicl_age`, `vehicl_agepurchase`, `vehicl_garage`, `vehicl_powerkw` | Driver relationship and vehicle attributes that plausibly exist at renewal quote time. | Keep as candidate predictors; verify source timing and update behavior. |
| `polholder_age`, `polholder_gender`, `polholder_job` | Direct policyholder characteristics; use raises additional governance and fairness questions beyond predictive utility. | Exclude from model inputs. They may be considered only for carefully scoped descriptive review. |
| `vehicl_region` | Geographic attribute; may proxy for sensitive or socioeconomic differences and is not needed for the initial benchmark. | Exclude from model inputs. |
| `lapse` | Outcome. | Never use as an input. |

The evaluator currently implements the stated exclusions and fits preprocessing only on the training partition. All remaining source features are candidates, not production-approved features. No claim of leakage-free production readiness is made.

## Leakage checks before production use

1. Define a precise scoring timestamp and the outcome window (for example, lapse by a specified date after quote issuance).
2. Obtain source-system lineage and effective timestamps for every candidate feature.
3. Confirm premium fields are quote values available at the scoring timestamp, not post-decision adjustments or outcome-derived values.
4. Confirm `polholder_BMCevol` and other history features only use observations before the scoring timestamp.
5. Remove records or fields created after the outcome window begins; check duplicates and repeated policy/customer entities before splitting.
6. Use grouped or chronological validation when production identifiers and dates permit. The public snapshot has neither documented calendar time nor a documented entity key, so this benchmark cannot validate those concerns.

## Source

Field descriptions are from the [CASdatasets manual, `eudirectlapse` entry](https://cas.uqam.ca/pub/web/CASdatasets-manual.pdf#page=44). The manual identifies 23,060 one-year renewal quotes from an unknown year and unknown insurer and lists field meanings, but does not provide field-level capture times.
