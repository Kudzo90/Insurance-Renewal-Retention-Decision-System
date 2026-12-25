# Business decision analysis

## Decision question

At a fixed review/contact capacity, does ranking the public holdout by predicted lapse risk identify a group with higher observed lapse prevalence than random selection? What would the unit economics look like under clearly stated hypothetical outreach effects and costs?

This is a retrospective prioritization and sensitivity analysis. `eudirectlapse` contains no randomized outreach, so it cannot estimate whether contacting anyone would prevent a lapse. The outreach effect below is a scenario input, not a model output.

## Reproducible workflow

```bash
python3 -m src.evaluate_eudirectlapse \
  --input data/raw/eudirectlapse.csv \
  --output reports/generated/eudirectlapse-evaluation.json \
  --predictions-output reports/generated/eudirectlapse-holdout-predictions.csv
python3 -m src.decision_analysis \
  --predictions reports/generated/eudirectlapse-holdout-predictions.csv \
  --output reports/generated/decision-analysis.json \
  --contact-cost 10 \
  --contribution-margin 500
```

The evaluator writes only holdout row order, observed `lapse`, and model scores to the ignored local prediction file. Decision analysis compares random selection with both reference models at 5%, 10%, 20%, and 30% capacity. The JSON includes Wilson intervals for observed segment lapse rates and sensitivity results for contact costs of €5/€10/€20 and contribution margins of €300/€500/€1,000.

## Current illustrative results

At 10% capacity in this fixed holdout (577 records), observed lapse prevalence is 12.8% overall, 21.8% in the logistic-ranked group, and 22.9% in the random-forest-ranked group. The random-forest segment's 95% Wilson interval is 19.6%–26.5%; the logistic segment's is 18.7%–25.4%. These intervals overlap. They describe this holdout and are not prospective guarantees. The holdout has already informed model development.

For a hypothetical **10% relative reduction in lapse among contacted customers**, €10 contact cost, and €500 contribution margin per incrementally retained policy, the scenario net values before other costs are approximately:

| Selection | Contact count | Scenario net value |
| --- | ---: | ---: |
| Random | 577 | −€2,077 |
| Logistic risk ranking | 577 | €530 |
| Random forest risk ranking | 577 | €830 |

Under those same unit economics, the break-even relative lapse reduction is approximately 15.6% for random selection, 9.2% for the logistic-ranked group, and 8.7% for the forest-ranked group. The same absolute contact cost is spread over groups with different observed risk. These values are not evidence that those effect sizes can be achieved.

## Assumptions and limits

- Scenario effect is modeled as a uniform relative reduction in lapse among contacted customers. The real intervention effect could be zero, different by customer, or harmful.
- Per-policy contribution margin and contact cost are placeholders. Replace them with approved, insurer-specific values and include fulfillment, servicing, discount, and opportunity costs where applicable.
- The analysis uses observed outcome rates in one random holdout to approximate risk by selected capacity. Sampling intervals are included, but they do not address temporal or population shift.
- Customer selection by a risk model is not uplift targeting. A retention experiment is needed to estimate treatment effect; an uplift model would need randomized treatment/control outcomes and separate validation.
- This result is for portfolio analysis only. No deployment or customer-level contact decision should be based on this public-data model.
