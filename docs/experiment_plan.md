# Retention outreach experiment plan

## Decision and hypothesis

Decision: should CLARK (or a hypothetical insurer using this portfolio project) offer a defined retention contact to eligible customers approaching renewal?

Hypothesis: a standardized, low-friction renewal assistance contact reduces lapse within the defined renewal window, without unacceptable customer complaints or cost.

The public `eudirectlapse` data is observational and contains no treatment assignment. Its risk model estimates who may lapse; it does not estimate who can be persuaded to renew. The experiment is the evidence needed to estimate the effect of the outreach itself.

## Proposed design

- **Population:** customers with an upcoming renewal who meet documented contact and product eligibility rules. Exclude customers who opted out or cannot legally/operationally be contacted.
- **Risk targeting:** use a risk score to prioritize the eligible group only after independent validation and an operational feature-availability review. If those checks are unavailable, run the pilot in the full eligible population or use a simple transparent eligibility rule. Do not treat the current public-data model as ready for deployment.
- **Randomization unit:** customer/policyholder, so a person with multiple policies cannot enter both arms. Deduplicate before assignment.
- **Treatment:** one pre-specified renewal assistance contact and channel, with a fixed contact window and script. The intervention must not silently change price or coverage.
- **Control:** business-as-usual service, with no added pilot contact. Preserve all normal customer support.
- **Assignment:** randomize eligible units 1:1, ideally stratified by pre-specified risk band and product group. Store assignment before contact and retain it for intent-to-treat analysis.

## Outcomes

- **Primary outcome:** renewal by the insurer-defined deadline (binary), reported as treatment-minus-control percentage-point difference and relative risk, with a 95% confidence interval.
- **Primary estimand:** intent-to-treat effect of assignment to the contact among randomized eligible customers.
- **Guardrails:** complaints, opt-outs, failed contact rate, service workload, and any material difference in customer experience. Predefine thresholds with the business owner before launch.
- **Economic follow-up:** incremental retained policies multiplied by an approved contribution-margin estimate, minus outreach and servicing costs. Show sensitivity ranges; do not equate a retained policy with full premium revenue.

## Illustrative sample size

The public snapshot has a 12.8% overall lapse rate. It is **not** a validated baseline for a future eligible or model-targeted group. For planning only, assume a 12.8% control lapse rate, a two-sided 5% significance level, 80% power, equal allocation, and a minimum worthwhile absolute lapse reduction of 2 percentage points (12.8% to 10.8%). The repository's normal-approximation calculator gives approximately **4,084 customers per arm** (8,168 total), before allowing for ineligible records, missing outcomes, clustering, or operational attrition. Reproduce it with `python3 -m src.experiment_design --baseline 0.128 --absolute-reduction 0.02 --alpha 0.05 --power 0.80`.

Recalculate the sample size with a current pilot-population baseline, the smallest business-relevant effect, and the actual randomization unit. If sample capacity is lower, state the resulting detectable effect; do not interpret a non-significant result as proof of no effect.

## Analysis and operating safeguards

1. Pre-register eligibility, assignment, intervention, primary outcome window, guardrails, exclusions, and analysis before assignment begins.
2. Check assignment counts and baseline balance without dropping or reassigning units based on outcomes.
3. Analyze all randomized units by original assignment (intent to treat). Report missing outcomes and use pre-specified handling.
4. Report absolute effects and confidence intervals, not only p-values. Keep subgroup analyses exploratory unless powered and pre-specified.
5. Stop or pause only under pre-agreed safety/operational rules, not because interim results look favorable.
6. Do not use model scores to change treatment after randomization. A later uplift model would require treatment/control outcome data and separate validation.

## Open inputs before a real launch

- Current insurer-specific baseline renewal rate and outcome window.
- Contact cost, channel capacity, contribution margin, and minimum worthwhile effect.
- Eligibility, consent/opt-out, customer communication, and operational review by responsible teams.
- Reliable customer-level deduplication and event timestamps.
- A validated scoring model only if targeting is part of the experiment.

This is a design proposal for the portfolio project, not evidence that outreach has an effect. The public benchmark cannot answer the causal question.
