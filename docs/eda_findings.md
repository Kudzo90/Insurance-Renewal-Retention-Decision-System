# Initial EDA and benchmark findings

This note records the first reproducible analysis of `CASdatasets::eudirectlapse`. The row-level data and generated JSON reports stay local and are not committed. Recreate the reports with the commands in the README.

## Data quality and target

- 23,060 renewal quote records and 19 columns.
- No missing values and no exact duplicate rows in this export.
- 2,954 lapse outcomes (12.81%); 20,106 non-lapse outcomes.
- The source year and insurer are unknown, and no calendar renewal date is documented. This is a one-year snapshot, not a longitudinal panel.

## Descriptive patterns to investigate

Bonus/malus evolution has a visible association with lapse in this sample: the lapse rate is 16.1% for `down` (10,155 records), 10.2% for `stable` (12,036), and 9.8% for `up` (869). These are unadjusted descriptive rates; they do not establish why a policy lapsed.

The recorded `policy_age` groups also differ: 14.1% for ages up to one year (13,189 records), 13.0% for ages over three through five (1,683), 8.0% for ages over five through eight (2,571), and 8.2% for ages over eight through seventeen (1,770). Policy age is duration, not calendar time, so it cannot support a future-period split.

Some feature categories are sparse. Their rates should be shown with counts and treated as unstable until uncertainty intervals and minimum-support rules are added. These comparisons are for exploration, not targeting policy.

## First predictive benchmark

The evaluator uses a stratified random 25% holdout (seed 42). It excludes policyholder age, gender, job, and vehicle region from model inputs. The baseline predicts training prevalence; the candidate is a one-hot encoded, scaled logistic regression with median/mode imputation.

| Model | ROC AUC | Average precision | Brier score | Top 10% lapse rate | Lift over test prevalence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prevalence baseline | 0.500 | 0.128 | 0.112 | 12.8% expected at random | 1.00 expected |
| Logistic regression reference | 0.605 | 0.182 | 0.110 | 21.9% | 1.71 |
| Random forest reference | 0.609 | 0.185 | 0.110 | 22.9% | 1.79 |
| Tuned logistic + premium ratios | 0.603 | 0.182 | 0.110 | 21.5% | 1.68 |
| Tuned random forest + premium ratios | 0.606 | 0.183 | 0.110 | 21.7% | 1.70 |

At the 10% review capacity, both learned models select 576 records. Logistic regression captures 17.1% of holdout lapses; the random forest captures 17.8%. The constant baseline has tied scores and cannot rank records; its capacity figures are therefore the expected random-selection result, not a realized ranked segment.

The random forest reference is marginally ahead of logistic regression on ranking metrics in this split, with the same rounded Brier score. A follow-up added premium change/competitiveness ratios and selected regularization/tree size by five-fold cross-validation on the training partition. Those tuned candidates did not improve the fixed holdout metrics; the tuned forest reached 0.183 average precision versus 0.185 for the reference forest. This is a useful negative result, not a reason to keep extra complexity by default. There is no calendar-time validation, external validation, causal intervention estimate, or basis for claiming current business value.

### Holdout uncertainty

The evaluator now reports 95% percentile intervals from 1,000 stratified bootstrap resamples of the fixed holdout. For the reference logistic model, average precision is 0.182 (95% interval 0.168–0.201), ROC AUC 0.605 (0.582–0.626), and top-decile lift 1.71 (1.45–1.94). For the reference random forest, average precision is 0.185 (0.171–0.206), ROC AUC 0.609 (0.587–0.632), and top-decile lift 1.79 (1.56–2.05). The intervals overlap substantially, so this holdout does not show a clear winner.

For the selected tuned candidates, five-fold training CV average-precision standard deviations are 0.012 for logistic regression and 0.015 for the random forest. These fold spreads show some split sensitivity, but they are not independent performance intervals: the hyperparameters were selected using the same CV results. Bootstrap intervals are conditional on the fitted models and this fixed holdout. Because this holdout has already informed several model comparisons, use a fresh external or temporal test set for a final performance claim. This dataset cannot provide a temporal test set because no calendar dates are documented.

## Reproduction

```bash
python3 -m src.eda --input data/raw/eudirectlapse.csv --kind eudirectlapse --output reports/generated/eudirectlapse-eda.json
python3 -m src.evaluate_eudirectlapse --input data/raw/eudirectlapse.csv --output reports/generated/eudirectlapse-evaluation.json
```
