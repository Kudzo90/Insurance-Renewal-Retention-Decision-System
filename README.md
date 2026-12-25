# Insurance Renewal Retention Decision System

An end-to-end portfolio project for helping an insurer make more informed renewal-retention decisions. It combines a practical churn-risk model, an explicit business decision layer, an experiment plan, production-style monitoring, and a small, carefully bounded LLM feature for analyst support.

> **Project status:** Starter implementation in progress. It now includes a public real-data benchmark and a separate synthetic temporal workflow. Neither currently includes any measured retention intervention.

## Quick start

Requires Python 3.10 or newer.

The real-data export uses the Python package `pyreadr`; an R installation is not required.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python3 -m pip install -r requirements.txt
python3 -m src.fetch_eudirectlapse
python3 -m src.eda --input data/raw/eudirectlapse.csv --kind eudirectlapse --output reports/generated/eudirectlapse-eda.json
python3 -m src.evaluate_eudirectlapse --input data/raw/eudirectlapse.csv --output reports/generated/eudirectlapse-evaluation.json
python3 -m src.decision_analysis --predictions reports/generated/eudirectlapse-holdout-predictions.csv --output reports/generated/decision-analysis.json --contact-cost 10 --contribution-margin 500
python3 -m src.train_eudirectlapse --input data/raw/eudirectlapse.csv
python3 -m src.prepare_scoring_demo --input data/raw/eudirectlapse.csv
python3 -m src.score_eudirectlapse --input data/generated/scoring-demo-input.csv
python3 -m src.generate_data --output data/generated/renewals.csv
python3 -m src.eda --input data/generated/renewals.csv --kind synthetic --output reports/generated/synthetic-eda.json
python3 -m src.evaluate --input data/generated/renewals.csv --output reports/generated/evaluation.json
python3 -m src.prepare_monitoring_demo --input data/generated/renewals.csv
python3 -m src.monitor --reference data/generated/monitor-reference.csv --current data/generated/monitor-current.csv --target not_renewed --score predicted_probability --output reports/generated/monitoring.json
streamlit run app.py
```

The Python fetch script downloads the public `eudirectlapse.rda` file and reads it with `pyreadr`, then writes a local CSV. The benchmark compares a prevalence baseline, reference models, and cross-validated candidates with a stratified random holdout. Its source is one-year EU vehicle renewal quote data with no usable calendar date, so this is not a chronological evaluation. The local training and scoring commands demonstrate artifact packaging and batch inference; the example scores are not operational recommendations or a validation set.

The synthetic workflow generates reproducible renewal records and evaluates the same baseline and logistic regression on an earlier-years/later-year split. It demonstrates temporal workflow mechanics only. Its metrics are not evidence of actual insurance model performance or business impact.

Downloaded and generated data and reports are ignored by Git. The scripts recreate them locally. Cite CASdatasets and retain its data license notice if you redistribute derived material.

## Streamlit demo

`app.py` presents aggregate benchmark metrics, capacity-based economic scenarios, synthetic monitoring, and the experiment plan. It prefers fresh `reports/generated/` outputs when they exist and otherwise loads committed aggregate snapshots from `reports/demo/`. It does not load raw customer rows or the local model artifact.

To deploy after pushing this repository to GitHub, create an app in [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), choose the repository and branch, and set `app.py` as the entrypoint. The root `requirements.txt` and `.streamlit/config.toml` provide the app dependencies and configuration, as described in Streamlit's [dependency documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## Problem

Retention teams have limited time and budget. Contacting every customer who might not renew is expensive, and offering incentives to customers who would renew anyway can waste margin. The project will explore how to prioritize customers for review and how to measure whether a retention action actually changes renewal outcomes.

The system is a decision-support tool for an insurer's retention team. It will not automatically contact customers, set prices, or make eligibility decisions.

### Questions this project will answer

1. Can renewal risk be estimated reliably using information available before the renewal decision?
2. Does a model improve on a simple, transparent baseline under a realistic outreach capacity?
3. What additional evidence is needed to know whether an intervention causes more renewals?
4. How can model quality and business outcomes be monitored after deployment?
5. Can a narrowly scoped LLM helper reduce analyst effort without inventing findings or handling customer-level data?

## Intended users and decisions

- **Retention analyst:** reviews prioritized segments and investigates model or data changes.
- **Data scientist:** develops, evaluates, versions, and monitors the model.
- **Business stakeholder:** chooses outreach capacity and intervention costs, then reviews measured outcomes.

The model estimates risk; it does not estimate treatment benefit unless suitable randomized intervention data is available. A high-risk customer is not necessarily persuadable. The project will keep those two concepts separate.

## Scope

Start with one insurance product and one clearly defined renewal window. The work will proceed from value and feasibility assessment through exploratory analysis, modeling, decision evaluation, deployment design, and monitoring.

### In scope

- Reproducible data checks and exploratory analysis.
- A transparent baseline and a small set of practical ML models.
- Time-aware model evaluation to reduce leakage.
- A decision analysis that includes outreach capacity and illustrative costs.
- A randomized experiment proposal for measuring intervention impact.
- A batch-scoring workflow or small API, with input validation and model versioning.
- Monitoring for data quality, drift, calibration, and outcomes.
- An analyst-facing LLM helper restricted to approved aggregate evidence and project documentation.

### Out of scope

- Automated customer messaging or policy decisions.
- Claims that observational model performance proves an intervention works.
- An LLM that predicts renewal, chooses customers, or generates customer-specific advice.
- Use of sensitive customer data in an external LLM service.

## Data plan

### Real benchmark: `eudirectlapse`

The primary real-data benchmark is `eudirectlapse` from the CASdatasets actuarial research collection. It contains 23,060 rows and 19 columns of one-year European motor insurance renewal quotes, with `lapse` as the outcome. The source is described as unknown EU non-life insurers; the year and insurer are not identified. The dataset is available under the Etalab Open License 2.0 through the package's research data record. See the [dataset documentation](https://cas.uqam.ca/pub/web/CASdatasets-manual.pdf#page=44) and [license and package record](https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi%3A10.57745%2FP0KHAG).

The data has policy duration/age features, but no renewal calendar dates or multiple periods. `policy_age` is not a substitute for calendar time. We therefore use a stratified random holdout for this benchmark and state that it does not measure performance on future periods. The data has no randomized intervention assignment, so it cannot establish retention campaign impact.

### Synthetic temporal demonstration

The local generator provides fictional records across several years so the repository can demonstrate chronological splitting and monitoring mechanics. The generated data and outcomes are explicitly synthetic and are not evidence about actual insurance customers.

For both sources, document definitions, transformations, missingness, and known limitations. Never commit downloaded data, personal data, or credentials to GitHub.

Potential fields for a permitted dataset include policy tenure, product category, renewal date, prior interaction counts, and historical renewal outcome. Features must reflect information available at the scoring date. Post-renewal information and fields that directly encode the outcome must be excluded.

No personal data is required for the LLM component. The copilot will receive aggregate metrics, approved charts/tables, data dictionary entries, and model/monitoring documentation only. Secrets and raw customer records must not be included in prompts, logs, or the repository.

## Proposed workflow

1. **Value and feasibility:** define the decision, user, baseline, costs, constraints, and success measures. Record what evidence is and is not available.
2. **Exploratory analysis:** inspect data quality, missingness, outcome prevalence, time patterns, and leakage risks. Publish a reproducible EDA report.
3. **Modeling:** establish a simple baseline, then compare logistic regression and a tree-based model. Use a time-based split for synthetic data and a stratified random holdout for `eudirectlapse`, which has no calendar dates. Review ranking and calibration alongside business value.
4. **Decision analysis:** estimate how many cases can be reviewed and compare targeting approaches at that capacity. State assumptions about contact and incentive costs. Do not interpret risk scores as treatment effects.
5. **Experiment design:** propose a randomized test of an outreach action. Specify randomization unit, primary outcome, guardrails, sample-size assumptions, and contamination risks. Only randomized evidence can support a causal claim about the tested intervention.
6. **Productionization:** package reproducible training and batch scoring (or a minimal API), validate inputs, save model versions, and document operational handoffs.
7. **Monitoring:** track input quality, score distributions, feature drift, calibration, renewal outcomes, and business metrics. Define investigation and retraining triggers. Simulated monitoring data must be labeled clearly.
8. **LLM evaluation:** test the analyst helper against a fixed set of questions and reference answers; measure factual support, unsupported claims, and analyst time saved.

## Limited LLM use: analyst copilot

The LLM is an optional interface for summarizing already-computed evidence. It does not train or score the retention model and does not make customer-level decisions.

### Allowed tasks

- Summarize an aggregate EDA or monitoring report in plain language.
- Explain a metric using the project data dictionary and model documentation.
- Draft a concise investigation checklist when a monitoring threshold is crossed.
- Answer questions about documented assumptions, limitations, and model versions, with references to the source sections or tables used.

### Guardrails

- Provide only approved aggregate outputs and documentation; no customer-level rows or direct identifiers.
- Require the LLM to cite the supplied evidence and say when the evidence is insufficient.
- Treat generated text as a draft for analyst review, not as an operational instruction.
- Do not let the LLM alter data, model outputs, monitoring thresholds, or experiment assignments.
- Record prompt/template version and evaluation results. Avoid storing sensitive prompt contents.
- If a suitable LLM service cannot meet the project's data-handling requirements, keep this feature as a local mock or omit it and document why.

### LLM evaluation

Create a small, versioned test set of representative questions with evidence-backed reference answers. Assess:

- **Evidence fidelity:** are claims supported by the supplied report or documentation?
- **Unsupported claims:** does it invent causes, trends, or recommendations?
- **Coverage:** does it correctly state important caveats and uncertainty?
- **Usefulness:** can an analyst complete a defined review task faster without losing accuracy?

Report the test method and examples, including failures. A polished demo alone is not evidence that the helper is reliable.

## Evaluation plan

### Predictive performance

- Compare against a transparent baseline.
- Use a chronological train/validation/test design where the data permits.
- Report suitable ranking metrics, calibration, and performance by relevant time period or segment when sample sizes allow.
- Check for leakage, missingness shifts, and material instability.

### Business usefulness

- Compare approaches at a stated review capacity.
- Show expected value under clearly labeled assumptions about retention value and action cost.
- Run sensitivity analysis rather than presenting one uncertain cost estimate as fact.
- Separate predicted risk from incremental treatment benefit.

### Experiment

The experiment proposal will define a primary outcome such as renewal within the selected window, guardrails, randomization, and analysis approach. Sample-size estimates will state the assumed baseline rate and minimum effect of interest. The project will not claim experimental impact unless an experiment is actually run on appropriate data.

### Monitoring

Monitor data contract failures, missingness, feature/score drift, calibration when labels arrive, and business outcomes. Each alert should have an owner and a documented next step. Avoid automatic retraining based only on drift.

## Architecture sketch

```text
Approved historical data
        |
        v
Validation and feature preparation ---> EDA and data documentation
        |
        v
Time-aware training and evaluation ---> Versioned model artifact
        |                                      |
        +-------------------------------> Batch scoring / API
                                               |
                                               v
                                  Aggregate decision and monitoring reports
                                               |
                                  +------------+------------+
                                  |                         |
                           Analyst review          LLM copilot (optional)
                           and decisions           aggregate evidence only
```

## Suggested repository layout

```text
.
├── README.md
├── data/                 # Instructions or generated data; no private customer data
├── docs/                 # Project brief, data card, experiment and architecture notes
├── notebooks/            # Exploratory analysis and evaluation
├── src/                  # Reusable preparation, training, scoring, and monitoring code
├── reports/              # Generated aggregate reports and figures
├── tests/                # Data and behavior checks
└── config/               # Non-secret configuration and example settings
```

The exact structure and tools can be chosen during implementation. Keep generated artifacts reproducible and avoid committing credentials or restricted data.

## Portfolio deliverables

- Project brief with value hypothesis, feasibility, and decision context.
- Data card with source/license, definitions, limitations, and leakage review.
- Reproducible EDA and model evaluation report.
- Baseline comparison and business-value sensitivity analysis.
- Runnable batch-scoring workflow or minimal API and a small demonstration.
- Monitoring report or dashboard, with simulated data identified as such.
- Experiment proposal and analysis plan.
- LLM copilot demo (optional) with guardrails, evaluation set, and failure examples.
- Short walkthrough for a nontechnical audience.

## Definition of done

The project is ready to present when another person can understand the decision being supported, reproduce the analysis from documented inputs, inspect why the selected approach was chosen, run the scoring workflow, and see how outcomes and failures would be monitored. All data and impact claims must be traceable to evidence, and the LLM's narrow role and evaluation must be easy to inspect.

## Current status

- [x] Project scope and LLM boundaries documented.
- [x] Reproducible synthetic data generator added.
- [x] Time-based baseline and logistic regression evaluation workflow added.
- [x] CASdatasets real-data benchmark workflow added.
- [x] EDA summary generator for both datasets and initial data card.
- [x] Initial real-data EDA and baseline findings documented in [docs/eda_findings.md](docs/eda_findings.md).
- [x] Initial feature availability and leakage review documented in [docs/feature_policy.md](docs/feature_policy.md).
- [x] Compare a regularized random forest with logistic regression on the same real-data split.
- [x] Try cross-validated regularization/tree-size selection and premium ratio features; this did not improve holdout performance.
- [x] Add stratified bootstrap holdout intervals and training-fold variability summaries.
- [ ] Obtain an independent validation dataset or later-period observations before making final performance claims.
- [x] Draft a randomized retention outreach experiment plan with explicit sample-size assumptions.
- [x] Add local model artifact training and schema-checked batch scoring workflow.
- [x] Add synthetic chronological monitoring for data quality, feature/score drift, and labeled outcomes.
- [x] Add capacity-based business scenarios with explicit unit-economics and treatment-effect assumptions.
- [x] Add interactive Streamlit dashboard with aggregate benchmark, scenario, monitoring, and experiment views.
- [ ] Optional aggregate-only LLM analyst helper and evaluation.

The real benchmark and synthetic temporal demonstration serve different purposes. Do not present the synthetic results as evidence about real customers, the random real-data holdout as future-period validation, or either predictive evaluation as evidence of intervention impact.
# Insurance-Renewal-Retention-Decision-System
