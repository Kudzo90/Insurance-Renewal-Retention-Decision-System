"""Streamlit portfolio demo for insurance renewal risk analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent


@st.cache_data
def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def report_path(name: str) -> Path | None:
    generated = ROOT / "reports" / "generated" / name
    demo = ROOT / "reports" / "demo" / name
    if generated.exists():
        return generated
    if demo.exists():
        return demo
    return None


def read_report(name: str) -> dict | None:
    path = report_path(name)
    return load_json(str(path)) if path else None


st.set_page_config(page_title="Renewal Retention Decision Lab", page_icon="📊", layout="wide")
st.title("Renewal Retention Decision Lab")
st.caption("Portfolio demonstration · public insurance benchmark · synthetic monitoring")
st.warning(
    "Decision support prototype only. Risk scores do not estimate who will respond to outreach, "
    "and the public benchmark is not approved for customer decisions."
)

evaluation = read_report("eudirectlapse-evaluation.json")
decision = read_report("decision-analysis.json")
monitoring = read_report("monitoring.json")

if not all((evaluation, decision, monitoring)):
    st.error("Aggregate demo reports are missing. Run the analysis commands in the README first.")
    st.stop()

tab_overview, tab_model, tab_decision, tab_monitor, tab_experiment = st.tabs(
    ["Overview", "Model evaluation", "Decision scenarios", "Monitoring", "Experiment plan"]
)

with tab_overview:
    st.subheader("Project at a glance")
    st.write(
        "The project estimates renewal lapse risk, compares review-capacity choices under explicit "
        "economic assumptions, and separates predictive ranking from causal campaign impact."
    )
    logistic = evaluation["models"]["logistic_regression_reference"]
    forest = evaluation["models"]["random_forest_reference"]
    cols = st.columns(4)
    cols[0].metric("Benchmark rows", f"{evaluation['rows']:,}")
    cols[1].metric("Lapse prevalence", f"{evaluation['test_prevalence']:.1%}")
    cols[2].metric("Logistic average precision", f"{logistic['average_precision']:.3f}")
    cols[3].metric("Forest average precision", f"{forest['average_precision']:.3f}")
    st.info(
        "The real dataset is a one-year snapshot without calendar dates. Its random holdout is not "
        "a future-period validation. Monitoring figures in this app come from fictional synthetic data."
    )
    st.markdown("Source: [CASdatasets documentation](https://cas.uqam.ca/pub/web/CASdatasets-manual.pdf#page=44)")
    st.caption("Repository notes: docs/data_card.md · docs/eda_findings.md")

with tab_model:
    st.subheader("Real-data benchmark")
    rows = []
    for name, metrics in evaluation["models"].items():
        interval = evaluation["bootstrap_95_percent_intervals"][name]
        rows.append(
            {
                "Model": name.replace("_", " "),
                "ROC AUC": metrics["roc_auc"],
                "Average precision": metrics["average_precision"],
                "Brier score": metrics["brier_score"],
                "Top 10% lapse rate": metrics["top_10_percent"]["lapse_rate"],
                "Top 10% lift": metrics["top_10_percent"]["lift_over_prevalence"],
                "AP 95% interval": (
                    f"{interval['average_precision']['lower_2_5_pct']:.3f}–"
                    f"{interval['average_precision']['upper_97_5_pct']:.3f}"
                ),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(
        "Intervals are bootstrap intervals conditional on each fitted model and the reused holdout. "
        "Overlapping intervals do not show a clear model winner."
    )

with tab_decision:
    st.subheader("Capacity and unit-economics scenarios")
    capacity = st.select_slider(
        "Review capacity",
        options=[0.05, 0.10, 0.20, 0.30],
        value=0.10,
        format_func=lambda value: f"{value:.0%}",
    )
    controls = st.columns(3)
    contact_cost = controls[0].number_input("Contact cost (€)", min_value=0.0, value=10.0, step=1.0)
    margin = controls[1].number_input("Contribution margin per saved policy (€)", min_value=1.0, value=500.0, step=50.0)
    relative_reduction = controls[2].slider("Assumed relative lapse reduction", 0, 30, 10, 1) / 100

    selected = [row for row in decision["comparisons"] if row["capacity_fraction"] == capacity]
    scenario_rows = []
    for row in selected:
        prevented = row["contact_count"] * row["observed_holdout_lapse_rate"] * relative_reduction
        cost = row["contact_count"] * contact_cost
        net = prevented * margin - cost
        scenario_rows.append(
            {
                "Selection": row["selection_method"].replace("_", " "),
                "Contacts": row["contact_count"],
                "Observed lapse rate": row["observed_holdout_lapse_rate"],
                "Lift vs random": row["lift_over_random_selection"],
                "Break-even relative effect": row["break_even_relative_lapse_reduction"],
                "Assumed prevented lapses": prevented,
                "Scenario net (€)": net,
            }
        )
    st.dataframe(
        pd.DataFrame(scenario_rows).style.format(
            {
                "Observed lapse rate": "{:.1%}",
                "Lift vs random": "{:.2f}×",
                "Break-even relative effect": "{:.1%}",
                "Assumed prevented lapses": "{:.1f}",
                "Scenario net (€)": "€{:,.0f}",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "The assumed treatment effect is not estimated from this dataset. Net value is a scenario "
        "before other costs and must be replaced with insurer-approved economics."
    )

with tab_monitor:
    st.subheader("Synthetic monitoring demonstration")
    st.caption("Fictional 2023 reference vs 2024 current batch; not real market drift.")
    score = monitoring.get("score_distribution") or {}
    outcome = monitoring.get("outcomes") or {}
    cols = st.columns(4)
    cols[0].metric("Reference rows", f"{monitoring['reference_rows']:,}")
    cols[1].metric("Current rows", f"{monitoring['current_rows']:,}")
    cols[2].metric("Score PSI", f"{score.get('psi', float('nan')):.3f}", score.get("psi_status", ""))
    cols[3].metric("Current synthetic lapse rate", f"{outcome.get('current_rate', float('nan')):.1%}")
    feature_rows = [
        {
            "Feature": name,
            "Type": value["type"],
            "Missingness change": value["missing_fraction_change"],
            "PSI": value["psi"],
            "Review band": value["psi_status"],
        }
        for name, value in monitoring["features"].items()
    ]
    st.dataframe(
        pd.DataFrame(feature_rows).style.format({"Missingness change": "{:.1%}", "PSI": "{:.3f}"}),
        hide_index=True,
        use_container_width=True,
    )
    if outcome.get("current_metrics"):
        st.write("Current-batch metrics", outcome["current_metrics"])
    st.caption("Drift prompts investigation; it does not prove quality loss or trigger automatic retraining.")

with tab_experiment:
    st.subheader("How retention impact would be measured")
    st.write(
        "The public benchmark has no treatment assignment, so it cannot measure the effect of an "
        "outreach campaign. The proposed next evidence step is a customer-level randomized test "
        "with business-as-usual control and intent-to-treat analysis."
    )
    cols = st.columns(3)
    cols[0].metric("Illustrative baseline", "12.8% lapse")
    cols[1].metric("Minimum effect assumption", "2 percentage points")
    cols[2].metric("Approximate sample size", "4,084 per arm")
    st.caption("Full experiment design and assumptions: docs/experiment_plan.md")

st.divider()
st.caption("Aggregate portfolio demo. Generated reports are snapshots; rerun the documented workflows to update them.")
