"""Interactive ATM incident-risk and dispatch-priority workbench."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.model import evaluate_dispatch_queue, generate_atm_telemetry

st.set_page_config(page_title="ATM Service Reliability Intelligence", page_icon="A", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #07111f; color: #eef5ff; }
    [data-testid="stSidebar"] { background: #0d1b2a; }
    .lab-banner { border: 1px solid #20cddd; border-radius: 16px; padding: 1.1rem 1.4rem;
        background: linear-gradient(115deg, #102235, #0b1524); margin-bottom: 1.2rem; }
    .lab-kicker { color: #20cddd; letter-spacing: .16em; font-size: .72rem; font-weight: 700; }
    div[data-testid="stMetric"] { background: #102235; border: 1px solid #1a5663;
        border-radius: 12px; padding: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="lab-banner">
      <div class="lab-kicker">THE PREDICTIVE INTELLIGENCE LAB / PROJECT 08</div>
      <h1>ATM Service Reliability &amp; Dispatch Intelligence</h1>
      <p>Rank synthetic service risk against access impact and dispatch capacity.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.warning(
    "Synthetic telemetry only. Scores do not predict actual machine failure, replace inspections, "
    "or issue a maintenance dispatch."
)

with st.sidebar:
    st.header("Scenario controls")
    atm_count = st.slider("Synthetic ATMs", 12, 50, 28, step=2)
    day_count = st.slider("History length (days)", 30, 120, 60, step=15)
    seed = st.number_input("Random seed", min_value=0, max_value=99_999, value=42)
    slots = st.slider("Available dispatch slots", 1, 40, 12)

telemetry = generate_atm_telemetry(
    n_atms=atm_count, n_days=day_count, random_state=int(seed)
)
queue, metrics = evaluate_dispatch_queue(telemetry, dispatch_slots=int(slots))
dispatch = queue[queue["selected_for_dispatch"]]

kpis = st.columns(4)
kpis[0].metric("Holdout average precision", f"{metrics['holdout_average_precision']:.3f}")
kpis[1].metric("Holdout ROC-AUC", f"{metrics['holdout_roc_auc']:.3f}")
kpis[2].metric("Dispatch precision", f"{metrics['dispatch_precision']:.1%}")
kpis[3].metric("Near-horizon incident rate", f"{metrics['holdout_incident_rate']:.1%}")

dispatch_tab, explore_tab, workflow_tab = st.tabs(
    ["Dispatch scenario", "Telemetry exploration", "Technical workflow"]
)
with dispatch_tab:
    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            queue,
            x="event_time",
            y="incident_risk_score",
            color=queue["incident_next_24h"].map({0: "No synthetic event", 1: "Synthetic event"}),
            title="Later-period incident-risk holdout",
            color_discrete_map={"No synthetic event": "#20cddd", "Synthetic event": "#ff8b72"},
            hover_data=["atm_id", "service_impact_weight", "dispatch_rank"],
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.bar(
            dispatch.sort_values("impact_weighted_priority", ascending=False).head(30),
            x="atm_id",
            y="impact_weighted_priority",
            color="selected_for_dispatch",
            title="Selected dispatch candidates (risk × access-impact weight)",
            color_discrete_sequence=["#8c9bad", "#20cddd"],
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    st.subheader(f"Dispatch shortlist ({len(dispatch):,} available slots)")
    st.dataframe(
        dispatch.sort_values("dispatch_rank"),
        width="stretch",
        hide_index=True,
    )

with explore_tab:
    fig = px.scatter(
        telemetry.sample(min(1_500, len(telemetry)), random_state=int(seed)),
        x="vibration_rms",
        y="temperature_c",
        color="cash_utilization",
        title="Synthetic sensor operating envelope",
        color_continuous_scale="Teal",
        hover_data=["atm_id", "recent_error_count"],
    )
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(telemetry.head(60), width="stretch", hide_index=True)

with workflow_tab:
    st.subheader("Time-aware reliability workflow")
    st.markdown(
        """
        1. Generate fictional six-hour sensor snapshots and next-24-hour event labels.
        2. Split by timestamp so all readings at the cutoff time remain in the holdout period.
        3. Fit a class-weighted logistic-regression model on earlier telemetry only.
        4. Rank later-period alerts by model score multiplied by a synthetic access-impact weight.
        5. Compare ROC-AUC, average precision, and precision/recall for the chosen slot count.
        """
    )
    st.info(
        "The impact-weighted rank is a queue heuristic, not an expected-loss estimate. "
        "Model scores are not calibrated; sensor failures, service logs, and real access impact "
        "require independent validation."
    )

left, right = st.columns(2)
left.download_button(
    "Download synthetic telemetry",
    data=telemetry.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_atm_telemetry.csv",
    mime="text/csv",
)
right.download_button(
    "Download time-holdout dispatch queue",
    data=queue.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_atm_dispatch_queue.csv",
    mime="text/csv",
)
st.caption("All ATM identifiers, sensor values, events, and access-impact weights are synthetic.")
