"""
app.py  -  the dashboard.  Run with:   streamlit run app.py
It uses the functions from core.py.
"""
import datetime
import pandas as pd
import plotly.express as px
import streamlit as st

import core

st.write("CORE FILE:", core.__file__)

required = [
    "load_data",
    "branch_info",
    "train_model",
    "forecast_day",
    "analyze",
    "recommend",
    "simulate_wait",
    "feedback_insights"
]

st.write("MISSING FUNCTIONS:", [
    name for name in required if not hasattr(core, name)
])

from core import (
    load_data, branch_info, train_model, forecast_day, analyze,
    recommend, simulate_wait, feedback_insights
)

@st.cache_resource
def setup():
    """Runs once: loads data and trains the model."""
    summary, visits, staff, feedback = load_data()
    info = branch_info(summary, visits, staff)
    model, ids, metrics = train_model(summary)
    return summary, visits, staff, feedback, info, model, ids, metrics


summary, visits, staff, feedback, info, model, ids, metrics = setup()
branches = list(ids.keys())

if "log" not in st.session_state:          # manager decisions are stored here
    st.session_state.log = []

# ------------------------------------------------------------ SIDEBAR
st.sidebar.title("🏦 BranchPulse")
st.sidebar.caption("Intelligent Branch Service Load & Customer Experience Optimizer")
date = st.sidebar.date_input("Forecast date", datetime.date(2026, 12, 16))
st.sidebar.subheader("Staff absent today")
st.sidebar.caption("Simulate staff shortages (this is when problems appear).")
absent = {b: st.sidebar.slider(b, 0, 3, 0) for b in branches}

# ------------------------------------------------------------ CALCULATIONS
forecast = forecast_day(model, ids, date)
an = analyze(forecast, info, absent)
recs = recommend(an, info)

st.title("Branch Load Forecast & Recommendations")
if pd.Timestamp(date).weekday() == 6:
    st.warning("Sunday: branches are closed. Choose another date.")

c1, c2, c3, c4 = st.columns(4)
peak = an.groupby("hour")["pred_footfall"].sum().idxmax()
c1.metric("Peak hour (network)", f"{peak}:00")
c2.metric("Expected customers", int(an.pred_footfall.sum()))
c3.metric("Critical / High alerts", int(an.severity.isin(["Critical", "High"]).sum()))
c4.metric("Model error vs baseline (MAE)", f"{metrics['model_mae']} vs {metrics['baseline_mae']}")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["📈 Load Forecast", "🚨 Bottleneck Alerts", "✅ Recommendations",
     "🔧 What-if", "💬 Customer Feedback", "ℹ️ About"])

# ------------------------------------------------------------ TAB 1
with tab1:
    st.subheader("How busy will each branch be? (utilization by hour)")
    st.caption("Green = comfortable, yellow = watch, red = overloaded (100% = counters completely full).")
    pivot = an.pivot(index="branch", columns="hour", values="utilization")
    fig = px.imshow(pivot, color_continuous_scale="RdYlGn_r", zmin=0, zmax=1.2,
                    text_auto=".0%", aspect="auto",
                    labels=dict(x="Hour of day", y="Branch", color="Utilization"))
    st.plotly_chart(fig)
    st.subheader("Predicted customers per hour")
    fig2 = px.line(an, x="hour", y="pred_footfall", color="branch", markers=True,
                   labels={"pred_footfall": "Predicted customers", "hour": "Hour"})
    st.plotly_chart(fig2)

# ------------------------------------------------------------ TAB 2
with tab2:
    st.subheader("Bottleneck alerts")
    alerts = an[an.severity != "Normal"].sort_values("utilization", ascending=False)
    if alerts.empty:
        st.success("No bottlenecks expected. Try the 'Staff absent today' sliders on the left.")
    else:
        show = alerts[["branch", "hour", "pred_footfall", "counters_open",
                       "utilization", "est_wait_min", "severity"]].copy()
        show["pred_footfall"] = show["pred_footfall"].round(0)
        show["utilization"] = (show["utilization"] * 100).round(0).astype(int).astype(str) + "%"
        show["est_wait_min"] = show["est_wait_min"].round(0)
        show.columns = ["Branch", "Hour", "Customers", "Counters open", "Utilization", "Est. wait (min)", "Severity"]
        st.dataframe(show, hide_index=True)

# ------------------------------------------------------------ TAB 3
with tab3:
    st.subheader("Recommended actions")
    if not recs:
        st.success("Everything looks fine for this date. Use the sidebar to simulate staff shortages.")
    for i, r in enumerate(recs[:8]):
        with st.container(border=True):
            st.markdown(f"**{r['branch']} at {r['hour']}:00** — {r['severity']} "
                        f"(utilization {r['utilization']:.0%}, est. wait {r['est_wait']} min)")
            st.write("🧑‍💼 " + r["staff_action"])
            st.write("📲 " + r["redirect"])
            if r["appointment"]:
                st.write("📅 " + r["appointment"])
            st.info("Why? " + r["why"])
            b1, b2, _ = st.columns([1, 1, 6])
            if b1.button("Accept", key=f"acc{i}"):
                st.session_state.log.append({"branch": r["branch"], "hour": r["hour"], "decision": "Accepted"})
            if b2.button("Reject", key=f"rej{i}"):
                st.session_state.log.append({"branch": r["branch"], "hour": r["hour"], "decision": "Rejected"})
    if st.session_state.log:
        st.subheader("Manager decision log")
        st.dataframe(pd.DataFrame(st.session_state.log), hide_index=True)

# ------------------------------------------------------------ TAB 4
with tab4:
    st.subheader("What if we add more staff?")
    col_a, col_b, col_c = st.columns(3)
    wb = col_a.selectbox("Branch", branches)
    wh = col_b.selectbox("Hour", list(range(9, 17)), index=3)
    extra = col_c.slider("Extra staff at counters", 0, 4, 1)
    row = an[(an.branch == wb) & (an.hour == wh)].iloc[0]
    new_rho, new_wait = simulate_wait(row.pred_footfall, info[wb]["avg_service_min"],
                                      row.counters_open, extra)
    m1, m2, m3 = st.columns(3)
    m1.metric("Current wait (min)", f"{row.est_wait_min:.0f}")
    m2.metric("New wait (min)", f"{new_wait:.0f}", delta=f"{new_wait - row.est_wait_min:.0f}", delta_color="inverse")
    m3.metric("New utilization", f"{new_rho:.0%}", delta=f"{(new_rho - row.utilization) * 100:.0f} pts", delta_color="inverse")

# ------------------------------------------------------------ TAB 5
with tab5:
    st.subheader("What customers say")
    fi = feedback_insights(feedback)
    st.dataframe(fi, hide_index=True)
    st.plotly_chart(px.bar(fi, x="branch", y="avg_rating", range_y=[0, 5], title="Average rating by branch"))
    st.caption("Recent complaints (rating 1-2):")
    st.dataframe(feedback[feedback.rating <= 2].sort_values("date", ascending=False)
                 [["date", "branch", "rating", "comment"]].head(10), hide_index=True)

# ------------------------------------------------------------ TAB 6
with tab6:
    st.markdown("""
**How it works**
1. **Data**: synthetic branch visits, staff, appointments and feedback (customer IDs are anonymized).
2. **Forecast**: a gradient-boosting model predicts customers per branch per hour using hour, weekday, month-end and branch.
3. **Bottlenecks**: utilization = work arriving / counter capacity. Above 85% is High, above 100% is Critical.
4. **Recommendations**: staff reallocation, customer redirection and appointment suggestions, each with a plain-language reason.
5. **Human in the loop**: managers accept or reject every recommendation, and decisions are logged.

**Responsible AI**: no real personal data, anonymized IDs, explainable rules, final decision always with the manager.
**Scalability**: the same pipeline works for any number of branches by plugging in real data.
""")
