"""
Phase 4: Cost dashboard.

Run: uv run streamlit run scripts/dashboard.py

Reads directly from data/autopilot.db via logging_db.get_stats() --
no separate data pipeline, the dashboard IS just a view over the log.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from llm_autopilot.logging_db import get_stats, get_recent_requests, init_db, BASELINE_MODEL_KEY

init_db()

st.set_page_config(page_title="LLM Cost Autopilot", layout="wide")
st.title("LLM Cost Autopilot -- Cost Dashboard")

range_choice = st.radio("Time range", ["day", "week", "month", "year"], horizontal=True)
stats = get_stats(range_choice)

if stats.call_count == 0:
    st.warning(
        f"No requests logged in the last {range_choice}. "
        "Run some real traffic through log_request() to see data here."
    )
else:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total calls", f"{stats.call_count:,}")
    col2.metric("Actual cost", f"${stats.actual_cost:.4f}")
    col3.metric(f"Saved vs. all-{BASELINE_MODEL_KEY}", f"${stats.saved:.4f}", f"{stats.saved_pct:.1f}%")
    col4.metric("Escalation rate", f"{stats.escalation_rate:.1f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Routing by tier")
        st.bar_chart(
            {f"Tier {t}": pct for t, pct in sorted(stats.tier_distribution.items())}
        )

    with right:
        st.subheader("Routing by model")
        st.bar_chart(stats.model_distribution)

    st.divider()
    st.caption(
        f"Baseline cost (${stats.baseline_cost:.4f}) = what this same traffic would have "
        f"cost if every request had gone to {BASELINE_MODEL_KEY} instead."
    )

    st.divider()
    st.subheader("Recent requests")
    st.caption("Prompt and reply, with actual cost vs. what it would have cost at the baseline model -- side by side per request.")

    recent = get_recent_requests(range_choice, limit=25)
    for r in recent:
        with st.container(border=True):
            top = st.columns([3, 1])
            with top[0]:
                st.markdown(f"**Prompt:** {r['prompt']}")
                st.markdown(f"**Reply:** {r['response']}")
            with top[1]:
                st.markdown(f"`{r['model_key']}` · Tier {r['tier']}")
                if r["escalated"]:
                    st.markdown(":orange[escalated]")

            cost_cols = st.columns(3)
            cost_cols[0].metric("Cost paid", f"${r['actual_cost']:.5f}")
            cost_cols[1].metric(f"Cost at {BASELINE_MODEL_KEY}", f"${r['baseline_cost']:.5f}")
            cost_cols[2].metric("Saved", f"${r['saved']:.5f}", f"{r['saved_pct']:.0f}%")