"""Cognitive Load Analysis page for CogniStream."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analysis import compute_daily_trends, compute_developer_summary
from src.cognitive_load import (
    get_workload_methodology_description,
    summarize_workload_distribution,
)


COLOR_WORKLOAD = {"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"}


def render(df: pd.DataFrame) -> None:
    """Render Page 4: Estimated Cognitive Load Analysis."""
    st.header("Estimated Cognitive Load Analysis")
    st.warning(
        "**Estimated Activity-Based Workload Indicator:** All workload scores and "
        "Low/Medium/High tiers below are heuristic estimates derived from observable "
        "activity signals (interruptions, task switches, error frequency, meetings, and "
        "focus share). They are NOT medical or psychological measurements."
    )

    if df.empty:
        st.warning("No records match the active filters.")
        return

    workload_dist = summarize_workload_distribution(df)
    daily = compute_daily_trends(df)
    dev_summary = compute_developer_summary(df)

    with st.expander("Methodology, Weights & Thresholds", expanded=False):
        st.write(get_workload_methodology_description())

    # Summary KPIs
    high_pct = float(
        workload_dist.loc[workload_dist["category"] == "High", "percentage"].iloc[0]
    )
    med_pct = float(
        workload_dist.loc[workload_dist["category"] == "Medium", "percentage"].iloc[0]
    )
    low_pct = float(
        workload_dist.loc[workload_dist["category"] == "Low", "percentage"].iloc[0]
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Avg Est. Workload Score", f"{df['estimated_workload_score'].mean():.1f} / 100")
    k2.metric("Low Est. Workload Share", f"{low_pct:.1f}%")
    k3.metric("Medium Est. Workload Share", f"{med_pct:.1f}%")
    k4.metric("High Est. Workload Share", f"{high_pct:.1f}%")

    st.divider()

    # Row 1: Distribution & Daily Trends
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Estimated Workload Category Distribution")
        fig_dist = px.bar(
            workload_dist,
            x="category",
            y="percentage",
            color="category",
            color_discrete_map=COLOR_WORKLOAD,
            text=workload_dist.apply(
                lambda r: f"{r['percentage']:.1f}% ({int(r['records'])})", axis=1
            ),
            labels={
                "category": "Estimated Workload Category",
                "percentage": "Share of Records (%)",
            },
        )
        fig_dist.update_traces(textposition="outside")
        fig_dist.update_layout(
            height=370,
            showlegend=False,
            yaxis=dict(range=[0, max(workload_dist["percentage"].max() + 15, 70)]),
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_dist, width="stretch")

    with col2:
        st.subheader("Daily Estimated Workload Trend")
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["avg_estimated_workload"],
                mode="lines+markers",
                name="Avg Est. Workload",
                line=dict(color="#8B5CF6", width=2.5),
            )
        )
        fig_trend.add_hline(
            y=60, line_dash="dash", line_color="#EF4444", annotation_text="High Threshold (60)"
        )
        fig_trend.add_hline(
            y=35, line_dash="dot", line_color="#F59E0B", annotation_text="Medium Threshold (35)"
        )
        fig_trend.update_layout(
            height=370,
            yaxis=dict(range=[0, 100], title="Est. Workload Score (0-100)"),
            xaxis=dict(title="Date"),
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_trend, width="stretch")

    # Row 2: Task Switching Patterns & Error Frequency vs Workload
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Task Switching Patterns by Est. Workload Tier")
        fig_sw = px.box(
            df,
            x="estimated_workload_category",
            y="task_switches",
            color="estimated_workload_category",
            color_discrete_map=COLOR_WORKLOAD,
            category_orders={"estimated_workload_category": ["Low", "Medium", "High"]},
            labels={
                "estimated_workload_category": "Est. Workload Category",
                "task_switches": "Task Switches / Day",
            },
        )
        fig_sw.update_layout(
            height=370, showlegend=False, margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_sw, width="stretch")

    with col4:
        st.subheader("Interruptions & Error Frequency by Est. Workload")
        fig_err = px.scatter(
            df,
            x="interruptions",
            y="errors",
            color="estimated_workload_category",
            size="task_switches",
            color_discrete_map=COLOR_WORKLOAD,
            category_orders={"estimated_workload_category": ["Low", "Medium", "High"]},
            hover_data=["developer_id", "date", "estimated_workload_score"],
            labels={
                "interruptions": "Interruptions / Day",
                "errors": "Coding Errors",
                "estimated_workload_category": "Est. Workload",
            },
            opacity=0.75,
        )
        fig_err.update_layout(height=370, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_err, width="stretch")

    # Row 3: Developer Workload Comparison
    st.subheader("Estimated Workload Comparison Across Developers")
    ordered = dev_summary.sort_values("avg_estimated_workload", ascending=False)
    fig_dev_wl = px.bar(
        ordered,
        x="developer_id",
        y="avg_estimated_workload",
        color="avg_estimated_workload",
        color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
        range_color=[20, 70],
        hover_data=["avg_interruptions", "avg_task_switches", "avg_errors"],
        labels={
            "developer_id": "Developer",
            "avg_estimated_workload": "Avg Est. Workload Score (0-100)",
        },
    )
    fig_dev_wl.update_layout(
        height=360,
        yaxis=dict(range=[0, 100]),
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_dev_wl, width="stretch")
