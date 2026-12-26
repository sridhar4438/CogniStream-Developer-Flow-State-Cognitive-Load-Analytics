"""Overview page for CogniStream – Developer Analytics Platform."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import pandas as pd

from src.analysis import (
    compute_activity_summary,
    compute_daily_trends,
    compute_developer_summary,
)
from src.cognitive_load import summarize_workload_distribution


COLOR_PRIMARY = "#2563EB"
COLOR_SECONDARY = "#0EA5E9"
COLOR_WORKLOAD = {"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"}


def render(df: pd.DataFrame) -> None:
    """Render Page 1: Executive Overview."""
    st.header("Executive Overview")
    st.caption(
        "High-level team activity, focus quality, productivity score, and "
        "estimated workload indicators across the selected filters."
    )

    if df.empty:
        st.warning("No records match the active filters. Try resetting filters in the sidebar.")
        return

    summary = compute_activity_summary(df)
    daily = compute_daily_trends(df)
    dev_summary = compute_developer_summary(df)
    workload_dist = summarize_workload_distribution(df)

    # 6 KPI Cards
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(
        "Total Developers",
        f"{summary['total_developers']}",
        help="Unique developers present in the filtered slice.",
    )
    c2.metric(
        "Total Records",
        f"{summary['total_records']:,}",
        help="Daily developer activity entries after filtering.",
    )
    c3.metric(
        "Avg Productivity Score",
        f"{summary['avg_productivity_score']:.1f} / 100",
        help="Composite score: 50% Task Completion + 35% Focus % + 15% Error Quality.",
    )
    c4.metric(
        "Avg Focus Percentage",
        f"{summary['avg_focus_percentage']:.1f}%",
        help="Average share of coding hours spent in uninterrupted focus.",
    )
    c5.metric(
        "Total Interruptions",
        f"{summary['total_interruptions']:,}",
        help="Sum of logged interruptions across all filtered records.",
    )
    c6.metric(
        "Avg Est. Workload",
        f"{summary['avg_estimated_workload']:.1f} / 100",
        help="Activity-based estimated workload indicator (not a clinical measure).",
    )

    st.divider()

    # Row 1: Daily Productivity Trend + Developer Performance Comparison
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Daily Productivity Trend")
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["avg_productivity_score"],
                mode="lines+markers",
                name="Avg Productivity Score",
                line=dict(color=COLOR_PRIMARY, width=2.5),
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["avg_focus_percentage"],
                mode="lines",
                name="Avg Focus %",
                line=dict(color="#10B981", width=2, dash="dash"),
            )
        )
        fig_trend.update_layout(
            height=370,
            margin=dict(l=20, r=20, t=20, b=20),
            yaxis=dict(title="Score / Percentage (0-100)", range=[0, 100]),
            xaxis=dict(title="Date"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_trend, width="stretch")

    with col_right:
        st.subheader("Developer Performance Comparison")
        ordered_dev = dev_summary.sort_values("avg_productivity_score", ascending=True)
        fig_dev = px.bar(
            ordered_dev,
            x="avg_productivity_score",
            y="developer_id",
            orientation="h",
            color="avg_productivity_score",
            color_continuous_scale="Blues",
            labels={
                "avg_productivity_score": "Avg Productivity Score",
                "developer_id": "Developer",
            },
            hover_data=["avg_focus_percentage", "avg_task_completion_rate", "avg_errors"],
        )
        fig_dev.update_layout(
            height=370,
            margin=dict(l=20, r=20, t=20, b=20),
            coloraxis_showscale=False,
            xaxis=dict(range=[0, 100]),
        )
        st.plotly_chart(fig_dev, width="stretch")

    # Row 2: Focus vs Coding Hours + Estimated Workload Distribution
    col_left2, col_right2 = st.columns(2)

    with col_left2:
        st.subheader("Focus Hours vs. Coding Hours")
        fig_scatter = px.scatter(
            df,
            x="coding_hours",
            y="focus_hours",
            color="estimated_workload_category",
            color_discrete_map=COLOR_WORKLOAD,
            category_orders={"estimated_workload_category": ["Low", "Medium", "High"]},
            hover_data=["developer_id", "date", "interruptions", "productivity_score"],
            labels={
                "coding_hours": "Coding Hours",
                "focus_hours": "Focus Hours",
                "estimated_workload_category": "Est. Workload",
            },
            opacity=0.75,
        )
        max_h = float(max(df["coding_hours"].max(), 1.0))
        fig_scatter.add_trace(
            go.Scatter(
                x=[0, max_h],
                y=[0, max_h],
                mode="lines",
                name="100% Focus Line",
                line=dict(color="#94A3B8", dash="dot"),
            )
        )
        fig_scatter.update_layout(height=370, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_scatter, width="stretch")

    with col_right2:
        st.subheader("Estimated Workload Distribution")
        fig_wl = px.pie(
            workload_dist,
            names="category",
            values="records",
            color="category",
            color_discrete_map=COLOR_WORKLOAD,
            hole=0.45,
        )
        fig_wl.update_traces(textposition="inside", textinfo="percent+label")
        fig_wl.update_layout(
            height=370,
            margin=dict(l=20, r=20, t=20, b=20),
            annotations=[
                dict(
                    text="Est.<br>Workload",
                    x=0.5,
                    y=0.5,
                    font_size=13,
                    showarrow=False,
                )
            ],
        )
        st.plotly_chart(fig_wl, width="stretch")
