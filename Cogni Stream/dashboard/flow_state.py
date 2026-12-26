"""Flow-State Analysis page for CogniStream."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analysis import analyze_flow_state


def render(df: pd.DataFrame) -> None:
    """Render Page 3: Flow-State Analysis."""
    st.header("Flow-State & Focus Analysis")
    st.caption(
        "Analyze uninterrupted coding focus, interruption frequency, and "
        "developer-level focus consistency."
    )

    if df.empty:
        st.warning("No records match the active filters.")
        return

    flow = analyze_flow_state(df)

    # Top KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Focus Hours", f"{flow.total_focus_hours:,.1f} h")
    c2.metric("Avg Focus Hours / Day", f"{flow.avg_focus_hours:.2f} h")
    c3.metric("Avg Focus Percentage", f"{flow.avg_focus_percentage:.1f}%")
    c4.metric(
        "Avg Interruptions / Day",
        f"{flow.avg_interruptions:.2f}",
        help=f"Mean interruption rate: {flow.avg_interruption_rate:.2f} per working hour.",
    )

    # Session-level metrics ONLY if dataset supports them
    if flow.session_data_available:
        st.subheader("Session-Level Focus Metrics")
        s1, s2, s3 = st.columns(3)
        s1.metric(
            "Longest Uninterrupted Session",
            f"{flow.longest_focus_session_minutes:.1f} min"
            if flow.longest_focus_session_minutes is not None
            else "N/A",
        )
        s2.metric(
            "Average Focus Session Duration",
            f"{flow.avg_focus_session_minutes:.1f} min"
            if flow.avg_focus_session_minutes is not None
            else "N/A",
        )
        s3.metric(
            "Most Productive Window",
            flow.most_productive_period or "N/A (requires session_start)",
        )
    else:
        st.info(f"**Session Granularity Note:** {flow.limitation_note}")

    st.divider()

    # Daily focus trends
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Daily Focus Hours & Percentage Trend")
        daily = flow.daily_focus_trends
        fig_daily = go.Figure()
        fig_daily.add_trace(
            go.Bar(
                x=daily["date"],
                y=daily["avg_focus_hours"],
                name="Avg Focus Hours",
                marker_color="#0EA5E9",
                opacity=0.65,
            )
        )
        fig_daily.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["avg_focus_percentage"],
                name="Avg Focus %",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#10B981", width=2.5),
            )
        )
        fig_daily.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=20, b=20),
            yaxis=dict(title="Focus Hours"),
            yaxis2=dict(
                title="Focus %",
                overlaying="y",
                side="right",
                range=[0, 100],
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_daily, width="stretch")

    with col_right:
        st.subheader("Developer-Wise Focus Comparison")
        dev_focus = flow.developer_focus_comparison.sort_values(
            "avg_focus_percentage", ascending=True
        )
        fig_dev = px.bar(
            dev_focus,
            x="avg_focus_percentage",
            y="developer_id",
            orientation="h",
            color="avg_focus_percentage",
            color_continuous_scale="Teal",
            hover_data=["total_focus_hours", "avg_interruptions"],
            labels={
                "avg_focus_percentage": "Avg Focus Percentage (%)",
                "developer_id": "Developer",
            },
        )
        fig_dev.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=20, b=20),
            coloraxis_showscale=False,
            xaxis=dict(range=[0, 100]),
        )
        st.plotly_chart(fig_dev, width="stretch")

    # Focus vs Interruption relationship
    st.subheader(
        f"Focus Percentage vs. Interruptions (Pearson r = {flow.focus_interruption_correlation:.3f})"
    )
    fig_rel = px.scatter(
        df,
        x="interruptions",
        y="focus_percentage",
        color="task_switches",
        color_continuous_scale="YlOrRd",
        hover_data=["developer_id", "date", "focus_hours", "coding_hours"],
        labels={
            "interruptions": "Daily Interruptions",
            "focus_percentage": "Focus Percentage (%)",
            "task_switches": "Task Switches",
        },
        opacity=0.75,
    )
    if len(df) >= 2 and df["interruptions"].std() > 0:
        slope, intercept = np.polyfit(df["interruptions"], df["focus_percentage"], 1)
        x_vals = np.linspace(df["interruptions"].min(), df["interruptions"].max(), 50)
        fig_rel.add_trace(
            go.Scatter(
                x=x_vals,
                y=np.clip(slope * x_vals + intercept, 0, 100),
                mode="lines",
                name="Trendline",
                line=dict(color="#EF4444", width=2.5),
            )
        )
    fig_rel.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_rel, width="stretch")
