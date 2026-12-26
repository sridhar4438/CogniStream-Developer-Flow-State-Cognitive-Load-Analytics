"""Productivity Analysis page for CogniStream."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analysis import compute_daily_trends, compute_developer_summary


def render(df: pd.DataFrame) -> None:
    """Render Page 2: Productivity Analysis."""
    st.header("Productivity Analysis")
    st.caption(
        "Compare developer delivery, task completion rates, coding hours, "
        "error frequency, and composite productivity scores."
    )

    if df.empty:
        st.warning("No records match the active filters.")
        return

    dev_summary = compute_developer_summary(df)
    daily = compute_daily_trends(df)

    # Top and bottom performers
    top_count = min(3, len(dev_summary))
    top_devs = dev_summary.head(top_count)
    bottom_devs = dev_summary.tail(top_count).sort_values("avg_productivity_score", ascending=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Top Performers (by Productivity Score)")
        st.dataframe(
            top_devs[
                [
                    "developer_id",
                    "avg_productivity_score",
                    "avg_task_completion_rate",
                    "avg_focus_percentage",
                    "avg_error_rate",
                ]
            ].rename(
                columns={
                    "developer_id": "Developer",
                    "avg_productivity_score": "Productivity",
                    "avg_task_completion_rate": "Completion %",
                    "avg_focus_percentage": "Focus %",
                    "avg_error_rate": "Errors/Hr",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with c2:
        st.subheader("Bottom Performers (by Productivity Score)")
        st.dataframe(
            bottom_devs[
                [
                    "developer_id",
                    "avg_productivity_score",
                    "avg_task_completion_rate",
                    "avg_focus_percentage",
                    "avg_error_rate",
                ]
            ].rename(
                columns={
                    "developer_id": "Developer",
                    "avg_productivity_score": "Productivity",
                    "avg_task_completion_rate": "Completion %",
                    "avg_focus_percentage": "Focus %",
                    "avg_error_rate": "Errors/Hr",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    st.divider()

    # Developer-wise productivity & task completion rate
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Developer-Wise Productivity & Task Completion")
        melted = dev_summary.melt(
            id_vars="developer_id",
            value_vars=["avg_productivity_score", "avg_task_completion_rate"],
            var_name="Metric",
            value_name="Value",
        )
        melted["Metric"] = melted["Metric"].replace(
            {
                "avg_productivity_score": "Productivity Score",
                "avg_task_completion_rate": "Task Completion Rate (%)",
            }
        )
        fig_prod = px.bar(
            melted,
            x="developer_id",
            y="Value",
            color="Metric",
            barmode="group",
            color_discrete_map={
                "Productivity Score": "#2563EB",
                "Task Completion Rate (%)": "#0EA5E9",
            },
            labels={"developer_id": "Developer", "Value": "Score / %"},
        )
        fig_prod.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=20, b=20),
            yaxis=dict(range=[0, 100]),
        )
        st.plotly_chart(fig_prod, width="stretch")

    with col2:
        st.subheader("Coding Hours vs. Tasks Completed")
        fig_hours = px.scatter(
            df,
            x="coding_hours",
            y="tasks_completed",
            color="productivity_score",
            color_continuous_scale="Viridis",
            hover_data=["developer_id", "date", "assigned_tasks", "focus_percentage"],
            labels={
                "coding_hours": "Coding Hours",
                "tasks_completed": "Tasks Completed",
                "productivity_score": "Productivity",
            },
            opacity=0.75,
        )
        if len(df) >= 2 and df["coding_hours"].std() > 0:
            slope, intercept = np.polyfit(df["coding_hours"], df["tasks_completed"], 1)
            x_line = np.linspace(df["coding_hours"].min(), df["coding_hours"].max(), 50)
            fig_hours.add_trace(
                go.Scatter(
                    x=x_line,
                    y=slope * x_line + intercept,
                    mode="lines",
                    name="Linear Trend",
                    line=dict(color="#EF4444", width=2),
                )
            )
        fig_hours.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_hours, width="stretch")

    # Coding hours comparison + Error frequency
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Average Coding vs. Focus Hours per Developer")
        fig_hrs = px.bar(
            dev_summary.sort_values("avg_coding_hours", ascending=False),
            x="developer_id",
            y=["avg_coding_hours", "avg_focus_hours"],
            barmode="group",
            color_discrete_map={
                "avg_coding_hours": "#64748B",
                "avg_focus_hours": "#10B981",
            },
            labels={"value": "Hours / Day", "developer_id": "Developer", "variable": "Metric"},
        )
        fig_hrs.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_hrs, width="stretch")

    with col4:
        st.subheader("Error Frequency by Developer & Daily Trend")
        fig_err = px.bar(
            dev_summary.sort_values("avg_errors", ascending=False),
            x="developer_id",
            y="avg_errors",
            color="avg_error_rate",
            color_continuous_scale="Reds",
            labels={
                "developer_id": "Developer",
                "avg_errors": "Avg Errors / Day",
                "avg_error_rate": "Errors / Coding Hr",
            },
        )
        fig_err.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_err, width="stretch")

    st.subheader("Daily Productivity & Task Completion Trends")
    fig_daily = go.Figure()
    fig_daily.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["avg_productivity_score"],
            mode="lines+markers",
            name="Avg Productivity Score",
            line=dict(color="#2563EB", width=2.5),
        )
    )
    fig_daily.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["avg_task_completion_rate"],
            mode="lines",
            name="Avg Task Completion Rate (%)",
            line=dict(color="#8B5CF6", width=2, dash="dot"),
        )
    )
    fig_daily.update_layout(
        height=340,
        margin=dict(l=20, r=20, t=20, b=20),
        yaxis=dict(range=[0, 100], title="Score / Rate (%)"),
        xaxis=dict(title="Date"),
    )
    st.plotly_chart(fig_daily, width="stretch")
