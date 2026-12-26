"""Exploratory data analysis and flow-state analysis module for CogniStream.

Note on Flow-State Scope:
Daily activity logs do not include timestamped session boundaries. Therefore,
session-specific metrics (longest uninterrupted session, average session duration,
and time-of-day productivity windows) are only computed when session columns
(``session_start``/``session_end`` or ``session_duration_minutes``) are present.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd

from src.cognitive_load import estimate_cognitive_load
from src.metrics import compute_all_metrics


@dataclass
class FlowStateAnalysisResult:
    """Structured flow-state and focus metrics with session capability flags."""

    total_focus_hours: float
    avg_focus_hours: float
    avg_focus_percentage: float
    avg_interruptions: float
    avg_interruption_rate: float
    focus_interruption_correlation: float
    session_data_available: bool
    longest_focus_session_minutes: float | None = None
    avg_focus_session_minutes: float | None = None
    most_productive_period: str | None = None
    limitation_note: str = ""
    daily_focus_trends: pd.DataFrame = field(default_factory=pd.DataFrame)
    developer_focus_comparison: pd.DataFrame = field(default_factory=pd.DataFrame)


def prepare_analytics_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure date typing and attach all productivity & estimated workload columns."""
    enriched = df.copy()
    enriched["date"] = pd.to_datetime(enriched["date"])
    enriched = compute_all_metrics(enriched)
    enriched = estimate_cognitive_load(enriched)
    return enriched


def compute_activity_summary(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute high-level team activity and productivity KPIs."""
    enriched = prepare_analytics_dataframe(df) if "productivity_score" not in df.columns else df
    return {
        "total_developers": int(enriched["developer_id"].nunique()),
        "total_records": int(len(enriched)),
        "total_coding_hours": round(float(enriched["coding_hours"].sum()), 2),
        "avg_coding_hours": round(float(enriched["coding_hours"].mean()), 2),
        "total_focus_hours": round(float(enriched["focus_hours"].sum()), 2),
        "avg_focus_hours": round(float(enriched["focus_hours"].mean()), 2),
        "avg_working_hours": round(float(enriched["working_hours"].mean()), 2),
        "avg_break_minutes": round(float(enriched["break_minutes"].mean()), 2),
        "total_interruptions": int(enriched["interruptions"].sum()),
        "avg_interruptions": round(float(enriched["interruptions"].mean()), 2),
        "total_tasks_completed": int(enriched["tasks_completed"].sum()),
        "total_assigned_tasks": int(enriched["assigned_tasks"].sum()),
        "avg_task_completion_rate": round(float(enriched["task_completion_rate"].mean()), 2),
        "avg_focus_percentage": round(float(enriched["focus_percentage"].mean()), 2),
        "avg_productivity_score": round(float(enriched["productivity_score"].mean()), 2),
        "total_errors": int(enriched["errors"].sum()),
        "avg_errors": round(float(enriched["errors"].mean()), 2),
        "avg_estimated_workload": round(
            float(enriched["estimated_workload_score"].mean()), 2
        ),
    }


def compute_developer_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate activity, productivity, focus, and estimated workload per developer."""
    enriched = prepare_analytics_dataframe(df) if "productivity_score" not in df.columns else df
    grouped = (
        enriched.groupby("developer_id", as_index=False)
        .agg(
            active_days=("date", "nunique"),
            total_coding_hours=("coding_hours", "sum"),
            avg_coding_hours=("coding_hours", "mean"),
            total_focus_hours=("focus_hours", "sum"),
            avg_focus_hours=("focus_hours", "mean"),
            avg_focus_percentage=("focus_percentage", "mean"),
            total_tasks_completed=("tasks_completed", "sum"),
            total_assigned_tasks=("assigned_tasks", "sum"),
            avg_task_completion_rate=("task_completion_rate", "mean"),
            total_interruptions=("interruptions", "sum"),
            avg_interruptions=("interruptions", "mean"),
            avg_task_switches=("task_switches", "mean"),
            total_errors=("errors", "sum"),
            avg_errors=("errors", "mean"),
            avg_error_rate=("error_rate", "mean"),
            avg_productivity_score=("productivity_score", "mean"),
            avg_estimated_workload=("estimated_workload_score", "mean"),
        )
        .sort_values("avg_productivity_score", ascending=False)
        .reset_index(drop=True)
    )
    numeric_cols = grouped.select_dtypes(include="number").columns
    grouped[numeric_cols] = grouped[numeric_cols].round(2)
    return grouped


def compute_daily_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily team averages and totals across all active developers."""
    enriched = prepare_analytics_dataframe(df) if "productivity_score" not in df.columns else df
    daily = (
        enriched.groupby("date", as_index=False)
        .agg(
            active_developers=("developer_id", "nunique"),
            avg_coding_hours=("coding_hours", "mean"),
            avg_focus_hours=("focus_hours", "mean"),
            avg_focus_percentage=("focus_percentage", "mean"),
            avg_productivity_score=("productivity_score", "mean"),
            avg_task_completion_rate=("task_completion_rate", "mean"),
            total_interruptions=("interruptions", "sum"),
            avg_interruptions=("interruptions", "mean"),
            avg_task_switches=("task_switches", "mean"),
            total_errors=("errors", "sum"),
            avg_errors=("errors", "mean"),
            avg_estimated_workload=("estimated_workload_score", "mean"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    numeric_cols = daily.select_dtypes(include="number").columns
    daily[numeric_cols] = daily[numeric_cols].round(2)
    return daily


def analyze_flow_state(df: pd.DataFrame) -> FlowStateAnalysisResult:
    """Analyze focus time, interruption impact, and session metrics when supported."""
    enriched = prepare_analytics_dataframe(df) if "focus_percentage" not in df.columns else df

    has_session_duration = "session_duration_minutes" in enriched.columns
    has_session_bounds = (
        "session_start" in enriched.columns and "session_end" in enriched.columns
    )
    session_available = has_session_duration or has_session_bounds

    longest_session: float | None = None
    avg_session: float | None = None
    best_period: str | None = None
    limitation_note = ""

    if session_available:
        if has_session_duration:
            durations = pd.to_numeric(
                enriched["session_duration_minutes"], errors="coerce"
            ).dropna()
        else:
            start_ts = pd.to_datetime(enriched["session_start"], errors="coerce")
            end_ts = pd.to_datetime(enriched["session_end"], errors="coerce")
            durations = ((end_ts - start_ts).dt.total_seconds() / 60.0).dropna()
            durations = durations[durations >= 0]

        if not durations.empty:
            longest_session = round(float(durations.max()), 2)
            avg_session = round(float(durations.mean()), 2)

        if has_session_bounds:
            start_ts = pd.to_datetime(enriched["session_start"], errors="coerce")
            hours = start_ts.dt.hour
            if hours.notna().any():
                buckets = pd.cut(
                    hours,
                    bins=[-1, 11, 16, 23],
                    labels=["Morning (00:00-11:59)", "Afternoon (12:00-16:59)", "Evening (17:00-23:59)"],
                )
                period_scores = enriched.groupby(buckets, observed=True)["focus_hours"].mean()
                if not period_scores.empty:
                    best_period = str(period_scores.idxmax())
    else:
        limitation_note = (
            "Session-level timestamps are not included in this daily activity dataset. "
            "Longest uninterrupted session, average session duration, and time-of-day "
            "productivity windows are omitted rather than invented. Supplying columns "
            "('session_start', 'session_end') or 'session_duration_minutes' enables them."
        )

    corr_val = 0.0
    if len(enriched) > 1 and enriched["interruptions"].std() > 0 and enriched["focus_percentage"].std() > 0:
        corr_val = round(
            float(enriched["focus_percentage"].corr(enriched["interruptions"])), 3
        )

    daily_focus = compute_daily_trends(enriched)[
        ["date", "avg_focus_hours", "avg_focus_percentage", "avg_interruptions", "total_interruptions"]
    ]
    dev_focus = (
        compute_developer_summary(enriched)[
            ["developer_id", "total_focus_hours", "avg_focus_hours", "avg_focus_percentage", "avg_interruptions"]
        ]
        .sort_values("avg_focus_percentage", ascending=False)
        .reset_index(drop=True)
    )

    return FlowStateAnalysisResult(
        total_focus_hours=round(float(enriched["focus_hours"].sum()), 2),
        avg_focus_hours=round(float(enriched["focus_hours"].mean()), 2),
        avg_focus_percentage=round(float(enriched["focus_percentage"].mean()), 2),
        avg_interruptions=round(float(enriched["interruptions"].mean()), 2),
        avg_interruption_rate=round(float(enriched["interruption_rate"].mean()), 3),
        focus_interruption_correlation=corr_val,
        session_data_available=session_available,
        longest_focus_session_minutes=longest_session,
        avg_focus_session_minutes=avg_session,
        most_productive_period=best_period,
        limitation_note=limitation_note,
        daily_focus_trends=daily_focus,
        developer_focus_comparison=dev_focus,
    )


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix across key activity and outcome columns."""
    enriched = prepare_analytics_dataframe(df) if "productivity_score" not in df.columns else df
    cols = [
        "coding_hours",
        "focus_hours",
        "focus_percentage",
        "interruptions",
        "task_switches",
        "meetings",
        "tasks_completed",
        "task_completion_rate",
        "errors",
        "error_rate",
        "productivity_score",
        "estimated_workload_score",
    ]
    available = [c for c in cols if c in enriched.columns]
    return enriched[available].corr().round(3)
