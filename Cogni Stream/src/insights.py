"""Automated data-backed insights and report generation for CogniStream.

Generates findings and recommendations strictly grounded in computed metrics
from the currently active/filtered dataset.
"""

from __future__ import annotations

from datetime import datetime
import pandas as pd

from src.analysis import (
    compute_activity_summary,
    compute_daily_trends,
    compute_developer_summary,
    prepare_analytics_dataframe,
)
from src.cognitive_load import (
    get_workload_methodology_description,
    summarize_workload_distribution,
)


def _safe_corr(series_a: pd.Series, series_b: pd.Series) -> float | None:
    if len(series_a) < 3:
        return None
    if series_a.std() == 0 or series_b.std() == 0:
        return None
    val = series_a.corr(series_b)
    if pd.isna(val):
        return None
    return round(float(val), 3)


def generate_insights(df: pd.DataFrame) -> dict[str, object]:
    """Derive quantitative findings and data-supported recommendations."""
    if df.empty:
        return {
            "highlights": ["No records match the current selection."],
            "correlations": {},
            "recommendations": [],
        }

    enriched = prepare_analytics_dataframe(df)
    summary = compute_activity_summary(enriched)
    dev_summary = compute_developer_summary(enriched)
    daily = compute_daily_trends(enriched)
    workload_dist = summarize_workload_distribution(enriched)

    highlights: list[str] = []

    # Top & bottom developer by productivity score
    top_prod = dev_summary.iloc[0]
    bot_prod = dev_summary.iloc[-1]
    highlights.append(
        f"Highest average productivity score: {top_prod['developer_id']} "
        f"({top_prod['avg_productivity_score']:.2f}/100 across {int(top_prod['active_days'])} days, "
        f"{top_prod['avg_task_completion_rate']:.1f}% task completion)."
    )
    if len(dev_summary) > 1:
        highlights.append(
            f"Lowest average productivity score: {bot_prod['developer_id']} "
            f"({bot_prod['avg_productivity_score']:.2f}/100, averaging "
            f"{bot_prod['avg_interruptions']:.1f} interruptions/day)."
        )

    # Top developer by focus percentage
    top_focus = dev_summary.sort_values("avg_focus_percentage", ascending=False).iloc[0]
    highlights.append(
        f"Highest average focus percentage: {top_focus['developer_id']} "
        f"({top_focus['avg_focus_percentage']:.1f}% of coding hours spent in uninterrupted focus)."
    )

    # Peak interruption day
    peak_int_day = daily.sort_values("total_interruptions", ascending=False).iloc[0]
    highlights.append(
        f"Highest team interruption day: {pd.Timestamp(peak_int_day['date']).strftime('%Y-%m-%d')} "
        f"({int(peak_int_day['total_interruptions'])} total interruptions, "
        f"avg {peak_int_day['avg_interruptions']:.2f}/developer)."
    )

    # Elevated estimated workload periods
    peak_load_day = daily.sort_values("avg_estimated_workload", ascending=False).iloc[0]
    high_row = workload_dist[workload_dist["category"] == "High"].iloc[0]
    highlights.append(
        f"Estimated workload distribution: {high_row['percentage']:.1f}% High, "
        f"{workload_dist[workload_dist['category'] == 'Medium'].iloc[0]['percentage']:.1f}% Medium, "
        f"{workload_dist[workload_dist['category'] == 'Low'].iloc[0]['percentage']:.1f}% Low. "
        f"Peak daily estimated workload occurred on "
        f"{pd.Timestamp(peak_load_day['date']).strftime('%Y-%m-%d')} "
        f"(avg score {peak_load_day['avg_estimated_workload']:.2f}/100)."
    )

    # Correlations
    corr_focus_int = _safe_corr(enriched["focus_percentage"], enriched["interruptions"])
    corr_int_err = _safe_corr(enriched["interruptions"], enriched["errors"])
    corr_sw_err = _safe_corr(enriched["task_switches"], enriched["errors"])
    corr_focus_prod = _safe_corr(enriched["focus_percentage"], enriched["productivity_score"])
    corr_hours_tasks = _safe_corr(enriched["coding_hours"], enriched["tasks_completed"])

    correlations = {
        "focus_pct_vs_interruptions": corr_focus_int,
        "interruptions_vs_errors": corr_int_err,
        "task_switches_vs_errors": corr_sw_err,
        "focus_pct_vs_productivity": corr_focus_prod,
        "coding_hours_vs_tasks_completed": corr_hours_tasks,
    }

    if corr_focus_int is not None:
        highlights.append(
            f"Correlation between focus percentage and interruptions: r = {corr_focus_int:.3f}."
        )
    if corr_int_err is not None:
        highlights.append(
            f"Correlation between interruptions and coding errors: r = {corr_int_err:.3f}."
        )

    # Data-supported recommendations only
    recommendations: list[str] = []
    if corr_focus_int is not None and corr_focus_int <= -0.25:
        recommendations.append(
            f"Protect uninterrupted coding blocks: higher interruptions correlate negatively with "
            f"focus percentage (r = {corr_focus_int:.3f}). Batching ad-hoc queries or establishing "
            f"quiet focus windows is supported by the observed drop in focus on high-interruption days."
        )
    if corr_int_err is not None and corr_int_err >= 0.25:
        recommendations.append(
            f"Review interruption-heavy sessions during code review: interruptions show a positive "
            f"correlation with coding errors (r = {corr_int_err:.3f})."
        )
    if corr_sw_err is not None and corr_sw_err >= 0.25:
        recommendations.append(
            f"Limit concurrent context switching: task switches positively correlate with errors "
            f"(r = {corr_sw_err:.3f}); grouping related tickets may reduce rework."
        )
    if high_row["percentage"] >= 20.0:
        recommendations.append(
            f"{high_row['percentage']:.1f}% of activity records fall into the High estimated workload "
            f"tier. Consider rebalancing meeting and task-switching load on peak days such as "
            f"{pd.Timestamp(peak_load_day['date']).strftime('%Y-%m-%d')}."
        )
    if not recommendations:
        recommendations.append(
            "Observed correlations and High-workload prevalence are mild in the selected slice; "
            "continue monitoring focus percentage and interruption trends."
        )

    return {
        "summary": summary,
        "highlights": highlights,
        "correlations": correlations,
        "recommendations": recommendations,
    }


def generate_analytical_markdown_report(
    df: pd.DataFrame,
    data_label: str = "Synthetic Developer Activity Dataset",
) -> str:
    """Create a comprehensive Markdown analytical report from the provided DataFrame."""
    enriched = prepare_analytics_dataframe(df)
    insights = generate_insights(enriched)
    summary = insights["summary"]
    dev_summary = compute_developer_summary(enriched)
    workload_dist = summarize_workload_distribution(enriched)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# CogniStream Analytical Summary Report",
        "",
        f"- **Generated:** {generated_at}",
        f"- **Dataset Label:** {data_label}",
        f"- **Developers Analyzed:** {summary['total_developers']}",
        f"- **Total Activity Records:** {summary['total_records']}",
        "",
        "> **Scope Note:** Estimated cognitive workload is an activity-based heuristic "
        "indicator derived from interruptions, task switches, error frequency, meetings, "
        "and focus share. It is not a medical or psychological measurement.",
        "",
        "## 1. Key Performance Indicators",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Average Coding Hours / Day | {summary['avg_coding_hours']:.2f} h |",
        f"| Average Focus Hours / Day | {summary['avg_focus_hours']:.2f} h |",
        f"| Average Working Hours / Day | {summary['avg_working_hours']:.2f} h |",
        f"| Average Break Duration | {summary['avg_break_minutes']:.1f} min |",
        f"| Average Focus Percentage | {summary['avg_focus_percentage']:.2f}% |",
        f"| Average Task Completion Rate | {summary['avg_task_completion_rate']:.2f}% |",
        f"| Average Productivity Score | {summary['avg_productivity_score']:.2f} / 100 |",
        f"| Total Interruptions | {summary['total_interruptions']} |",
        f"| Total Coding Errors | {summary['total_errors']} |",
        f"| Average Estimated Workload Score | {summary['avg_estimated_workload']:.2f} / 100 |",
        "",
        "## 2. Estimated Workload Distribution",
        "",
        "| Category | Records | Share (%) |",
        "| --- | ---: | ---: |",
    ]
    for _, row in workload_dist.iterrows():
        lines.append(
            f"| {row['category']} | {int(row['records'])} | {row['percentage']:.2f}% |"
        )

    lines.extend(
        [
            "",
            f"*{get_workload_methodology_description()}*",
            "",
            "## 3. Top Highlights",
            "",
        ]
    )
    for item in insights["highlights"]:
        lines.append(f"- {item}")

    lines.extend(["", "## 4. Data-Backed Recommendations", ""])
    for rec in insights["recommendations"]:
        lines.append(f"- {rec}")

    lines.extend(
        [
            "",
            "## 5. Developer Performance Summary",
            "",
            "| Developer | Active Days | Avg Coding (h) | Avg Focus (%) | Task Completion (%) | Avg Productivity | Avg Est. Workload |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in dev_summary.iterrows():
        lines.append(
            f"| {row['developer_id']} | {int(row['active_days'])} | "
            f"{row['avg_coding_hours']:.2f} | {row['avg_focus_percentage']:.2f}% | "
            f"{row['avg_task_completion_rate']:.2f}% | {row['avg_productivity_score']:.2f} | "
            f"{row['avg_estimated_workload']:.2f} |"
        )

    return "\n".join(lines)
