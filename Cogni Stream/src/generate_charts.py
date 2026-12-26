"""Generate static publication-grade Matplotlib & Seaborn EDA charts for reports."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from src.analysis import (
    compute_correlation_matrix,
    compute_daily_trends,
    compute_developer_summary,
    prepare_analytics_dataframe,
)
from src.cognitive_load import summarize_workload_distribution
from src.data_loader import load_dataset


PALETTE = {
    "primary": "#2563EB",
    "secondary": "#0EA5E9",
    "accent": "#8B5CF6",
    "low": "#10B981",
    "medium": "#F59E0B",
    "high": "#EF4444",
    "slate": "#334155",
}


def generate_all_charts(
    df: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Render and save EDA and analytical charts to output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    enriched = prepare_analytics_dataframe(df)
    dev_summary = compute_developer_summary(enriched)
    daily = compute_daily_trends(enriched)
    workload_dist = summarize_workload_distribution(enriched)
    corr = compute_correlation_matrix(enriched)

    saved_paths: list[Path] = []

    # 1. Developer Productivity Comparison
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ordered = dev_summary.sort_values("avg_productivity_score", ascending=True)
    colors = [
        PALETTE["primary"] if score >= 55 else PALETTE["secondary"]
        for score in ordered["avg_productivity_score"]
    ]
    ax.barh(ordered["developer_id"], ordered["avg_productivity_score"], color=colors)
    ax.axvline(
        ordered["avg_productivity_score"].mean(),
        color=PALETTE["high"],
        linestyle="--",
        linewidth=1.4,
        label=f"Team Mean ({ordered['avg_productivity_score'].mean():.1f})",
    )
    ax.set_title("Average Productivity Score by Developer (Synthetic Dataset)", fontweight="bold")
    ax.set_xlabel("Productivity Score (0-100)")
    ax.set_ylabel("Developer ID")
    ax.set_xlim(0, 100)
    ax.legend(loc="lower right")
    plt.tight_layout()
    p1 = out_dir / "01_developer_productivity_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Daily Productivity & Focus Trend
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(
        daily["date"],
        daily["avg_productivity_score"],
        marker="o",
        linewidth=2,
        color=PALETTE["primary"],
        label="Avg Productivity Score",
    )
    ax.plot(
        daily["date"],
        daily["avg_focus_percentage"],
        marker="s",
        linewidth=1.8,
        linestyle="--",
        color=PALETTE["low"],
        label="Avg Focus Percentage (%)",
    )
    ax.set_title("Daily Productivity Score vs. Focus Percentage Trend", fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Score / Percentage")
    ax.set_ylim(0, 100)
    ax.legend()
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    p2 = out_dir / "02_daily_productivity_and_focus_trend.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Focus Percentage vs. Interruptions
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.regplot(
        data=enriched,
        x="interruptions",
        y="focus_percentage",
        scatter_kws={"alpha": 0.45, "color": PALETTE["secondary"], "s": 35},
        line_kws={"color": PALETTE["high"], "linewidth": 2},
        ax=ax,
    )
    ax.set_title("Focus Percentage vs. Daily Interruptions", fontweight="bold")
    ax.set_xlabel("Interruptions (count/day)")
    ax.set_ylabel("Focus Percentage (%)")
    plt.tight_layout()
    p3 = out_dir / "03_focus_vs_interruptions.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Estimated Cognitive Workload Distribution
    fig, ax = plt.subplots(figsize=(7.5, 5))
    cat_colors = [PALETTE["low"], PALETTE["medium"], PALETTE["high"]]
    bars = ax.bar(
        workload_dist["category"],
        workload_dist["percentage"],
        color=cat_colors,
        width=0.55,
    )
    for bar, pct, recs in zip(
        bars, workload_dist["percentage"], workload_dist["records"]
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{pct:.1f}%\n({recs} recs)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_title(
        "Estimated Cognitive Workload Distribution (Activity-Based Estimate)",
        fontweight="bold",
    )
    ax.set_xlabel("Estimated Workload Category")
    ax.set_ylabel("Share of Records (%)")
    ax.set_ylim(0, max(workload_dist["percentage"].max() + 14, 70))
    plt.tight_layout()
    p4 = out_dir / "04_estimated_workload_distribution.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix Across Developer Activity & Outcome Metrics", fontweight="bold")
    plt.tight_layout()
    p5 = out_dir / "05_correlation_heatmap.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(p5)

    # 6. Interruptions & Task Switches vs. Coding Errors
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.regplot(
        data=enriched,
        x="interruptions",
        y="errors",
        scatter_kws={"alpha": 0.45, "color": PALETTE["accent"], "s": 30},
        line_kws={"color": PALETTE["high"], "linewidth": 2},
        ax=axes[0],
    )
    axes[0].set_title("Interruptions vs. Coding Errors", fontweight="bold")
    axes[0].set_xlabel("Interruptions")
    axes[0].set_ylabel("Errors")

    sns.regplot(
        data=enriched,
        x="task_switches",
        y="errors",
        scatter_kws={"alpha": 0.45, "color": PALETTE["primary"], "s": 30},
        line_kws={"color": PALETTE["high"], "linewidth": 2},
        ax=axes[1],
    )
    axes[1].set_title("Task Switches vs. Coding Errors", fontweight="bold")
    axes[1].set_xlabel("Task Switches")
    axes[1].set_ylabel("Errors")
    plt.tight_layout()
    p6 = out_dir / "06_interruptions_switches_vs_errors.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved_paths.append(p6)

    return saved_paths


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    cleaned = load_dataset(project_root / "data" / "processed" / "cleaned_data.csv")
    charts = generate_all_charts(cleaned, project_root / "reports" / "charts")
    for path in charts:
        print(f"Saved chart: {path}")
