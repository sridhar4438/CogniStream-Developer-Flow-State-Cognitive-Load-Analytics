"""Estimated activity-based cognitive workload analysis module for CogniStream.

IMPORTANT DISCLAIMER:
Cognitive load cannot be directly measured from ordinary software activity logs.
This module computes a transparent, rule-based *estimated workload indicator*
from behavioral signals (interruptions, task switches, error frequency, meeting
load, and reduced focus percentage). It is NOT a clinical, medical, or
psychological measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from src.metrics import calculate_error_rate, calculate_focus_percentage


WORKLOAD_CATEGORIES = ("Low", "Medium", "High")


@dataclass(frozen=True)
class CognitiveLoadConfig:
    """Configurable normalization caps, weights, and classification thresholds."""

    # Normalization reference ceilings (clipped to [0, 1])
    interruptions_cap: float = 12.0
    task_switches_cap: float = 18.0
    error_rate_cap: float = 2.5
    meetings_cap: float = 6.0

    # Component weights (normalized automatically if they do not sum to 1)
    weight_interruptions: float = 0.25
    weight_task_switches: float = 0.25
    weight_error_frequency: float = 0.20
    weight_meetings: float = 0.15
    weight_low_focus: float = 0.15

    # Classification thresholds on 0-100 estimated workload score
    low_threshold: float = 35.0
    high_threshold: float = 60.0

    def normalized_weights(self) -> tuple[float, float, float, float, float]:
        """Return component weights normalized to sum to 1.0."""
        total = (
            self.weight_interruptions
            + self.weight_task_switches
            + self.weight_error_frequency
            + self.weight_meetings
            + self.weight_low_focus
        )
        if total <= 0:
            raise ValueError("Sum of cognitive load weights must be positive.")
        return (
            self.weight_interruptions / total,
            self.weight_task_switches / total,
            self.weight_error_frequency / total,
            self.weight_meetings / total,
            self.weight_low_focus / total,
        )


def estimate_cognitive_load(
    df: pd.DataFrame,
    config: CognitiveLoadConfig | None = None,
) -> pd.DataFrame:
    """Compute estimated workload score (0-100) and Low/Medium/High category.

    Parameters
    ----------
    df : pd.DataFrame
        Developer activity DataFrame (cleaned, optionally already enriched with metrics).
    config : CognitiveLoadConfig | None
        Optional threshold and weight configuration.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with ``estimated_workload_score`` and
        ``estimated_workload_category`` columns added.
    """
    cfg = config or CognitiveLoadConfig()
    if cfg.low_threshold >= cfg.high_threshold:
        raise ValueError("low_threshold must be strictly less than high_threshold.")

    out = df.copy()
    w_int, w_sw, w_err, w_mtg, w_foc = cfg.normalized_weights()

    focus_pct = (
        out["focus_percentage"]
        if "focus_percentage" in out.columns
        else calculate_focus_percentage(out)
    )
    err_rate = (
        out["error_rate"] if "error_rate" in out.columns else calculate_error_rate(out)
    )

    norm_interruptions = (
        pd.to_numeric(out["interruptions"], errors="coerce").fillna(0.0)
        / cfg.interruptions_cap
    ).clip(0.0, 1.0)
    norm_switches = (
        pd.to_numeric(out["task_switches"], errors="coerce").fillna(0.0)
        / cfg.task_switches_cap
    ).clip(0.0, 1.0)
    norm_errors = (err_rate / cfg.error_rate_cap).clip(0.0, 1.0)
    norm_meetings = (
        pd.to_numeric(out["meetings"], errors="coerce").fillna(0.0) / cfg.meetings_cap
    ).clip(0.0, 1.0)
    norm_low_focus = ((100.0 - focus_pct) / 100.0).clip(0.0, 1.0)

    score = 100.0 * (
        w_int * norm_interruptions
        + w_sw * norm_switches
        + w_err * norm_errors
        + w_mtg * norm_meetings
        + w_foc * norm_low_focus
    )
    out["estimated_workload_score"] = score.clip(0.0, 100.0).round(2)

    def _categorize(val: float) -> str:
        if val < cfg.low_threshold:
            return "Low"
        if val < cfg.high_threshold:
            return "Medium"
        return "High"

    out["estimated_workload_category"] = out["estimated_workload_score"].apply(_categorize)
    return out


def summarize_workload_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize counts and percentages across Low, Medium, High estimated categories."""
    if "estimated_workload_category" not in df.columns:
        df = estimate_cognitive_load(df)

    total = max(len(df), 1)
    counts = (
        df["estimated_workload_category"]
        .value_counts()
        .reindex(WORKLOAD_CATEGORIES, fill_value=0)
    )
    summary = pd.DataFrame(
        {
            "category": WORKLOAD_CATEGORIES,
            "records": [int(counts[c]) for c in WORKLOAD_CATEGORIES],
            "percentage": [round((counts[c] / total) * 100.0, 2) for c in WORKLOAD_CATEGORIES],
        }
    )
    return summary


def get_workload_methodology_description(config: CognitiveLoadConfig | None = None) -> str:
    """Return a transparent explanation of the estimated workload model."""
    cfg = config or CognitiveLoadConfig()
    w_int, w_sw, w_err, w_mtg, w_foc = cfg.normalized_weights()
    return (
        "Estimated Workload Score (0-100) is an activity-based heuristic combining "
        f"normalized Interruptions ({w_int:.0%}, cap {cfg.interruptions_cap:g}), "
        f"Task Switches ({w_sw:.0%}, cap {cfg.task_switches_cap:g}), "
        f"Error Rate ({w_err:.0%}, cap {cfg.error_rate_cap:g} errors/hr), "
        f"Meetings ({w_mtg:.0%}, cap {cfg.meetings_cap:g}), and "
        f"Low Focus Share = (100 - Focus%) ({w_foc:.0%}). "
        f"Categories: Low (< {cfg.low_threshold:g}), "
        f"Medium ({cfg.low_threshold:g} to < {cfg.high_threshold:g}), "
        f"High (>= {cfg.high_threshold:g}). "
        "This indicator estimates task-pressure signals from activity logs and is not a "
        "medical or psychological cognitive measurement."
    )
