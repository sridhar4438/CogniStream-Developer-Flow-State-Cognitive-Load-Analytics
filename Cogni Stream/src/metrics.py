"""Productivity and activity metrics calculations for CogniStream.

All formulas handle zero denominators and missing values safely without raising
ZeroDivisionError or leaking infinities into downstream analytics.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ProductivityWeights:
    """Configurable weights for the composite productivity score (sum to 1.0)."""

    task_completion_weight: float = 0.50
    focus_weight: float = 0.35
    error_penalty_weight: float = 0.15

    def normalized(self) -> tuple[float, float, float]:
        """Return weights normalized to sum to 1.0."""
        total = (
            self.task_completion_weight
            + self.focus_weight
            + self.error_penalty_weight
        )
        if total <= 0:
            raise ValueError("Sum of productivity weights must be positive.")
        return (
            self.task_completion_weight / total,
            self.focus_weight / total,
            self.error_penalty_weight / total,
        )


def safe_divide(
    numerator: pd.Series | np.ndarray | float,
    denominator: pd.Series | np.ndarray | float,
    fill_value: float = 0.0,
) -> pd.Series:
    """Safely divide numerator by denominator, returning fill_value on <=0 or NaN."""
    num = pd.Series(numerator, dtype="float64")
    den = pd.Series(denominator, dtype="float64")
    valid = den.notna() & (den > 0) & num.notna()
    result = pd.Series(fill_value, index=num.index, dtype="float64")
    result.loc[valid] = num.loc[valid] / den.loc[valid]
    return result.replace([np.inf, -np.inf], fill_value).fillna(fill_value)


def calculate_focus_percentage(df: pd.DataFrame) -> pd.Series:
    """Focus Percentage = (Focus Hours / Coding Hours) * 100, bounded [0, 100]."""
    pct = safe_divide(df["focus_hours"], df["coding_hours"], fill_value=0.0) * 100.0
    return pct.clip(lower=0.0, upper=100.0).round(2)


def calculate_task_completion_rate(df: pd.DataFrame) -> pd.Series:
    """Task Completion Rate = (Tasks Completed / Assigned Tasks) * 100, bounded [0, 100]."""
    rate = safe_divide(df["tasks_completed"], df["assigned_tasks"], fill_value=0.0) * 100.0
    return rate.clip(lower=0.0, upper=100.0).round(2)


def calculate_interruption_rate(df: pd.DataFrame) -> pd.Series:
    """Interruption Rate = Interruptions / Working Hours."""
    return safe_divide(df["interruptions"], df["working_hours"], fill_value=0.0).round(3)


def calculate_error_rate(df: pd.DataFrame) -> pd.Series:
    """Error Rate = Errors / Coding Hours."""
    return safe_divide(df["errors"], df["coding_hours"], fill_value=0.0).round(3)


def calculate_break_percentage(df: pd.DataFrame) -> pd.Series:
    """Break Percentage = (Break Minutes / (Working Hours * 60)) * 100, bounded [0, 100]."""
    total_working_minutes = pd.to_numeric(df["working_hours"], errors="coerce") * 60.0
    pct = safe_divide(df["break_minutes"], total_working_minutes, fill_value=0.0) * 100.0
    return pct.clip(lower=0.0, upper=100.0).round(2)


def calculate_productivity_score(
    df: pd.DataFrame,
    weights: ProductivityWeights | None = None,
    error_rate_cap: float = 2.5,
) -> pd.Series:
    """Compute transparent, configurable composite Productivity Score (0-100).

    Formula:
        norm_completion = clip(task_completion_rate / 100, 0, 1)
        norm_focus      = clip(focus_percentage / 100, 0, 1)
        error_quality   = 1 - clip(error_rate / error_rate_cap, 0, 1)

        productivity_score = 100 * (
            w_completion * norm_completion
            + w_focus * norm_focus
            + w_error * error_quality
        )

    Note: Raw coding_hours is intentionally excluded from positive weighting so
    longer hours do not automatically imply higher productivity.
    """
    if error_rate_cap <= 0:
        raise ValueError("error_rate_cap must be positive.")

    w_cfg = weights or ProductivityWeights()
    w_comp, w_focus, w_err = w_cfg.normalized()

    focus_pct = (
        df["focus_percentage"]
        if "focus_percentage" in df.columns
        else calculate_focus_percentage(df)
    )
    comp_rate = (
        df["task_completion_rate"]
        if "task_completion_rate" in df.columns
        else calculate_task_completion_rate(df)
    )
    err_rate = (
        df["error_rate"] if "error_rate" in df.columns else calculate_error_rate(df)
    )

    norm_completion = (comp_rate / 100.0).clip(lower=0.0, upper=1.0)
    norm_focus = (focus_pct / 100.0).clip(lower=0.0, upper=1.0)
    error_quality = 1.0 - (err_rate / error_rate_cap).clip(lower=0.0, upper=1.0)

    score = 100.0 * (
        w_comp * norm_completion + w_focus * norm_focus + w_err * error_quality
    )
    return score.clip(lower=0.0, upper=100.0).round(2)


def compute_all_metrics(
    df: pd.DataFrame,
    weights: ProductivityWeights | None = None,
    error_rate_cap: float = 2.5,
) -> pd.DataFrame:
    """Return a copy of df enriched with all CogniStream productivity metrics."""
    enriched = df.copy()
    enriched["focus_percentage"] = calculate_focus_percentage(enriched)
    enriched["task_completion_rate"] = calculate_task_completion_rate(enriched)
    enriched["interruption_rate"] = calculate_interruption_rate(enriched)
    enriched["error_rate"] = calculate_error_rate(enriched)
    enriched["break_percentage"] = calculate_break_percentage(enriched)
    enriched["productivity_score"] = calculate_productivity_score(
        enriched, weights=weights, error_rate_cap=error_rate_cap
    )
    return enriched
