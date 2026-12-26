"""Tests for productivity metrics, division-by-zero safety, and cognitive load."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis import analyze_flow_state
from src.cognitive_load import CognitiveLoadConfig, estimate_cognitive_load
from src.metrics import (
    ProductivityWeights,
    calculate_break_percentage,
    calculate_error_rate,
    calculate_focus_percentage,
    calculate_interruption_rate,
    calculate_productivity_score,
    calculate_task_completion_rate,
    compute_all_metrics,
)


def test_metric_formulas_standard_values() -> None:
    df = pd.DataFrame(
        [
            {
                "developer_id": "DEV_001",
                "date": "2026-09-01",
                "coding_hours": 5.0,
                "focus_hours": 3.0,
                "break_minutes": 48,
                "interruptions": 4,
                "tasks_completed": 4,
                "assigned_tasks": 5,
                "errors": 2,
                "meetings": 1,
                "task_switches": 3,
                "working_hours": 8.0,
            }
        ]
    )
    enriched = compute_all_metrics(df)
    row = enriched.iloc[0]

    assert row["focus_percentage"] == pytest.approx(60.0)
    assert row["task_completion_rate"] == pytest.approx(80.0)
    assert row["interruption_rate"] == pytest.approx(0.5)
    assert row["error_rate"] == pytest.approx(0.4)
    assert row["break_percentage"] == pytest.approx(10.0)

    # Expected productivity: 100 * (0.50*0.80 + 0.35*0.60 + 0.15*(1 - 0.4/2.5))
    expected_score = 100.0 * (0.50 * 0.80 + 0.35 * 0.60 + 0.15 * (1.0 - 0.4 / 2.5))
    assert row["productivity_score"] == pytest.approx(expected_score, abs=0.02)


def test_division_by_zero_and_invalid_numeric_safety() -> None:
    df = pd.DataFrame(
        [
            {
                "developer_id": "DEV_001",
                "date": "2026-09-01",
                "coding_hours": 0.0,
                "focus_hours": 0.0,
                "break_minutes": 30,
                "interruptions": 2,
                "tasks_completed": 0,
                "assigned_tasks": 0,
                "errors": 1,
                "meetings": 0,
                "task_switches": 0,
                "working_hours": 0.0,
            },
            {
                "developer_id": "DEV_002",
                "date": "2026-09-01",
                "coding_hours": np.nan,
                "focus_hours": np.nan,
                "break_minutes": np.nan,
                "interruptions": np.nan,
                "tasks_completed": np.nan,
                "assigned_tasks": np.nan,
                "errors": np.nan,
                "meetings": np.nan,
                "task_switches": np.nan,
                "working_hours": np.nan,
            },
        ]
    )

    assert (calculate_focus_percentage(df) == 0.0).all()
    assert (calculate_task_completion_rate(df) == 0.0).all()
    assert (calculate_interruption_rate(df) == 0.0).all()
    assert (calculate_error_rate(df) == 0.0).all()
    assert (calculate_break_percentage(df) == 0.0).all()

    scores = calculate_productivity_score(df)
    assert scores.notna().all()
    assert np.isfinite(scores).all()


def test_more_coding_hours_alone_does_not_increase_productivity() -> None:
    df = pd.DataFrame(
        [
            {
                "developer_id": "DEV_A",
                "date": "2026-09-01",
                "coding_hours": 4.0,
                "focus_hours": 3.2,   # 80% focus
                "break_minutes": 30,
                "interruptions": 1,
                "tasks_completed": 4,
                "assigned_tasks": 5,  # 80% completion
                "errors": 0,
                "meetings": 1,
                "task_switches": 1,
                "working_hours": 7.0,
            },
            {
                "developer_id": "DEV_B",
                "date": "2026-09-01",
                "coding_hours": 9.0,  # More hours
                "focus_hours": 3.6,   # 40% focus
                "break_minutes": 30,
                "interruptions": 8,
                "tasks_completed": 2,
                "assigned_tasks": 5,  # 40% completion
                "errors": 5,
                "meetings": 2,
                "task_switches": 10,
                "working_hours": 10.0,
            },
        ]
    )
    enriched = compute_all_metrics(df)
    assert enriched.loc[0, "productivity_score"] > enriched.loc[1, "productivity_score"]


def test_custom_productivity_weights() -> None:
    df = pd.DataFrame(
        [
            {
                "developer_id": "DEV_1",
                "date": "2026-09-01",
                "coding_hours": 5.0,
                "focus_hours": 5.0,
                "break_minutes": 30,
                "interruptions": 0,
                "tasks_completed": 1,
                "assigned_tasks": 2,  # 50% completion
                "errors": 0,
                "meetings": 0,
                "task_switches": 0,
                "working_hours": 8.0,
            }
        ]
    )
    focus_heavy = ProductivityWeights(
        task_completion_weight=0.1, focus_weight=0.8, error_penalty_weight=0.1
    )
    comp_heavy = ProductivityWeights(
        task_completion_weight=0.8, focus_weight=0.1, error_penalty_weight=0.1
    )
    s_focus = calculate_productivity_score(df, weights=focus_heavy).iloc[0]
    s_comp = calculate_productivity_score(df, weights=comp_heavy).iloc[0]
    assert s_focus > s_comp


def test_cognitive_load_classification_tiers() -> None:
    df = pd.DataFrame(
        [
            # Low workload
            {
                "developer_id": "DEV_LOW",
                "date": "2026-09-01",
                "coding_hours": 5.0,
                "focus_hours": 4.5,
                "break_minutes": 45,
                "interruptions": 1,
                "tasks_completed": 4,
                "assigned_tasks": 5,
                "errors": 0,
                "meetings": 1,
                "task_switches": 1,
                "working_hours": 8.0,
            },
            # Medium workload
            {
                "developer_id": "DEV_MED",
                "date": "2026-09-01",
                "coding_hours": 5.0,
                "focus_hours": 2.5,
                "break_minutes": 40,
                "interruptions": 6,
                "tasks_completed": 3,
                "assigned_tasks": 5,
                "errors": 4,
                "meetings": 3,
                "task_switches": 8,
                "working_hours": 8.0,
            },
            # High workload
            {
                "developer_id": "DEV_HIGH",
                "date": "2026-09-01",
                "coding_hours": 5.0,
                "focus_hours": 1.0,
                "break_minutes": 30,
                "interruptions": 12,
                "tasks_completed": 1,
                "assigned_tasks": 5,
                "errors": 10,
                "meetings": 6,
                "task_switches": 18,
                "working_hours": 9.0,
            },
        ]
    )
    res = estimate_cognitive_load(df, config=CognitiveLoadConfig())
    assert list(res["estimated_workload_category"]) == ["Low", "Medium", "High"]
    assert (
        res.loc[0, "estimated_workload_score"]
        < res.loc[1, "estimated_workload_score"]
        < res.loc[2, "estimated_workload_score"]
    )


def test_flow_state_session_gating() -> None:
    df_daily = pd.DataFrame(
        [
            {
                "developer_id": "DEV_1",
                "date": "2026-09-01",
                "coding_hours": 5.0,
                "focus_hours": 3.0,
                "break_minutes": 30,
                "interruptions": 2,
                "tasks_completed": 3,
                "assigned_tasks": 4,
                "errors": 1,
                "meetings": 1,
                "task_switches": 2,
                "working_hours": 8.0,
            }
        ]
    )
    res_daily = analyze_flow_state(df_daily)
    assert res_daily.session_data_available is False
    assert res_daily.longest_focus_session_minutes is None
    assert "not included" in res_daily.limitation_note.lower()

    df_session = df_daily.copy()
    df_session["session_duration_minutes"] = [95.0]
    res_session = analyze_flow_state(df_session)
    assert res_session.session_data_available is True
    assert res_session.longest_focus_session_minutes == pytest.approx(95.0)
