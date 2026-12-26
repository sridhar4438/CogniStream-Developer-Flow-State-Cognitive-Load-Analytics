"""Tests for schema validation, anomaly detection, IQR outliers, and synthetic data."""

from __future__ import annotations

import pandas as pd

from src.data_validation import detect_outliers_iqr, validate_dataset, validate_schema
from src.generate_data import generate_synthetic_dataset


def test_synthetic_dataset_invariants() -> None:
    df = generate_synthetic_dataset(n_developers=15, n_days=35, seed=42)
    assert len(df) == 15 * 35
    assert df["developer_id"].nunique() == 15
    assert df["date"].nunique() >= 30
    assert df.duplicated(subset=["developer_id", "date"]).sum() == 0
    assert (df["focus_hours"] <= df["coding_hours"]).all()
    assert (df["coding_hours"] <= df["working_hours"]).all()
    assert (df["tasks_completed"] <= df["assigned_tasks"]).all()

    validation = validate_dataset(df)
    assert validation.is_valid is True
    assert not validation.errors
    assert not validation.logical_violations
    assert not validation.negative_values_by_col


def test_validate_schema_missing_columns_and_empty_df() -> None:
    empty_df = pd.DataFrame()
    ok, missing = validate_schema(empty_df)
    assert ok is False
    assert len(missing) > 0

    partial_df = pd.DataFrame([{"developer_id": "DEV_1", "date": "2026-09-01"}])
    res = validate_dataset(partial_df)
    assert res.is_valid is False
    assert "focus_hours" in res.missing_columns


def test_validate_detects_negatives_logical_violations_and_non_numeric() -> None:
    bad_df = pd.DataFrame(
        [
            {
                "developer_id": "DEV_001",
                "date": "2026-09-01",
                "coding_hours": 4.0,
                "focus_hours": 6.0,      # logical violation (> coding_hours)
                "break_minutes": -10,    # negative
                "interruptions": "abc",  # invalid numeric
                "tasks_completed": 5,
                "assigned_tasks": 3,     # logical violation (> assigned_tasks)
                "errors": 1,
                "meetings": 1,
                "task_switches": 2,
                "working_hours": 26.0,   # impossible (> 24)
            }
        ]
    )
    res = validate_dataset(bad_df)
    assert res.is_valid is True  # Recoverable via cleaning pipeline
    assert res.negative_values_by_col["break_minutes"] == 1
    assert res.invalid_numeric_by_col["interruptions"] == 1
    assert res.impossible_values_by_rule["working_hours > 24"] == 1
    assert res.logical_violations["focus_hours > coding_hours"] == 1
    assert res.logical_violations["tasks_completed > assigned_tasks"] == 1


def test_iqr_outlier_detection() -> None:
    df = pd.DataFrame({"interruptions": [1, 2, 2, 3, 2, 3, 2, 1, 50]})
    counts, mask = detect_outliers_iqr(df, columns=["interruptions"])
    assert counts["interruptions"] == 1
    assert bool(mask.iloc[-1]) is True
