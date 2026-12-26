"""Tests for data loading, cleaning, imputation, deduplication, and repair."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data_cleaning import clean_dataset
from src.data_loader import DataLoadError, load_dataset
from src.generate_data import REQUIRED_COLUMNS, generate_synthetic_dataset


def _sample_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "developer_id": "DEV_001",
        "date": "2026-09-01",
        "coding_hours": 5.0,
        "focus_hours": 3.5,
        "break_minutes": 45,
        "interruptions": 3,
        "tasks_completed": 4,
        "assigned_tasks": 5,
        "errors": 2,
        "meetings": 2,
        "task_switches": 4,
        "working_hours": 8.0,
    }
    base.update(overrides)
    return base


def test_load_csv_and_excel(tmp_path: Path) -> None:
    df = generate_synthetic_dataset(n_developers=2, n_days=3, seed=7)
    csv_path = tmp_path / "sample.csv"
    xlsx_path = tmp_path / "sample.xlsx"
    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False, engine="openpyxl")

    loaded_csv = load_dataset(csv_path)
    loaded_xlsx = load_dataset(xlsx_path)

    assert list(loaded_csv.columns) == REQUIRED_COLUMNS
    assert len(loaded_csv) == 6
    assert len(loaded_xlsx) == 6


def test_load_invalid_or_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataLoadError):
        load_dataset(tmp_path / "does_not_exist.csv")

    bad_ext = tmp_path / "bad.json"
    bad_ext.write_text("{}", encoding="utf-8")
    with pytest.raises(DataLoadError):
        load_dataset(bad_ext)


def test_clean_dataset_duplicates_and_missing_values(tmp_path: Path) -> None:
    rows = [
        _sample_row(date="2026-09-01", coding_hours=6.0, focus_hours=4.0),
        # Exact duplicate
        _sample_row(date="2026-09-01", coding_hours=6.0, focus_hours=4.0),
        # Same (developer_id, date) key duplicate with a missing value
        _sample_row(date="2026-09-01", coding_hours=5.0, focus_hours=np.nan),
        # Valid second day with missing numeric field to impute
        _sample_row(date="2026-09-02", coding_hours=np.nan, focus_hours=3.0),
        # Invalid date row should be dropped and counted
        _sample_row(date="not-a-date"),
    ]
    raw_df = pd.DataFrame(rows)
    out_csv = tmp_path / "cleaned.csv"
    cleaned_df, report = clean_dataset(raw_df, save_path=out_csv)

    assert out_csv.exists()
    assert report.initial_rows == 5
    assert report.exact_duplicates_removed == 1
    assert report.rows_dropped_missing_keys == 1
    assert report.key_duplicates_removed == 1
    assert report.missing_values_imputed["coding_hours"] == 1
    assert report.final_rows == 2
    assert pd.api.types.is_datetime64_any_dtype(cleaned_df["date"])
    assert cleaned_df["coding_hours"].isna().sum() == 0


def test_clean_dataset_repairs_negative_impossible_and_logical_bounds() -> None:
    rows = [
        _sample_row(
            date="2026-09-01",
            working_hours=30.0,   # impossible > 24 -> clipped to 24
            coding_hours=26.0,    # > 24 and > working_hours -> clipped
            focus_hours=28.0,     # > coding_hours -> repaired
            break_minutes=-15,    # negative -> 0
            interruptions=-2,     # negative -> 0
            assigned_tasks=3,
            tasks_completed=7,    # > assigned_tasks -> repaired to 3
        )
    ]
    cleaned_df, report = clean_dataset(pd.DataFrame(rows))

    row = cleaned_df.iloc[0]
    assert row["working_hours"] == 24.0
    assert row["coding_hours"] <= row["working_hours"]
    assert row["focus_hours"] <= row["coding_hours"]
    assert row["break_minutes"] == 0
    assert row["interruptions"] == 0
    assert row["tasks_completed"] == 3
    assert report.negative_values_clipped["break_minutes"] == 1
    assert report.negative_values_clipped["interruptions"] == 1
    assert "working_hours > 24.0" in report.impossible_values_clipped
    assert "tasks_completed > assigned_tasks" in report.logical_relationships_repaired
