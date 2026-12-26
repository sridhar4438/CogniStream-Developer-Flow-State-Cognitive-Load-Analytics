"""Data cleaning and preprocessing pipeline for CogniStream.

Preserves data integrity by repairing bounded anomalies, imputing sparse missing
values transparently, removing duplicate keys, flagging IQR outliers without
silently discarding valid records, and reporting exact row counts affected by
every step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd

from src.data_validation import (
    INTEGER_COLUMNS,
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
    detect_outliers_iqr,
    validate_schema,
)


@dataclass
class CleaningReport:
    """Detailed audit trail of every preprocessing action and affected row counts."""

    initial_rows: int
    final_rows: int = 0
    rows_dropped_missing_keys: int = 0
    exact_duplicates_removed: int = 0
    key_duplicates_removed: int = 0
    missing_values_imputed: dict[str, int] = field(default_factory=dict)
    negative_values_clipped: dict[str, int] = field(default_factory=dict)
    impossible_values_clipped: dict[str, int] = field(default_factory=dict)
    logical_relationships_repaired: dict[str, int] = field(default_factory=dict)
    iqr_outliers_flagged: dict[str, int] = field(default_factory=dict)
    total_rows_flagged_outlier: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Convert cleaning report to a plain dictionary for UI/JSON/reporting."""
        return {
            "initial_rows": self.initial_rows,
            "final_rows": self.final_rows,
            "total_rows_removed": self.initial_rows - self.final_rows,
            "rows_dropped_missing_keys": self.rows_dropped_missing_keys,
            "exact_duplicates_removed": self.exact_duplicates_removed,
            "key_duplicates_removed": self.key_duplicates_removed,
            "missing_values_imputed": self.missing_values_imputed,
            "negative_values_clipped": self.negative_values_clipped,
            "impossible_values_clipped": self.impossible_values_clipped,
            "logical_relationships_repaired": self.logical_relationships_repaired,
            "iqr_outliers_flagged": self.iqr_outliers_flagged,
            "total_rows_flagged_outlier": self.total_rows_flagged_outlier,
            "notes": self.notes,
        }

    def to_markdown(self) -> str:
        """Render a human-readable Markdown summary of data quality operations."""
        lines = [
            "### Data Quality & Cleaning Summary",
            f"- **Initial rows:** {self.initial_rows}",
            f"- **Final cleaned rows:** {self.final_rows}",
            f"- **Rows removed (missing/invalid keys):** {self.rows_dropped_missing_keys}",
            f"- **Exact duplicate rows removed:** {self.exact_duplicates_removed}",
            f"- **Duplicate (developer_id, date) rows removed:** {self.key_duplicates_removed}",
            f"- **Missing numeric values imputed:** {self.missing_values_imputed or 'None'}",
            f"- **Negative values clipped to 0:** {self.negative_values_clipped or 'None'}",
            f"- **Impossible physical values clipped:** {self.impossible_values_clipped or 'None'}",
            f"- **Logical relationships repaired:** {self.logical_relationships_repaired or 'None'}",
            f"- **IQR outliers flagged (retained, not dropped):** {self.iqr_outliers_flagged or 'None'} "
            f"({self.total_rows_flagged_outlier} rows)",
        ]
        if self.notes:
            lines.append("- **Notes:** " + "; ".join(self.notes))
        return "\n".join(lines)


def clean_dataset(
    df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean and standardize a raw developer activity DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw input DataFrame.
    save_path : str | Path | None
        Optional CSV output path for the cleaned dataset.

    Returns
    -------
    tuple[pd.DataFrame, CleaningReport]
        Cleaned DataFrame sorted by developer_id and date, plus detailed report.
    """
    work = df.copy()
    work.columns = [str(c).strip().lower() for c in work.columns]

    schema_ok, missing_cols = validate_schema(work)
    if not schema_ok:
        raise ValueError(
            f"Dataset failed schema validation. Missing columns: {missing_cols}; rows={len(work)}"
        )

    report = CleaningReport(initial_rows=len(work))

    # 1. Remove exact duplicate rows first
    before = len(work)
    work = work.drop_duplicates().reset_index(drop=True)
    report.exact_duplicates_removed = before - len(work)

    # 2. Standardize developer_id and convert date column to datetime
    work["developer_id"] = (
        work["developer_id"]
        .astype(str)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan, "NaN": np.nan})
    )
    work["date"] = pd.to_datetime(work["date"], errors="coerce")

    # Drop rows without valid developer_id or valid date
    before = len(work)
    work = work.dropna(subset=["developer_id", "date"]).reset_index(drop=True)
    report.rows_dropped_missing_keys = before - len(work)

    if work.empty:
        raise ValueError("All rows were dropped due to missing developer_id or invalid dates.")

    # 3. Remove duplicate (developer_id, date) combinations, keeping the most complete row
    work["_non_null_score"] = work[NUMERIC_COLUMNS].notna().sum(axis=1)
    work = work.sort_values(
        by=["developer_id", "date", "_non_null_score"],
        ascending=[True, True, False],
    )
    before = len(work)
    work = work.drop_duplicates(subset=["developer_id", "date"], keep="first").reset_index(drop=True)
    work = work.drop(columns=["_non_null_score"])
    report.key_duplicates_removed = before - len(work)

    # 4. Coerce numeric columns and impute missing values with developer median -> global median
    for col in NUMERIC_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce")
        missing_count = int(work[col].isna().sum())
        if missing_count > 0:
            dev_medians = work.groupby("developer_id")[col].transform("median")
            work[col] = work[col].fillna(dev_medians)
            global_median = float(work[col].median()) if work[col].notna().any() else 0.0
            work[col] = work[col].fillna(global_median)
            report.missing_values_imputed[col] = missing_count

    # 5. Clip negative values to 0
    for col in NUMERIC_COLUMNS:
        neg_mask = work[col] < 0
        neg_count = int(neg_mask.sum())
        if neg_count > 0:
            work.loc[neg_mask, col] = 0.0
            report.negative_values_clipped[col] = neg_count

    # 6. Clip physically impossible values (> 24h/day or > 1440 break minutes)
    bounds = {
        "working_hours": 24.0,
        "coding_hours": 24.0,
        "focus_hours": 24.0,
        "break_minutes": 1440.0,
    }
    for col, upper_bound in bounds.items():
        over_mask = work[col] > upper_bound
        over_count = int(over_mask.sum())
        if over_count > 0:
            work.loc[over_mask, col] = upper_bound
            report.impossible_values_clipped[f"{col} > {upper_bound}"] = over_count

    # 7. Enforce logical relationships across columns
    # 7a. coding_hours <= working_hours
    coding_gt_working = work["coding_hours"] > work["working_hours"]
    if int(coding_gt_working.sum()) > 0:
        report.logical_relationships_repaired["coding_hours > working_hours"] = int(
            coding_gt_working.sum()
        )
        work.loc[coding_gt_working, "coding_hours"] = work.loc[
            coding_gt_working, "working_hours"
        ]

    # 7b. focus_hours <= coding_hours
    focus_gt_coding = work["focus_hours"] > work["coding_hours"]
    if int(focus_gt_coding.sum()) > 0:
        report.logical_relationships_repaired["focus_hours > coding_hours"] = int(
            focus_gt_coding.sum()
        )
        work.loc[focus_gt_coding, "focus_hours"] = work.loc[focus_gt_coding, "coding_hours"]

    # 7c. tasks_completed <= assigned_tasks
    tasks_gt_assigned = work["tasks_completed"] > work["assigned_tasks"]
    if int(tasks_gt_assigned.sum()) > 0:
        report.logical_relationships_repaired["tasks_completed > assigned_tasks"] = int(
            tasks_gt_assigned.sum()
        )
        work.loc[tasks_gt_assigned, "tasks_completed"] = work.loc[
            tasks_gt_assigned, "assigned_tasks"
        ]

    # 7d. break_minutes <= working_hours * 60
    break_gt_working = work["break_minutes"] > (work["working_hours"] * 60.0)
    if int(break_gt_working.sum()) > 0:
        report.logical_relationships_repaired["break_minutes > working_hours * 60"] = int(
            break_gt_working.sum()
        )
        work.loc[break_gt_working, "break_minutes"] = (
            work.loc[break_gt_working, "working_hours"] * 60.0
        ).round()

    # 8. Cast integer count columns cleanly and round float hour columns to 2 decimals
    for col in INTEGER_COLUMNS:
        work[col] = work[col].round().astype(int)
    for col in ("coding_hours", "focus_hours", "working_hours"):
        work[col] = work[col].astype(float).round(2)

    # 9. Flag IQR outliers (retained for transparency; not silently deleted)
    outlier_counts, outlier_mask = detect_outliers_iqr(work, NUMERIC_COLUMNS)
    report.iqr_outliers_flagged = {k: v for k, v in outlier_counts.items() if v > 0}
    report.total_rows_flagged_outlier = int(outlier_mask.sum())
    work["is_iqr_outlier"] = outlier_mask

    # Sort deterministically
    work = work.sort_values(["date", "developer_id"]).reset_index(drop=True)
    report.final_rows = len(work)

    if report.initial_rows > 0 and (report.initial_rows - report.final_rows) / report.initial_rows > 0.25:
        report.notes.append(
            "More than 25% of rows were dropped during deduplication/key-validation; review raw source."
        )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        to_save = work.copy()
        to_save["date"] = to_save["date"].dt.strftime("%Y-%m-%d")
        to_save.to_csv(out, index=False)

    return work, report


if __name__ == "__main__":
    from src.data_loader import load_dataset

    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "developer_activity.csv"
    processed_path = project_root / "data" / "processed" / "cleaned_data.csv"

    raw_df = load_dataset(raw_path)
    cleaned_df, cleaning_report = clean_dataset(raw_df, save_path=processed_path)
    print(cleaning_report.to_markdown())
    print(f"Saved cleaned dataset to {processed_path} ({len(cleaned_df)} rows)")
