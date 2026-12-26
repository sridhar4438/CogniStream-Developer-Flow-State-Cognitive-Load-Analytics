"""Data validation and data quality assessment utilities for CogniStream."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "developer_id",
    "date",
    "coding_hours",
    "focus_hours",
    "break_minutes",
    "interruptions",
    "tasks_completed",
    "assigned_tasks",
    "errors",
    "meetings",
    "task_switches",
    "working_hours",
]

NUMERIC_COLUMNS = [
    "coding_hours",
    "focus_hours",
    "break_minutes",
    "interruptions",
    "tasks_completed",
    "assigned_tasks",
    "errors",
    "meetings",
    "task_switches",
    "working_hours",
]

INTEGER_COLUMNS = [
    "break_minutes",
    "interruptions",
    "tasks_completed",
    "assigned_tasks",
    "errors",
    "meetings",
    "task_switches",
]

OPTIONAL_SESSION_COLUMNS = [
    "session_id",
    "session_start",
    "session_end",
    "session_duration_minutes",
]


@dataclass
class ValidationResult:
    """Structured outcome of validating a developer activity dataset."""

    is_valid: bool
    total_rows: int
    missing_columns: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_values_by_col: dict[str, int] = field(default_factory=dict)
    invalid_numeric_by_col: dict[str, int] = field(default_factory=dict)
    invalid_date_count: int = 0
    exact_duplicate_count: int = 0
    key_duplicate_count: int = 0
    negative_values_by_col: dict[str, int] = field(default_factory=dict)
    impossible_values_by_rule: dict[str, int] = field(default_factory=dict)
    logical_violations: dict[str, int] = field(default_factory=dict)
    iqr_outliers_by_col: dict[str, int] = field(default_factory=dict)
    has_session_data: bool = False

    def to_summary_dict(self) -> dict[str, object]:
        """Return a flat, serializable summary of validation findings."""
        return {
            "is_valid": self.is_valid,
            "total_rows": self.total_rows,
            "missing_columns": self.missing_columns,
            "total_missing_values": sum(self.missing_values_by_col.values()),
            "invalid_date_count": self.invalid_date_count,
            "exact_duplicate_count": self.exact_duplicate_count,
            "key_duplicate_count": self.key_duplicate_count,
            "total_negative_values": sum(self.negative_values_by_col.values()),
            "impossible_values": self.impossible_values_by_rule,
            "logical_violations": self.logical_violations,
            "iqr_outliers": self.iqr_outliers_by_col,
            "has_session_data": self.has_session_data,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def validate_schema(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Verify the DataFrame is non-empty and contains all required columns."""
    normalized = [str(c).strip().lower() for c in df.columns]
    missing = [col for col in REQUIRED_COLUMNS if col not in normalized]
    return (len(missing) == 0 and len(df) > 0), missing


def detect_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    factor: float = 1.5,
) -> tuple[dict[str, int], pd.Series]:
    """Identify outliers per numeric column using the Tukey IQR method.

    Returns a dictionary of outlier counts per column and a boolean Series
    indicating whether each row has at least one IQR outlier.
    """
    cols = columns or [c for c in NUMERIC_COLUMNS if c in df.columns]
    outlier_counts: dict[str, int] = {}
    row_outlier_mask = pd.Series(False, index=df.index)

    for col in cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            outlier_counts[col] = 0
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            outlier_counts[col] = 0
            continue
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        col_numeric = pd.to_numeric(df[col], errors="coerce")
        mask = (col_numeric < lower) | (col_numeric > upper)
        mask = mask.fillna(False)
        outlier_counts[col] = int(mask.sum())
        row_outlier_mask = row_outlier_mask | mask

    return outlier_counts, row_outlier_mask


def validate_dataset(df: pd.DataFrame) -> ValidationResult:
    """Run full schema, type, range, logical-consistency, and IQR checks."""
    work = df.copy()
    work.columns = [str(c).strip().lower() for c in work.columns]

    schema_ok, missing_cols = validate_schema(work)
    result = ValidationResult(
        is_valid=schema_ok,
        total_rows=len(work),
        missing_columns=missing_cols,
    )

    if len(work) == 0:
        result.errors.append("Dataset is empty (0 rows).")
        result.is_valid = False
        return result

    if missing_cols:
        result.errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        result.is_valid = False
        return result

    # Check session-level support
    result.has_session_data = all(
        col in work.columns for col in ("session_start", "session_end")
    ) or ("session_duration_minutes" in work.columns)

    # 1. Missing values
    missing_by_col = {col: int(work[col].isna().sum()) for col in REQUIRED_COLUMNS}
    result.missing_values_by_col = {k: v for k, v in missing_by_col.items() if v > 0}
    if result.missing_values_by_col:
        result.warnings.append(
            f"Missing values detected in columns: {result.missing_values_by_col}"
        )

    # 2. Date validation
    parsed_dates = pd.to_datetime(work["date"], errors="coerce")
    invalid_dates = int((parsed_dates.isna() & work["date"].notna()).sum())
    result.invalid_date_count = invalid_dates
    if invalid_dates > 0:
        result.warnings.append(f"{invalid_dates} rows have unparseable dates.")

    # 3. Numeric validation & negative values
    numeric_df = pd.DataFrame(index=work.index)
    for col in NUMERIC_COLUMNS:
        coerced = pd.to_numeric(work[col], errors="coerce")
        non_numeric_count = int((coerced.isna() & work[col].notna()).sum())
        if non_numeric_count > 0:
            result.invalid_numeric_by_col[col] = non_numeric_count
            result.warnings.append(
                f"Column '{col}' has {non_numeric_count} non-numeric entries."
            )
        neg_count = int((coerced < 0).sum())
        if neg_count > 0:
            result.negative_values_by_col[col] = neg_count
            result.warnings.append(f"Column '{col}' has {neg_count} negative values.")
        numeric_df[col] = coerced

    # 4. Duplicates
    result.exact_duplicate_count = int(work.duplicated().sum())
    if result.exact_duplicate_count > 0:
        result.warnings.append(
            f"{result.exact_duplicate_count} exact duplicate rows detected."
        )

    valid_key_mask = work["developer_id"].notna() & parsed_dates.notna()
    key_df = pd.DataFrame(
        {
            "developer_id": work.loc[valid_key_mask, "developer_id"].astype(str),
            "date": parsed_dates.loc[valid_key_mask],
        }
    )
    result.key_duplicate_count = int(key_df.duplicated(subset=["developer_id", "date"]).sum())
    if result.key_duplicate_count > 0:
        result.warnings.append(
            f"{result.key_duplicate_count} duplicate (developer_id, date) combinations detected."
        )

    # 5. Impossible values (> 24 hours in a day, etc.)
    impossible: dict[str, int] = {}
    over_24_working = int((numeric_df["working_hours"] > 24).sum())
    if over_24_working > 0:
        impossible["working_hours > 24"] = over_24_working
    over_24_coding = int((numeric_df["coding_hours"] > 24).sum())
    if over_24_coding > 0:
        impossible["coding_hours > 24"] = over_24_coding
    over_24_focus = int((numeric_df["focus_hours"] > 24).sum())
    if over_24_focus > 0:
        impossible["focus_hours > 24"] = over_24_focus
    over_day_breaks = int((numeric_df["break_minutes"] > 24 * 60).sum())
    if over_day_breaks > 0:
        impossible["break_minutes > 1440"] = over_day_breaks
    result.impossible_values_by_rule = impossible
    if impossible:
        result.warnings.append(f"Impossible physical bounds detected: {impossible}")

    # 6. Logical relationship checks
    logical: dict[str, int] = {}
    focus_gt_coding = int((numeric_df["focus_hours"] > numeric_df["coding_hours"]).sum())
    if focus_gt_coding > 0:
        logical["focus_hours > coding_hours"] = focus_gt_coding
    tasks_gt_assigned = int(
        (numeric_df["tasks_completed"] > numeric_df["assigned_tasks"]).sum()
    )
    if tasks_gt_assigned > 0:
        logical["tasks_completed > assigned_tasks"] = tasks_gt_assigned
    coding_gt_working = int((numeric_df["coding_hours"] > numeric_df["working_hours"]).sum())
    if coding_gt_working > 0:
        logical["coding_hours > working_hours"] = coding_gt_working
    result.logical_violations = logical
    if logical:
        result.warnings.append(f"Logical relationship violations detected: {logical}")

    # 7. IQR Outliers
    outlier_counts, _ = detect_outliers_iqr(numeric_df, NUMERIC_COLUMNS)
    result.iqr_outliers_by_col = {k: v for k, v in outlier_counts.items() if v > 0}

    # Check if critical data remains usable
    usable_rows = int(valid_key_mask.sum())
    if usable_rows == 0:
        result.is_valid = False
        result.errors.append("No rows have both valid developer_id and valid date.")

    return result
