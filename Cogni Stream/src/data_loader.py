"""Data loading utilities supporting CSV and Excel files."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO
import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

EXPECTED_COLUMNS = [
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


class DataLoadError(Exception):
    """Raised when a dataset file cannot be loaded or parsed."""


def load_dataset(source: str | Path | BinaryIO, filename: str | None = None) -> pd.DataFrame:
    """Load a developer activity dataset from CSV or Excel.

    Parameters
    ----------
    source : str | Path | BinaryIO
        File path or file-like object (e.g., Streamlit UploadedFile).
    filename : str | None
        Optional filename used to infer extension when ``source`` is a stream.

    Returns
    -------
    pd.DataFrame
        Loaded raw DataFrame with normalized column names (stripped lowercase).
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataLoadError(f"Dataset file not found: {path}")
        ext = path.suffix.lower()
        target = path
    else:
        inferred_name = filename or getattr(source, "name", "")
        ext = Path(inferred_name).suffix.lower() if inferred_name else ".csv"
        target = source

    if ext not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(
            f"Unsupported file format '{ext}'. Supported formats: CSV (.csv) and Excel (.xlsx, .xls)."
        )

    try:
        if ext == ".csv":
            df = pd.read_csv(target)
        else:
            df = pd.read_excel(target, engine="openpyxl")
    except Exception as exc:
        raise DataLoadError(f"Failed to parse dataset file: {exc}") from exc

    if df.empty:
        raise DataLoadError("Loaded dataset contains 0 rows.")

    # Standardize column names cleanly without altering expected schema names
    df.columns = [str(col).strip().lower() for col in df.columns]
    return df


def check_required_columns(df: pd.DataFrame, required: list[str] | None = None) -> list[str]:
    """Return a list of missing required columns."""
    req = required or EXPECTED_COLUMNS
    return [col for col in req if col not in df.columns]
