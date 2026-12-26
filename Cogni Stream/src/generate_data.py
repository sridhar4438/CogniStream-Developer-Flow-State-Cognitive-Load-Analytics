"""Synthetic developer activity dataset generator for CogniStream.

Generates reproducible, realistic daily developer activity logs with explicit
logical constraints. Clearly labeled as synthetic data for analytical and
demonstration purposes.
"""

from __future__ import annotations

from pathlib import Path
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


def generate_synthetic_dataset(
    n_developers: int = 15,
    n_days: int = 40,
    start_date: str = "2026-09-01",
    seed: int = 42,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate a reproducible synthetic daily developer activity dataset.

    Parameters
    ----------
    n_developers : int
        Number of distinct synthetic developers (recommended 10-20).
    n_days : int
        Number of working days to simulate (at least 30).
    start_date : str
        Starting calendar date for business day generation (YYYY-MM-DD).
    seed : int
        NumPy random seed for reproducibility.
    output_path : str | Path | None
        Optional CSV output path. If provided, saves the dataset there.

    Returns
    -------
    pd.DataFrame
        Synthetic developer activity DataFrame adhering to all logical bounds.
    """
    if n_developers < 1:
        raise ValueError("n_developers must be at least 1.")
    if n_days < 1:
        raise ValueError("n_days must be at least 1.")

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days)
    developer_ids = [f"DEV_{i:03d}" for i in range(1, n_developers + 1)]

    # Per-developer latent profiles to create realistic inter-developer variation
    dev_focus_skill = rng.uniform(0.55, 0.85, size=n_developers)
    dev_base_hours = rng.uniform(7.2, 8.8, size=n_developers)
    dev_meeting_propensity = rng.uniform(0.8, 3.2, size=n_developers)
    dev_error_propensity = rng.uniform(0.6, 1.5, size=n_developers)
    dev_task_capacity = rng.uniform(3.2, 6.2, size=n_developers)

    records: list[dict[str, object]] = []

    for dev_idx, dev_id in enumerate(developer_ids):
        for day in dates:
            weekday = day.weekday()  # 0=Mon .. 4=Fri

            # Working hours: realistic 5.5 to 10.5 hours
            working_hours = float(
                np.clip(rng.normal(dev_base_hours[dev_idx], 0.75), 5.5, 10.5)
            )
            working_hours = round(working_hours, 2)

            # Meetings: slightly higher Tue-Thu, lower Fri
            meeting_modifier = 0.6 if weekday in (1, 2, 3) else -0.4
            meetings = int(
                np.clip(
                    rng.poisson(max(0.3, dev_meeting_propensity[dev_idx] + meeting_modifier)),
                    0,
                    6,
                )
            )

            # Break minutes: ~20 to 85 minutes scaled mildly with working hours
            break_minutes = int(
                np.clip(
                    rng.normal(30 + (working_hours - 6.0) * 8.0, 10.0),
                    15,
                    90,
                )
            )

            # Available hours after meetings (~0.55h each) and breaks
            meeting_hours = meetings * 0.55
            break_hours = break_minutes / 60.0
            available_for_coding = max(1.2, working_hours - meeting_hours - break_hours)

            # Coding hours cannot exceed working hours minus breaks
            max_possible_coding = max(1.0, working_hours - break_hours)
            coding_hours = float(
                np.clip(
                    rng.normal(available_for_coding * 0.88, 0.55),
                    1.0,
                    min(9.0, max_possible_coding),
                )
            )
            coding_hours = round(coding_hours, 2)

            # Interruptions: driven by meetings and random ad-hoc requests
            interruptions = int(
                np.clip(
                    rng.poisson(1.8 + meetings * 0.9 + rng.uniform(0, 1.5)),
                    0,
                    16,
                )
            )

            # Task switches: correlated with interruptions and meetings
            task_switches = int(
                np.clip(
                    rng.poisson(1.5 + interruptions * 0.75 + meetings * 0.6),
                    0,
                    22,
                )
            )

            # Focus hours: degraded by interruptions and task switches; strictly <= coding_hours
            interruption_penalty = 0.032 * interruptions + 0.015 * task_switches
            focus_ratio = float(
                np.clip(
                    rng.normal(dev_focus_skill[dev_idx] - interruption_penalty, 0.07),
                    0.20,
                    0.96,
                )
            )
            focus_hours = round(min(coding_hours, coding_hours * focus_ratio), 2)

            # Assigned tasks and tasks completed (tasks_completed <= assigned_tasks)
            assigned_tasks = int(
                np.clip(
                    rng.poisson(dev_task_capacity[dev_idx]),
                    1,
                    10,
                )
            )
            completion_prob = float(
                np.clip(
                    0.52
                    + 0.30 * (focus_hours / max(coding_hours, 0.5))
                    - 0.022 * interruptions
                    - 0.012 * task_switches
                    + rng.normal(0.0, 0.08),
                    0.15,
                    0.98,
                )
            )
            tasks_completed = int(rng.binomial(assigned_tasks, completion_prob))

            # Errors: positively correlated with interruptions, switches, and long coding
            expected_errors = (
                dev_error_propensity[dev_idx]
                * (0.4 + 0.18 * interruptions + 0.11 * task_switches + 0.15 * coding_hours)
                * (1.15 - 0.35 * (focus_hours / max(coding_hours, 0.5)))
            )
            errors = int(np.clip(rng.poisson(max(0.2, expected_errors)), 0, 15))

            records.append(
                {
                    "developer_id": dev_id,
                    "date": day.strftime("%Y-%m-%d"),
                    "coding_hours": coding_hours,
                    "focus_hours": focus_hours,
                    "break_minutes": break_minutes,
                    "interruptions": interruptions,
                    "tasks_completed": tasks_completed,
                    "assigned_tasks": assigned_tasks,
                    "errors": errors,
                    "meetings": meetings,
                    "task_switches": task_switches,
                    "working_hours": working_hours,
                }
            )

    df = pd.DataFrame(records, columns=REQUIRED_COLUMNS)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    raw_file = project_root / "data" / "raw" / "developer_activity.csv"
    generated_df = generate_synthetic_dataset(output_path=raw_file)
    print(
        f"Generated synthetic dataset with {len(generated_df)} rows and "
        f"{generated_df['developer_id'].nunique()} developers -> {raw_file}"
    )
