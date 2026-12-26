# CogniStream – Developer Flow-State & Cognitive Load Analytics

CogniStream is an end-to-end Python Data Analytics application and interactive Streamlit dashboard built to analyze software developer working patterns, uninterrupted focus time, interruptions, task completion, coding error trends, and activity-based estimated cognitive workload.

> **Important Disclaimer:** The bundled dataset is **synthetic** (generated reproducibly with NumPy `seed=42`) and is designed solely for academic, internship portfolio, and analytical demonstration purposes. Furthermore, **estimated cognitive workload** is an activity-based heuristic indicator derived from observable activity signals (interruptions, task switches, error frequency, meetings, and focus share) — it is **not** a clinical, medical, or psychological measurement.

---

## 1. Project Introduction

Modern software development requires sustained periods of uninterrupted focus. Traditional metrics that look only at raw working hours or ticket counts miss critical context about *how* work unfolds—such as context-switching overhead, meeting fragmentation, and error spikes. CogniStream transforms structured daily developer activity logs into clean datasets, transparent KPIs, exploratory visualizations, and actionable reports.

## 2. Problem Statement

Engineering teams often lack visibility into:
- How much coding time translates into genuine uninterrupted focus.
- How interruptions and task switching correlate with coding errors.
- Why longer coding hours do not automatically produce higher task completion.
- Which working periods exhibit elevated estimated workload due to high disruption and fragmentation.

## 3. Project Objectives

1. Generate a realistic, reproducible synthetic developer activity dataset with strict logical constraints.
2. Build an audited data ingestion, validation, and cleaning pipeline supporting CSV and Excel files.
3. Implement zero-safe productivity, focus, interruption, and error metrics.
4. Provide flow-state analysis that respects daily-granularity boundaries without inventing session durations.
5. Develop a configurable, rule-based estimated cognitive workload classifier (`Low`, `Medium`, `High`).
6. Deliver a 5-page interactive Streamlit dashboard with global filters, custom CSV upload validation, and downloadable reports.
7. Verify correctness with an automated Pytest unit test suite.

## 4. Features

- **Reproducible Synthetic Data Generator** (`15` developers × `40` working days = `600` records).
- **CSV & Excel Ingestion** with schema checks and helpful error feedback.
- **Audited Preprocessing Pipeline** reporting exact rows affected by every cleaning step and flagging IQR outliers without silent deletion.
- **Transparent Productivity & Workload Models** with configurable weights and thresholds.
- **5-Page Interactive Streamlit Dashboard** (Overview, Productivity Analysis, Flow-State Analysis, Cognitive Load Analysis, Insights & Reports).
- **Global Filters & Reset** (Developer, Date Range, Estimated Workload Category, Productivity Score Range).
- **One-Click Exports** (Cleaned CSV, Developer Summary CSV, Interactive Plotly Charts ZIP, Analytical Markdown Report).

## 5. Technologies Used

- **Programming & Data Processing:** Python 3.14 (compatible with Python 3.11+), Pandas, NumPy
- **Visualization:** Plotly (interactive dashboard), Matplotlib & Seaborn (EDA & static charts)
- **Dashboard:** Streamlit
- **Data Storage:** CSV, Excel (`.xlsx` / `.xls` via `openpyxl`)
- **Notebooks & Testing:** Jupyter Notebook (`nbformat`, `ipykernel`), Pytest

## 6. Project Architecture

```text
Raw CSV / Excel (or User Upload)
        │
        ▼
[src/data_loader.py] ──► [src/data_validation.py] (Schema, Bounds, IQR Outliers)
                                    │
                                    ▼
                         [src/data_cleaning.py] ──► Cleaned CSV + Row Audit Report
                                    │
            ┌───────────────────────┼───────────────────────┐
            ▼                       ▼                       ▼
     [src/metrics.py]       [src/analysis.py]     [src/cognitive_load.py]
            └───────────────────────┼───────────────────────┘
                                    ▼
                            [src/insights.py]
                                    │
                                    ▼
                   [dashboard/app.py (5 Pages + Exports)]
```

## 7. Folder Structure

```text
CogniStream/
├── data/
│   ├── raw/
│   │   └── developer_activity.csv
│   └── processed/
│       └── cleaned_data.csv
├── notebooks/
│   └── exploratory_data_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── generate_data.py
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── data_validation.py
│   ├── analysis.py
│   ├── metrics.py
│   ├── cognitive_load.py
│   ├── insights.py
│   └── generate_charts.py
├── dashboard/
│   ├── __init__.py
│   ├── app.py
│   ├── overview.py
│   ├── productivity.py
│   ├── flow_state.py
│   ├── cognitive_load.py
│   └── reports.py
├── reports/
│   ├── charts/
│   └── project_report.md
├── tests/
│   ├── test_data_cleaning.py
│   ├── test_metrics.py
│   └── test_validation.py
├── presentation/
│   └── CogniStream_Internship_Presentation.md
├── requirements.txt
├── README.md
└── .gitignore
```

## 8. Dataset Description

The default synthetic dataset ([developer_activity.csv](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/data/raw/developer_activity.csv)) contains **600 records** across **15 synthetic developers** (`DEV_001`–`DEV_015`) and **40 business days** (`2026-09-01` to `2026-10-26`) with 12 columns:

| Column | Description |
| --- | --- |
| `developer_id` | Unique synthetic developer identifier |
| `date` | Working date (`YYYY-MM-DD`, no duplicate `(developer_id, date)` pairs) |
| `coding_hours` | Daily coding hours (`<= working_hours`) |
| `focus_hours` | Daily uninterrupted focus hours (`<= coding_hours`) |
| `break_minutes` | Total break duration in minutes |
| `interruptions` | Number of logged interruptions |
| `tasks_completed` | Completed tasks (`<= assigned_tasks`) |
| `assigned_tasks` | Total tasks assigned for the day |
| `errors` | Coding errors logged |
| `meetings` | Number of meetings attended |
| `task_switches` | Number of context/task switches |
| `working_hours` | Total daily working hours |

## 9. Data Preprocessing Methodology

Implemented in [data_validation.py](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/src/data_validation.py) and [data_cleaning.py](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/src/data_cleaning.py):
1. Verify required schema and non-empty DataFrame.
2. Remove exact duplicate rows and duplicate `(developer_id, date)` pairs (retaining the most complete row).
3. Parse `date` to `datetime64` and drop rows with missing `developer_id` or unparseable dates.
4. Coerce numeric columns and impute missing entries using developer-level medians with global median fallback.
5. Clip negative values to `0` and physically impossible daily bounds (`working_hours`, `coding_hours`, `focus_hours <= 24`, `break_minutes <= 1440`).
6. Repair logical relationships (`coding_hours <= working_hours`, `focus_hours <= coding_hours`, `tasks_completed <= assigned_tasks`, `break_minutes <= working_hours * 60`).
7. Flag Tukey $1.5 \times \text{IQR}$ outliers in `is_iqr_outlier` without silently deleting rows.
8. Generate an exact row-count `CleaningReport` and save [cleaned_data.csv](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/data/processed/cleaned_data.csv).

## 10. Productivity Formulas

Implemented in [metrics.py](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/src/metrics.py) with safe zero-division guards:

- **Focus Percentage** $= (\text{Focus Hours} / \text{Coding Hours}) \times 100$
- **Task Completion Rate** $= (\text{Tasks Completed} / \text{Assigned Tasks}) \times 100$
- **Interruption Rate** $= \text{Interruptions} / \text{Working Hours}$
- **Error Rate** $= \text{Errors} / \text{Coding Hours}$
- **Break Percentage** $= (\text{Break Minutes} / (\text{Working Hours} \times 60)) \times 100$
- **Productivity Score (0–100):**
  $$\text{Productivity Score} = 100 \times \left(0.50 \cdot \text{Norm(Completion)} + 0.35 \cdot \text{Norm(Focus \%)} + 0.15 \cdot \left(1 - \min\left(\frac{\text{Error Rate}}{2.5}, 1\right)\right)\right)$$
  *(Weights are configurable via `ProductivityWeights`. Raw coding hours are intentionally excluded from positive weighting.)*

## 11. Flow-State Analysis Methodology

Implemented in [analysis.py](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/src/analysis.py):
- Computes total focus hours, daily focus trends, developer focus comparison, and focus-vs-interruption Pearson correlation.
- **Session-Level Gating:** Daily logs do not include session timestamps. Session-specific metrics (longest uninterrupted focus session, average session duration, most productive time window) are rendered **only** if `session_start`/`session_end` or `session_duration_minutes` columns are present in the dataset.

## 12. Cognitive Workload Methodology

Implemented in [cognitive_load.py](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/src/cognitive_load.py):
- Combines five normalized daily signals with configurable `CognitiveLoadConfig`:
  - Interruptions (`25%`, cap `12`)
  - Task Switches (`25%`, cap `18`)
  - Error Rate (`20%`, cap `2.5` errors/coding-hour)
  - Meetings (`15%`, cap `6`)
  - Low Focus Share $= (100 - \text{Focus \%})/100$ (`15%`)
- Classification thresholds on the `0–100` estimated score:
  - **Low:** `< 35`
  - **Medium:** `35` to `< 60`
  - **High:** `>= 60`

## 13. Dashboard & Analytical Visuals

The Streamlit dashboard features five pages (`Overview`, `Productivity Analysis`, `Flow-State Analysis`, `Cognitive Load Analysis`, `Insights & Reports`). Static EDA charts generated by `src/generate_charts.py` are stored in `reports/charts/`:

- [Developer Productivity Comparison](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/reports/charts/01_developer_productivity_comparison.png)
- [Daily Productivity & Focus Trend](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/reports/charts/02_daily_productivity_and_focus_trend.png)
- [Focus Percentage vs. Interruptions](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/reports/charts/03_focus_vs_interruptions.png)
- [Estimated Cognitive Workload Distribution](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/reports/charts/04_estimated_workload_distribution.png)
- [Correlation Matrix Heatmap](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/reports/charts/05_correlation_heatmap.png)
- [Interruptions & Task Switches vs. Errors](file:///c:/Users/sridh/OneDrive/Desktop/Cogni%20Stream/reports/charts/06_interruptions_switches_vs_errors.png)

## 14. Installation Instructions

### Option A: Using `uv` (recommended)

```powershell
# 1. Open the CogniStream workspace
cd "c:\Users\sridh\OneDrive\Desktop\Cogni Stream"

# 2. Create and activate the virtual environment
uv venv .venv --python 3.14
.venv\Scripts\Activate.ps1

# 3. Install dependencies
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

### Option B: Using standard `python` & `pip` (Python 3.11+)

```powershell
cd "c:\Users\sridh\OneDrive\Desktop\Cogni Stream"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 15. Execution Instructions

```powershell
# Generate synthetic raw dataset (data/raw/developer_activity.csv)
.venv\Scripts\python.exe -m src.generate_data

# Run data cleaning pipeline (produces data/processed/cleaned_data.csv)
.venv\Scripts\python.exe -m src.data_cleaning

# Generate static EDA charts (reports/charts/*.png)
.venv\Scripts\python.exe -m src.generate_charts

# Launch the interactive Streamlit dashboard
.venv\Scripts\streamlit.exe run dashboard/app.py
```

## 16. Testing Instructions

Run the complete Pytest test suite from the project root:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

## 17. Limitations

- Default data is synthetic (`seed=42`) and illustrates pipeline analytics rather than real developer behavior.
- Daily aggregate records lack intra-day timestamps, so session-level focus durations require richer session columns.
- Estimated cognitive workload is a rule-based activity heuristic, not a medical or psychological diagnosis.

## 18. Future Enhancements

- Support timestamped IDE/editor focus session imports (`session_start`, `session_end`).
- Add interactive UI controls in the sidebar to customize Productivity Score and Workload weights dynamically.
- Integrate optional anonymized repository/issue-tracker connectors (Git commit cadence, PR review turnaround).
