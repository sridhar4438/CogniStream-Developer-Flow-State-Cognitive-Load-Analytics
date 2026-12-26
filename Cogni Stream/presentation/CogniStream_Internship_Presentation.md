# CogniStream – Internship Presentation Deck

> **Note:** All quantitative figures and charts in this presentation come from CogniStream's reproducible synthetic dataset (`15` synthetic developers × `40` working days = `600` records, `seed=42`) and are presented solely to illustrate analytical capabilities. Estimated cognitive workload is an activity-based indicator, not a medical or psychological measurement.

---

## Slide 1: Title Slide

# **CogniStream**
### Developer Flow-State & Cognitive Load Analytics

- **Project Type:** End-to-End Python Data Analytics & Interactive Streamlit Platform
- **Tech Stack:** Python 3.14 · Pandas · NumPy · Plotly · Matplotlib · Seaborn · Streamlit · Pytest
- **Deliverable:** Modular Data Pipeline, EDA Notebook, Automated Reports & 5-Page Interactive Dashboard

---

## Slide 2: Introduction

- Modern software engineering relies on sustained deep work, low context-switching, and manageable interruption rates.
- Teams often track raw hours worked or ticket counts, overlooking *how* work is experienced (fragmentation, interruptions, rework).
- **CogniStream** transforms daily developer activity logs into transparent productivity metrics, focus/flow-state analytics, and estimated workload indicators.

---

## Slide 3: Problem Statement

- **Blind Spot in Raw Activity Logs:** Simple averages of working hours or ticket counts fail to explain *why* error rates rise or completion rates drop.
- **Context Switching & Interruptions:** Frequent ad-hoc interruptions and task switches fragment attention and increase defect rates.
- **Lack of Transparent Tooling:** Teams need an interpretable, non-invasive analytics tool that avoids black-box scoring or pseudoscientific "mental measurement" claims.

---

## Slide 4: Project Objectives

1. Build a reproducible data ingestion, validation, and cleaning pipeline for CSV/Excel developer logs.
2. Define transparent, zero-safe productivity metrics (Focus %, Completion Rate, Interruption Rate, Error Rate, Break %, Composite Score).
3. Analyze focus patterns and session readiness without fabricating unavailable timestamp metrics.
4. Implement a configurable, rule-based **estimated cognitive workload** classifier (`Low`, `Medium`, `High`).
5. Deliver an interactive, filterable 5-page Streamlit dashboard with custom CSV upload and downloadable reports.

---

## Slide 5: Proposed Solution

- **End-to-End Modular Pipeline:**
  - `src/generate_data.py` → Reproducible synthetic dataset generator.
  - `src/data_loader.py`, `data_validation.py`, `data_cleaning.py` → Schema checks, duplicate removal, imputation, logical bounds repair, IQR outlier flagging.
  - `src/metrics.py`, `analysis.py`, `cognitive_load.py`, `insights.py` → Quantitative analytics & natural-language insight synthesis.
  - `dashboard/` → Interactive 5-page Streamlit application (`CogniStream – Developer Analytics Platform`).

---

## Slide 6: Technology Stack

| Layer | Technologies |
| --- | --- |
| **Language & Core Compute** | Python 3.14, Pandas, NumPy |
| **Visualization** | Plotly (Interactive Dashboard), Matplotlib & Seaborn (EDA & Static Reports) |
| **Web Application** | Streamlit |
| **Data Formats** | CSV, Excel (`.xlsx` / `.xls` via `openpyxl`) |
| **Development & Testing** | VS Code, Jupyter Notebook (`nbformat`), Pytest |

---

## Slide 7: System Architecture

```text
  [Raw CSV / Excel / User Upload]
                │
                ▼
  [data_loader.py + data_validation.py]  ──► Schema, Types, Bounds, IQR Outliers
                │
                ▼
  [data_cleaning.py]                     ──► Cleaned Dataset + Row-Level Audit Report
                │
        ┌───────┴────────┬───────────────────┐
        ▼                ▼                   ▼
  [metrics.py]    [analysis.py]     [cognitive_load.py]
        └───────┬────────┴───────────────────┘
                ▼
         [insights.py] ──► Automated Highlights, Correlations & Markdown Report
                │
                ▼
   [Streamlit Dashboard (5 Interactive Pages) + Export Downloads]
```

---

## Slide 8: Dataset Description

- **Source:** Synthetic dataset (`data/raw/developer_activity.csv`, NumPy `seed=42`).
- **Volume:** 15 synthetic developers × 40 working days = **600 unique `(developer_id, date)` records**.
- **12 Core Schema Columns:**
  - Identifiers: `developer_id`, `date`
  - Time allocation: `working_hours`, `coding_hours`, `focus_hours`, `break_minutes`
  - Disruptions & Context: `interruptions`, `task_switches`, `meetings`
  - Output & Quality: `assigned_tasks`, `tasks_completed`, `errors`
- **Enforced Constraints:** `focus_hours <= coding_hours <= working_hours`, `tasks_completed <= assigned_tasks`, zero duplicate keys.

---

## Slide 9: Data Cleaning Process

Every preprocessing step logs exact row counts affected—never silently dropping data:
1. **Exact & Key Deduplication:** Drops exact duplicates and `(developer_id, date)` collisions (retaining the most complete row).
2. **Type Coercion & Key Check:** Parses `date` to `datetime64` and validates `developer_id`.
3. **Missing Value Imputation:** Developer-level median fallback to global median.
4. **Bounds & Logical Repairs:** Clips negative counts/hours to `0`, enforces `<= 24h/day`, and clamps `focus_hours <= coding_hours` and `tasks_completed <= assigned_tasks`.
5. **IQR Outlier Flagging:** Flags Tukey $1.5 \times \text{IQR}$ outliers (`is_iqr_outlier`) while retaining rows for analytical transparency (51 rows flagged in synthetic set; 0 rows dropped).

---

## Slide 10: Exploratory Data Analysis (Synthetic Data)

- **Team Averages across 600 records:**
  - Avg Working Hours: **8.02 h/day** | Avg Coding Hours: **5.27 h/day**
  - Avg Focus Hours: **2.70 h/day** | Avg Break Duration: **46.19 min/day**
  - Avg Interruptions: **4.42 /day** | Avg Errors: **2.67 /day**
- **Key Observation:** Raw `coding_hours` has near-zero correlation with `tasks_completed` ($r = 0.078$), confirming that time spent at the keyboard alone does not explain delivery.

![Correlation Matrix](../reports/charts/05_correlation_heatmap.png)

---

## Slide 11: Productivity Metrics

Transparent formulas with safe division-by-zero handling:
- **Focus Percentage** = $(\text{Focus Hours} / \text{Coding Hours}) \times 100$
- **Task Completion Rate** = $(\text{Tasks Completed} / \text{Assigned Tasks}) \times 100$
- **Interruption Rate** = $\text{Interruptions} / \text{Working Hours}$
- **Error Rate** = $\text{Errors} / \text{Coding Hours}$
- **Break Percentage** = $(\text{Break Minutes} / (\text{Working Hours} \times 60)) \times 100$
- **Composite Productivity Score (0–100):**
  $$0.50 \cdot \text{Norm(Completion)} + 0.35 \cdot \text{Norm(Focus \%)} + 0.15 \cdot (1 - \text{Norm(Error Rate)})$$

![Developer Productivity Comparison](../reports/charts/01_developer_productivity_comparison.png)

---

## Slide 12: Flow-State Analysis

- **Focus Metrics Observed (Synthetic):**
  - Total Team Focus Hours: **1,619.95 h** | Mean Focus Percentage: **50.45%**
  - Focus % vs. Interruptions correlation: **$r = -0.667$**
  - Focus % vs. Productivity Score correlation: **$r = +0.609$**
- **Scope Honesty:** Because daily activity logs lack session start/end timestamps, CogniStream explicitly marks session duration and time-of-day productivity metrics as *unavailable unless session columns are provided*—never inventing session figures.

![Focus vs Interruptions](../reports/charts/03_focus_vs_interruptions.png)

---

## Slide 13: Cognitive Workload Analysis (Estimated)

- **Transparent Activity-Based Heuristic (0–100):**
  - Weights: Interruptions (**25%**), Task Switches (**25%**), Error Rate (**20%**), Meetings (**15%**), Low Focus Share (**15%**).
- **Thresholds:** Low ($< 35$), Medium ($35\text{–}59.99$), High ($\ge 60$).
- **Synthetic Distribution:**
  - **Low:** 54.83% (329 records) | **Medium:** 37.83% (227 records) | **High:** 7.33% (44 records)
  - Mean Estimated Score: **34.94 / 100** | Peak Day: `2026-09-01` (**43.05 / 100**)

![Estimated Workload Distribution](../reports/charts/04_estimated_workload_distribution.png)

---

## Slide 14: Dashboard Showcase (5 Interactive Pages)

The Streamlit app (`CogniStream – Developer Analytics Platform`) delivers:
1. **Overview:** 6 KPI cards, daily productivity trend, developer comparison, focus vs. coding scatter, and estimated workload pie/bar distribution.
2. **Productivity Analysis:** Developer comparison table, task completion vs. coding hours, error frequency, and top/bottom performers.
3. **Flow-State Analysis:** Focus hours/%, daily trends, developer focus ranking, focus vs. interruption regression, and conditional session-level metrics.
4. **Cognitive Load Analysis:** Low/Medium/High estimated workload distribution, daily workload trends, task switching & error breakdowns, and developer comparisons.
5. **Insights & Reports:** Automated data-backed highlights, correlation summary, grounded recommendations, and downloads (CSV, summary CSV, Markdown report).

*Global Sidebar:* Developer multi-select, date range picker, workload category filter, productivity range slider, reset button, and validated CSV/Excel uploader.

---

## Slide 15: Key Findings (Illustrative Synthetic Results)

- **Highest Avg Productivity:** `DEV_014` (**66.99/100**, **63.2%** focus share, **63.4%** task completion).
- **Lowest Avg Productivity:** `DEV_015` (**45.22/100**, averaging **5.5** interruptions/day).
- **Interruption & Switching Penalty:**
  - Interruptions strongly reduce focus ($r = -0.667$).
  - Interruptions ($r = 0.394$) and task switches ($r = 0.395$) are both positively linked to coding errors.
- **Peak Disruption Day:** `2026-09-09` (90 team interruptions; 6.00/developer).

---

## Slide 16: Limitations

1. **Synthetic Data Only:** Illustrates analytical logic; does not represent actual employee performance.
2. **Daily Aggregation:** Lacks intra-day timestamps (`session_start`, `session_end`), preventing exact uninterrupted session-length calculation on the default dataset.
3. **Heuristic Workload Indicator:** Estimated cognitive workload reflects observable task-fragmentation signals rather than psychological or physiological stress.
4. **Static Default Weights:** Productivity and workload weights are configurable in code/config and require domain calibration for specific teams.

---

## Slide 17: Future Scope

- **Session-Level Telemetry:** Support timestamped IDE/editor focus blocks to unlock longest uninterrupted session and time-of-day productivity analysis.
- **Git & Issue-Tracker Connectors:** Optional anonymized integration with Jira/Linear/GitHub PR metadata (review cycles, PR size).
- **Interactive Weight Tuning in UI:** Expose productivity and cognitive workload weight sliders directly in the Streamlit sidebar.
- **Multi-Team Cohort Comparison:** Compare sprint cycles, sprint planning weeks, and release weeks across anonymized squads.

---

## Slide 18: Conclusion

- **CogniStream** demonstrates a complete, production-structured Data Analytics workflow—from reproducible synthetic data generation and audited data cleaning to automated insight synthesis, Pytest verification, and an interactive 5-page Streamlit dashboard.
- The system turns fragmented developer activity metrics into clear, actionable, and scientifically honest insights suitable for engineering analytics and internship demonstration.
