# CogniStream: Developer Flow-State & Cognitive Load Analytics — Project Report

> **Dataset & Measurement Disclaimer:** All quantitative results reported below are derived from a **reproducible synthetic dataset** (`data/raw/developer_activity.csv`, `seed=42`, 15 synthetic developers × 40 working days = 600 records). Estimated cognitive workload is an activity-based heuristic indicator derived from interruptions, task switches, error rate, meetings, and focus share—it is **not** a clinical, medical, or psychological measurement.

---

## 1. Executive Summary

Software engineering output is shaped not only by total hours logged, but by uninterrupted focus time, interruption frequency, task switching, and error rates. **CogniStream** provides an end-to-end Python analytics pipeline and interactive Streamlit dashboard to convert raw developer activity logs (CSV or Excel) into structured data quality audits, productivity KPIs, flow-state focus metrics, and transparent estimated workload classifications.

Across the 600 synthetic daily developer records analyzed:
- **Team Averages:** 8.02 working hours/day, 5.27 coding hours/day, 2.70 focus hours/day (50.45% focus percentage), 46.19 break minutes/day, and 49.85% task completion rate.
- **Composite Productivity Score:** Mean **54.32 / 100**, led by `DEV_014` (**66.99 / 100**) and lowest at `DEV_015` (**45.22 / 100**).
- **Key Behavioral Relationships:** Interruptions correlate strongly and negatively with focus percentage ($r = -0.667$), while both interruptions ($r = 0.394$) and task switches ($r = 0.395$) correlate positively with coding errors. Raw coding hours show near-zero correlation with tasks completed ($r = 0.078$).
- **Estimated Cognitive Workload Distribution:** **54.83%** Low (329 records), **37.83%** Medium (227 records), and **7.33%** High (44 records), with a mean estimated workload score of **34.94 / 100**.

---

## 2. System Architecture & Data Pipeline

CogniStream separates data engineering, analytical modeling, reporting, and UI presentation into modular packages:

1. **Synthetic Data Generation (`src/generate_data.py`):** Generates 600 unique `(developer_id, date)` rows across 15 developers and 40 business days (`2026-09-01` to `2026-10-26`) with bounded, realistic inter-variable relationships.
2. **Ingestion (`src/data_loader.py`):** Supports `.csv` and `.xlsx`/`.xls` files with normalized header casing and empty/corrupt file error handling.
3. **Validation (`src/data_validation.py`):** Checks required schema, missing values, date parseability, numeric coercion, duplicates (exact and `(developer_id, date)` keys), negative values, impossible bounds (`> 24` hours/day), logical inequalities (`focus_hours <= coding_hours`, `tasks_completed <= assigned_tasks`, `coding_hours <= working_hours`), and Tukey $1.5 \times \text{IQR}$ outliers.
4. **Cleaning (`src/data_cleaning.py`):** Removes duplicates, parses dates, imputes sparse missing numeric fields via developer-level then global median, repairs bounded logical violations, flags IQR outliers without silent deletion, and writes `data/processed/cleaned_data.csv` alongside a row-count audit trail.
5. **Metrics, Flow-State & Workload Modeling (`src/metrics.py`, `src/analysis.py`, `src/cognitive_load.py`, `src/insights.py`):** Computes safe division metrics, composite productivity scores, flow-state summaries (with explicit session-data gating), rule-based workload classifications, and automated data-backed insights.
6. **Interactive Dashboard (`dashboard/app.py` and 5 page modules):** Multi-page Streamlit application with global filters, custom CSV upload validation, interactive Plotly charts, and downloadable cleaned data, summary tables, and Markdown reports.

---

## 3. Data Quality Audit Results

Running `src/data_cleaning.py` on `data/raw/developer_activity.csv` produced:

| Check | Outcome |
| --- | --- |
| Initial rows | 600 |
| Final cleaned rows | 600 |
| Rows dropped (missing keys / invalid dates) | 0 |
| Exact duplicate rows removed | 0 |
| Duplicate `(developer_id, date)` rows removed | 0 |
| Missing numeric values imputed | 0 |
| Negative / impossible values clipped | 0 |
| Logical relationships repaired | 0 |
| IQR outliers flagged (retained in dataset) | 51 rows across 8 numeric columns |

---

## 4. Exploratory Data Analysis Findings

### 4.1 Team Activity Summary

| Metric | Value |
| --- | ---: |
| Total Developers | 15 |
| Total Activity Records | 600 |
| Total Coding Hours | 3,162.66 h |
| Average Coding Hours / Day | 5.27 h |
| Total Focus Hours | 1,619.95 h |
| Average Focus Hours / Day | 2.70 h |
| Average Working Hours / Day | 8.02 h |
| Average Break Duration | 46.19 min |
| Total Tasks Completed / Assigned | 1,374 / 2,760 |
| Total Interruptions | 2,654 (avg 4.42 / day) |
| Total Coding Errors | 1,601 (avg 2.67 / day) |

### 4.2 Productivity & Focus Relationships

- **Focus vs. Productivity:** Focus percentage exhibits a strong positive correlation with the composite Productivity Score ($r = 0.609$).
- **Coding Hours vs. Output:** Total `coding_hours` has negligible linear correlation with `tasks_completed` ($r = 0.078$), reinforcing that longer coding duration does not equate to higher delivery.
- **Top & Bottom Illustrative Performers:** `DEV_014` achieved the highest average Productivity Score (**66.99/100**) and highest focus share (**63.2%**), whereas `DEV_015` recorded the lowest average Productivity Score (**45.22/100**), experiencing **5.5** interruptions/day on average.

![Developer Productivity Comparison](charts/01_developer_productivity_comparison.png)

![Daily Productivity and Focus Trend](charts/02_daily_productivity_and_focus_trend.png)

### 4.3 Interruptions, Task Switching & Errors

- **Interruption Erosion:** Interruptions strongly degrade focus percentage ($r = -0.667$). Peak team interruptions occurred on `2026-09-09` (90 total interruptions, 6.00/developer).
- **Error Drivers:** Both daily interruptions ($r = 0.394$) and task switches ($r = 0.395$) are positively associated with coding errors.

![Focus vs Interruptions](charts/03_focus_vs_interruptions.png)

![Interruptions and Switches vs Errors](charts/06_interruptions_switches_vs_errors.png)

---

## 5. Flow-State Analysis & Data Scope Limitations

Because the synthetic daily dataset contains aggregated daily logs rather than timestamped focus blocks (`session_start`, `session_end`, or `session_duration_minutes`), CogniStream explicitly disables session-duration claims (longest uninterrupted session, average session length, and time-of-day windows) rather than fabricating estimates. The `analyze_flow_state` engine automatically activates session-level analytics whenever compatible session columns are uploaded.

---

## 6. Estimated Cognitive Workload Methodology & Results

The rule-based estimated workload score (0–100) combines five normalized activity signals:

$$\text{Estimated Workload Score} = 100 \times \Big(0.25\,\tilde{I} + 0.25\,\tilde{S} + 0.20\,\tilde{E} + 0.15\,\tilde{M} + 0.15\,\tilde{F}_{\text{low}}\Big)$$

where $\tilde{I} = \min(\text{interruptions}/12, 1)$, $\tilde{S} = \min(\text{task\_switches}/18, 1)$, $\tilde{E} = \min(\text{error\_rate}/2.5, 1)$, $\tilde{M} = \min(\text{meetings}/6, 1)$, and $\tilde{F}_{\text{low}} = (100 - \text{focus\_percentage})/100$.

- **Low Estimated Workload** ($< 35$): 329 records (54.83%)
- **Medium Estimated Workload** ($35 \le \text{score} < 60$): 227 records (37.83%)
- **High Estimated Workload** ($\ge 60$): 44 records (7.33%)
- **Peak Daily Average:** `2026-09-01` (43.05 / 100)

![Estimated Workload Distribution](charts/04_estimated_workload_distribution.png)

![Correlation Heatmap](charts/05_correlation_heatmap.png)

---

## 7. Recommendations (Grounded in Synthetic Findings)

1. **Protect Quiet Focus Windows:** Given $r = -0.667$ between interruptions and focus percentage, batching non-urgent Slack/meeting requests into structured windows can preserve uninterrupted coding time.
2. **Prioritize Review on Fragmented Days:** Given positive error correlations with interruptions ($r = 0.394$) and task switches ($r = 0.395$), days with elevated context switching warrant extra automated checks or peer review.
3. **Avoid Raw Hours as a KPI:** Because `coding_hours` correlates weakly with `tasks_completed` ($r = 0.078$), evaluation should emphasize focus quality and task completion over raw logged hours.

---

## 8. Limitations & Future Scope

- **Synthetic Data Scope:** Current findings illustrate pipeline capability on synthetic records; real-world deployment requires anonymized telemetry integration (IDE focus plugins, Git commit logs, issue trackers).
- **Session Granularity:** Adding timestamped session logs enables true uninterrupted block duration and circadian productivity analysis.
- **Heuristic Workload Weights:** Default normalization ceilings and thresholds should be calibrated per engineering team before operational use.
