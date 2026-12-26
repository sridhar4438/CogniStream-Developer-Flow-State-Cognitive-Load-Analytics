"""Main entrypoint for CogniStream – Developer Analytics Platform."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard import (
    cognitive_load as cognitive_load_page,
    flow_state as flow_state_page,
    overview as overview_page,
    productivity as productivity_page,
    reports as reports_page,
)
from src.analysis import prepare_analytics_dataframe
from src.cognitive_load import WORKLOAD_CATEGORIES
from src.data_cleaning import CleaningReport, clean_dataset
from src.data_loader import DataLoadError, load_dataset
from src.data_validation import validate_dataset


DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "developer_activity.csv"
DEFAULT_CLEANED_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"


st.set_page_config(
    page_title="CogniStream – Developer Analytics Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle modern CSS styling for KPI cards and headers
st.markdown(
    """
    <style>
        div[data-testid="stMetric"] {
            background-color: rgba(37, 99, 235, 0.05);
            border: 1px solid rgba(37, 99, 235, 0.16);
            padding: 12px 14px;
            border-radius: 10px;
        }
        div[data-testid="stMetricLabel"] > div {
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_default_dataset() -> tuple[pd.DataFrame, CleaningReport]:
    """Load and clean the default synthetic dataset."""
    source_path = DEFAULT_RAW_PATH if DEFAULT_RAW_PATH.exists() else DEFAULT_CLEANED_PATH
    raw_df = load_dataset(source_path)
    cleaned_df, report = clean_dataset(raw_df)
    enriched_df = prepare_analytics_dataframe(cleaned_df)
    return enriched_df, report


def _reset_filters(all_devs: list[str], min_date, max_date) -> None:
    st.session_state["selected_devs"] = all_devs
    st.session_state["date_range"] = (min_date, max_date)
    st.session_state["selected_workloads"] = list(WORKLOAD_CATEGORIES)
    st.session_state["prod_range"] = (0.0, 100.0)


def main() -> None:
    """Run the CogniStream Streamlit application."""
    st.title("CogniStream – Developer Analytics Platform")

    with st.sidebar:
        st.markdown("## Navigation")
        page = st.radio(
            "Select View",
            options=[
                "Overview",
                "Productivity Analysis",
                "Flow-State Analysis",
                "Cognitive Load Analysis",
                "Insights & Reports",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("## Dataset Source")
        uploaded_file = st.file_uploader(
            "Upload Developer Activity CSV/Excel",
            type=["csv", "xlsx", "xls"],
            help="Upload a compatible file with the 12 standard developer activity columns.",
        )

    active_df: pd.DataFrame
    active_report: CleaningReport | None = None
    data_label = "Default Synthetic Dataset (15 devs × 40 days)"

    if uploaded_file is not None:
        try:
            raw_uploaded = load_dataset(uploaded_file, filename=uploaded_file.name)
            validation = validate_dataset(raw_uploaded)
            if not validation.is_valid:
                st.error(
                    "Uploaded dataset failed validation:\n- "
                    + "\n- ".join(validation.errors)
                )
                st.stop()
            if validation.warnings:
                with st.sidebar:
                    st.warning(
                        f"Data quality notices ({len(validation.warnings)}): "
                        "auto-repaired during cleaning."
                    )
            cleaned_uploaded, active_report = clean_dataset(raw_uploaded)
            active_df = prepare_analytics_dataframe(cleaned_uploaded)
            data_label = f"Uploaded File: {uploaded_file.name}"
        except (DataLoadError, ValueError) as exc:
            st.error(f"Could not process uploaded file '{uploaded_file.name}': {exc}")
            st.stop()
    else:
        active_df, active_report = load_default_dataset()

    # Global Filters
    all_devs = sorted(active_df["developer_id"].unique().tolist())
    min_date = active_df["date"].min().date()
    max_date = active_df["date"].max().date()

    # Initialize or resync filter state if dataset changed
    dataset_sig = f"{data_label}:{len(active_df)}:{min_date}:{max_date}"
    if st.session_state.get("dataset_sig") != dataset_sig:
        st.session_state["dataset_sig"] = dataset_sig
        _reset_filters(all_devs, min_date, max_date)

    with st.sidebar:
        st.divider()
        st.markdown("## Global Filters")
        if st.button("Reset Filters", width="stretch"):
            _reset_filters(all_devs, min_date, max_date)
            st.rerun()

        selected_devs = st.multiselect(
            "Developers",
            options=all_devs,
            key="selected_devs",
            help="Filter analytics to specific developer IDs.",
        )

        date_selection = st.date_input(
            "Date Range",
            min_value=min_date,
            max_value=max_date,
            key="date_range",
            help="Select start and end dates for analysis.",
        )

        selected_workloads = st.multiselect(
            "Est. Workload Category",
            options=list(WORKLOAD_CATEGORIES),
            key="selected_workloads",
            help="Filter by activity-based estimated cognitive workload tier.",
        )

        prod_range = st.slider(
            "Productivity Score Range",
            min_value=0.0,
            max_value=100.0,
            step=1.0,
            key="prod_range",
            help="Filter records within a composite productivity score window.",
        )

        st.divider()
        st.caption(f"**Active Source:** {data_label}")
        if uploaded_file is None:
            st.caption(
                "Note: Default data is synthetic (`seed=42`) and intended for "
                "analytical demonstration only."
            )

    # Apply global filters safely
    if isinstance(date_selection, tuple) and len(date_selection) == 2:
        start_d, end_d = date_selection
    elif isinstance(date_selection, tuple) and len(date_selection) == 1:
        start_d = end_d = date_selection[0]
    else:
        start_d = end_d = date_selection

    mask = (
        active_df["developer_id"].isin(selected_devs)
        & (active_df["date"].dt.date >= start_d)
        & (active_df["date"].dt.date <= end_d)
        & active_df["estimated_workload_category"].isin(selected_workloads)
        & (active_df["productivity_score"] >= prod_range[0])
        & (active_df["productivity_score"] <= prod_range[1])
    )
    filtered_df = active_df.loc[mask].copy()

    # Route selected page
    if page == "Overview":
        overview_page.render(filtered_df)
    elif page == "Productivity Analysis":
        productivity_page.render(filtered_df)
    elif page == "Flow-State Analysis":
        flow_state_page.render(filtered_df)
    elif page == "Cognitive Load Analysis":
        cognitive_load_page.render(filtered_df)
    elif page == "Insights & Reports":
        reports_page.render(
            filtered_df,
            cleaning_report=active_report,
            data_label=data_label,
        )


if __name__ == "__main__":
    main()
