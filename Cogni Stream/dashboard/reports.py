"""Insights and Reports page for CogniStream."""

from __future__ import annotations

import io
import zipfile
import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis import compute_correlation_matrix, compute_developer_summary
from src.data_cleaning import CleaningReport
from src.insights import generate_analytical_markdown_report, generate_insights


def _build_chart_bundle_bytes(df: pd.DataFrame) -> bytes:
    """Create an in-memory ZIP archive of interactive HTML Plotly charts for the active slice."""
    dev_summary = compute_developer_summary(df)
    fig_prod = px.bar(
        dev_summary.sort_values("avg_productivity_score", ascending=True),
        x="avg_productivity_score",
        y="developer_id",
        orientation="h",
        title="Developer Average Productivity Score",
    )
    fig_focus = px.scatter(
        df,
        x="interruptions",
        y="focus_percentage",
        color="estimated_workload_category",
        title="Focus Percentage vs. Interruptions",
    )
    fig_wl = px.histogram(
        df,
        x="estimated_workload_score",
        color="estimated_workload_category",
        title="Estimated Cognitive Workload Score Distribution",
    )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("developer_productivity.html", fig_prod.to_html(include_plotlyjs="cdn"))
        zf.writestr("focus_vs_interruptions.html", fig_focus.to_html(include_plotlyjs="cdn"))
        zf.writestr("estimated_workload_distribution.html", fig_wl.to_html(include_plotlyjs="cdn"))
    buffer.seek(0)
    return buffer.getvalue()


def render(
    df: pd.DataFrame,
    cleaning_report: CleaningReport | None = None,
    data_label: str = "Synthetic Developer Activity Dataset",
) -> None:
    """Render Page 5: Automated Insights & Downloadable Reports."""
    st.header("Automated Insights & Reports")
    st.caption(
        "Data-backed analytical highlights, correlation checks, data quality logs, "
        "and downloadable datasets and reports."
    )

    if df.empty:
        st.warning("No records match the active filters.")
        return

    insights = generate_insights(df)
    dev_summary = compute_developer_summary(df)

    col_hi, col_rec = st.columns(2)
    with col_hi:
        st.subheader("Key Data-Backed Insights")
        for item in insights["highlights"]:
            st.markdown(f"- {item}")

    with col_rec:
        st.subheader("Supported Recommendations")
        for rec in insights["recommendations"]:
            st.markdown(f"- {rec}")

    st.divider()

    # Correlation table / heatmap
    st.subheader("Metric Correlation Matrix")
    corr = compute_correlation_matrix(df)
    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig_corr.update_layout(height=450, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_corr, width="stretch")

    # Data quality summary & cleaned dataset preview
    with st.expander("Data Quality & Cleaning Summary", expanded=False):
        if cleaning_report is not None:
            st.markdown(cleaning_report.to_markdown())
        else:
            st.info("Pre-cleaned dataset loaded.")

    with st.expander("Preview Filtered Cleaned Dataset", expanded=False):
        preview_df = df.copy()
        preview_df["date"] = pd.to_datetime(preview_df["date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(preview_df, width="stretch", hide_index=True)

    st.divider()

    # Downloads section
    st.subheader("Download Datasets, Charts & Reports")

    export_df = df.copy()
    export_df["date"] = pd.to_datetime(export_df["date"]).dt.strftime("%Y-%m-%d")
    cleaned_csv = export_df.to_csv(index=False).encode("utf-8")
    summary_csv = dev_summary.to_csv(index=False).encode("utf-8")
    report_md = generate_analytical_markdown_report(df, data_label=data_label).encode("utf-8")
    charts_zip = _build_chart_bundle_bytes(df)

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        label="Download Cleaned Data (CSV)",
        data=cleaned_csv,
        file_name="cognistream_cleaned_data.csv",
        mime="text/csv",
        width="stretch",
    )
    d2.download_button(
        label="Download Summary Stats (CSV)",
        data=summary_csv,
        file_name="cognistream_developer_summary.csv",
        mime="text/csv",
        width="stretch",
    )
    d3.download_button(
        label="Download Interactive Charts (ZIP)",
        data=charts_zip,
        file_name="cognistream_charts.zip",
        mime="application/zip",
        width="stretch",
    )
    d4.download_button(
        label="Download Analytical Report (MD)",
        data=report_md,
        file_name="cognistream_analytical_report.md",
        mime="text/markdown",
        width="stretch",
    )
