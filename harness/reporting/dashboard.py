"""
RAGPatrol — Streamlit interactive observability dashboard.

Provides metric trend tracking over time, run inspection, and side-by-side configuration analysis.
Run with: streamlit run harness/reporting/dashboard.py
"""

import math
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import select

# Ensure harness is importable when running via `streamlit run harness/reporting/dashboard.py`
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    import streamlit as st
except ImportError:
    st = None  # type: ignore[assignment]

from harness.config import get_settings, load_env_file  # noqa: E402
from harness.storage.db import DatabaseManager  # noqa: E402
from harness.storage.models import EvalRun  # noqa: E402


def load_data() -> pd.DataFrame:
    """Load all evaluation runs from the database into a Pandas DataFrame for dashboard rendering."""
    load_env_file()
    settings = get_settings()
    with DatabaseManager(database_url=settings.storage.database_url) as db, db.get_session() as session:
        runs = session.scalars(select(EvalRun).order_by(EvalRun.timestamp.asc(), EvalRun.id.asc())).all()
        run_data = []
        for r in runs:
            row = {
                "run_id": r.id,
                "timestamp": r.timestamp,
                "config_name": r.config_name,
                "stage": r.stage,
                "cache_state": r.cache_state,
                "git_commit": r.git_commit_sha[:7] if r.git_commit_sha else "N/A",
                "total_queries": r.total_queries,
            }
            for m in r.metrics:
                if m.category is None:
                    row[m.metric_name] = m.value
            run_data.append(row)
    return pd.DataFrame(run_data)


def _format_kpi_value(row: pd.Series, key: str, is_percent: bool = True) -> str:
    """Format a KPI metric value from a run row, returning 'N/A' when missing or non-finite."""
    val = row.get(key)
    if val is None or not pd.notna(val) or isinstance(val, bool):
        return "N/A"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(num):
        return "N/A"
    return f"{num * 100:.1f}%" if is_percent else f"{num:.1f} ms"


def _parse_timestamps(series: pd.Series) -> pd.Series:
    """Parse timestamps as UTC datetimes, falling back gracefully on naive or mixed formats."""
    try:
        parsed = pd.to_datetime(series, format="ISO8601", utc=True)
    except (ValueError, TypeError):
        parsed = pd.to_datetime(series, utc=True, errors="coerce")
    if getattr(parsed.dt, "tz", None) is None:
        parsed = parsed.dt.tz_localize("UTC")
    return parsed


def _build_unique_time_labels(df: pd.DataFrame) -> pd.Series:
    """Build unique formatted timestamp labels, appending run-id or counter suffixes on collisions."""
    ts = _parse_timestamps(df["timestamp"])
    base_labels = ts.dt.strftime("%m-%d %H:%M").fillna("unknown")
    duplicated_mask = base_labels.duplicated(keep=False)
    has_run_id = "run_id" in df.columns

    labels: list[str] = []
    seen: set[str] = set()
    for pos, (label, is_dup) in enumerate(zip(base_labels, duplicated_mask, strict=True)):
        candidate = label
        if is_dup:
            if has_run_id:
                raw_id = df["run_id"].iloc[pos]
                if pd.notna(raw_id) and str(raw_id).strip():
                    candidate = f"{label} ({str(raw_id).strip()})"
            if candidate == label or candidate in seen:
                idx = 1
                base_candidate = candidate
                candidate = f"{base_candidate} #{idx}"
                while candidate in seen:
                    idx += 1
                    candidate = f"{base_candidate} #{idx}"
        seen.add(candidate)
        labels.append(candidate)

    return pd.Series(labels, index=df.index)


def _prepare_chart_df(df: pd.DataFrame, metric_cols: list[str]) -> pd.DataFrame | None:
    """Build a metric DataFrame indexed by unique timestamp labels for Streamlit line charts."""
    if "timestamp" not in df.columns:
        return None
    avail_cols = [c for c in metric_cols if c in df.columns]
    if not avail_cols:
        return None
    chart_df = df[avail_cols].copy()
    chart_df.index = _build_unique_time_labels(df)
    chart_df.index.name = "timestamp"
    return chart_df


def main() -> None:
    """Launch the Streamlit interactive observability dashboard."""
    if st is None:
        print("Streamlit is not installed. Run: pip install streamlit")
        sys.exit(1)

    st.set_page_config(page_title="RAGPatrol Dashboard", layout="wide")
    st.title("RAGPatrol — LLM Evaluation & Observability Dashboard")
    st.markdown("Automated quality gating, latency profiling, and regression tracking over time.")

    df = load_data()

    if df.empty:
        st.warning("No evaluation runs found in database. Execute `python -m harness.runner` to seed runs.")
        return

    # Sidebar filtering
    configs = sorted(df["config_name"].unique())
    selected_config = st.sidebar.selectbox("Select Configuration", options=["All"] + configs)

    filtered_df = df if selected_config == "All" else df[df["config_name"] == selected_config]

    # Overview KPI Cards
    latest_run = filtered_df.iloc[-1]
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Latest F1", _format_kpi_value(latest_run, "retrieval_f1", is_percent=True))
    with col2:
        st.metric("Latest Precision", _format_kpi_value(latest_run, "retrieval_precision", is_percent=True))
    with col3:
        st.metric("Faithfulness", _format_kpi_value(latest_run, "faithfulness_avg", is_percent=True))
    with col4:
        st.metric("p50 Latency", _format_kpi_value(latest_run, "latency_p50", is_percent=False))
    with col5:
        st.metric("p95 Latency", _format_kpi_value(latest_run, "latency_p95", is_percent=False))

    # Trend Charts
    st.subheader("Metric Trends Over Time")
    trend_df = _prepare_chart_df(
        filtered_df,
        ["retrieval_precision", "retrieval_recall", "retrieval_f1", "faithfulness_avg"],
    )
    if trend_df is not None:
        st.line_chart(trend_df)

    st.subheader("Latency Percentiles (p50 / p95 / p99)")
    lat_df = _prepare_chart_df(filtered_df, ["latency_p50", "latency_p95", "latency_p99"])
    if lat_df is not None:
        st.line_chart(lat_df)

    # Recent Runs Table
    st.subheader("Historical Evaluation Runs")
    table_df = filtered_df.copy()
    table_df["timestamp"] = _parse_timestamps(table_df["timestamp"])
    st.dataframe(table_df.sort_values(by="timestamp", ascending=False), use_container_width=True)


if __name__ == "__main__":
    main()
