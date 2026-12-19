"""Streamlit web interface: upload customers, get a ranking of those likely to leave."""
from zipfile import BadZipFile

import pandas as pd
import streamlit as st

from data.load import load_raw_data
from model.predict import ensure_model, load_metrics, score_customers

RISK_LEVELS = ["high", "medium", "low"]
DEMO_SAMPLE_SIZE = 300


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Read an uploaded CSV or Excel file; raises ``ValueError`` if it is empty or damaged."""
    try:
        if uploaded_file.name.lower().endswith(".xlsx"):
            return pd.read_excel(uploaded_file)
        return pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError as error:
        raise ValueError("The file is empty.") from error
    except (ValueError, KeyError, BadZipFile) as error:  # KeyError: a zip that is not Excel
        raise ValueError("The file is damaged or is not a valid CSV/Excel file.") from error


def render_sidebar() -> None:
    """Show information about the model in the sidebar."""
    st.sidebar.header("About the model")
    metrics = load_metrics()
    if not metrics:
        st.sidebar.write("No metrics available yet.")
        return
    st.sidebar.write(f"Model: **{metrics['best_model']}**")
    for name, value in metrics["test_metrics"].items():
        st.sidebar.write(f"{name}: {value:.3f}")
    st.sidebar.caption("Metrics measured on 20% of customers the model never saw.")


def render_results(scored: pd.DataFrame) -> None:
    """Show summary numbers, a filterable ranking and a download button."""
    high_risk = int((scored["risk_level"] == "high").sum())
    first, second, third = st.columns(3)
    first.metric("Customers", len(scored))
    second.metric("High risk", high_risk)
    third.metric("Share at high risk", f"{high_risk / len(scored):.0%}")

    selected = st.multiselect("Show risk levels", RISK_LEVELS, default=["high", "medium"])
    display = scored[scored["risk_level"].isin(selected)].copy()
    display["churn_probability"] = (display["churn_probability"] * 100).round(1)
    display = display.rename(columns={"churn_probability": "churn_probability_%"})
    st.dataframe(display, width="stretch", hide_index=True)
    st.download_button(
        "Download full ranking (CSV)", scored.to_csv(index=False), "churn_ranking.csv", "text/csv"
    )


def main() -> None:
    """Build the page."""
    st.set_page_config(page_title="ChurnGuard", page_icon="🛡️", layout="wide")
    st.title("🛡️ ChurnGuard")
    st.write(
        "Upload a list of customers (CSV or Excel) and see who is most likely to leave, "
        "and why - so you can offer a discount only to those who need it."
    )
    with st.spinner("Preparing the model (the first start can take a minute)..."):
        ensure_model()
    render_sidebar()

    uploaded_file = st.file_uploader("Customer file", type=["csv", "xlsx"])
    use_demo = st.checkbox("No file? Use demo customers from the dataset")

    if uploaded_file is None and not use_demo:
        st.info("Upload a file or tick the demo option to start.")
        return

    try:
        if uploaded_file is not None:
            customers = read_uploaded_file(uploaded_file)
        else:
            customers = load_raw_data().sample(DEMO_SAMPLE_SIZE, random_state=1)
        scored = score_customers(customers)
    except ValueError as error:
        st.error(f"Could not score the file: {error}")
        return
    render_results(scored)
