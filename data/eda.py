"""Exploratory Data Analysis (EDA) script generating churn rate charts."""
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from matplotlib.figure import Figure

import config
from data.clean import clean_data
from data.load import load_raw_data

LOGGER = logging.getLogger(__name__)
TENURE_BINS = [0, 12, 24, 48, float("inf")]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49+"]
BAR_COLOR = "#2E6F95"


def group_tenure(tenure_months: pd.Series) -> pd.Series:
    """Assign each tenure in months to one of the ``TENURE_LABELS`` buckets."""
    return pd.cut(tenure_months, bins=TENURE_BINS, labels=TENURE_LABELS, include_lowest=True) # include_lowest ensures that 0 months is included in the first bin


def _compute_churn_rate(data: pd.DataFrame, group_column: str) -> pd.Series:
    """Return churn rate in percent grouped by ``group_column``."""
    return data.groupby(group_column, observed=False)[config.TARGET_COLUMN].mean() * 100


def _save_churn_bar_chart(
    rates: pd.Series,
    title: str,
    xlabel: str,
    output_path: Path,
) -> Path:
    """Render and save a vertical bar chart of churn rates."""
    # Figure is used directly instead of pyplot, so no display or global backend is needed.
    figure = Figure(figsize=(9, 5))
    axis = figure.add_subplot()
    bars = axis.bar(rates.index.astype(str), rates.to_numpy(), color=BAR_COLOR, width=0.6) # bars are centered on x-ticks
    axis.bar_label(bars, fmt="%.1f%%", padding=3) # show values on top of bars
    axis.margins(y=0.12)
    axis.set_title(title, fontsize=13, fontweight="bold", pad=12)
    axis.set_xlabel(xlabel, fontsize=11)
    axis.set_ylabel("Churn rate (%)", fontsize=11)
    figure.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    LOGGER.info("Saved EDA figure to %s", output_path)
    return output_path


def plot_churn_by_contract(data: pd.DataFrame, output_dir: Path = config.FIGURES_DIR) -> Path:
    """Save a bar chart showing churn rate by contract type."""
    rates = _compute_churn_rate(data, "contract").sort_values(ascending=False)
    return _save_churn_bar_chart(
        rates=rates,
        title="Churn Rate by Contract Type",
        xlabel="Contract Type",
        output_path=output_dir / "churn_by_contract.png",
    )


def plot_churn_by_tenure(data: pd.DataFrame, output_dir: Path = config.FIGURES_DIR) -> Path:
    """Save a bar chart showing churn rate by customer tenure buckets (months)."""
    plot_data = data.assign(tenure_group=group_tenure(data["tenure_months"]))
    return _save_churn_bar_chart(
        rates=_compute_churn_rate(plot_data, "tenure_group"),
        title="Churn Rate by Customer Tenure",
        xlabel="Tenure (months)",
        output_path=output_dir / "churn_by_tenure.png",
    )


def plot_churn_by_payment(data: pd.DataFrame, output_dir: Path = config.FIGURES_DIR) -> Path:
    """Save a bar chart showing churn rate by payment method."""
    rates = _compute_churn_rate(data, "payment_method").sort_values(ascending=False)
    return _save_churn_bar_chart(
        rates=rates,
        title="Churn Rate by Payment Method",
        xlabel="Payment Method",
        output_path=output_dir / "churn_by_payment.png",
    )


def plot_churn_by_internet(data: pd.DataFrame, output_dir: Path = config.FIGURES_DIR) -> Path:
    """Save a bar chart showing churn rate by internet service type."""
    rates = _compute_churn_rate(data, "internet_service").sort_values(ascending=False)
    return _save_churn_bar_chart(
        rates=rates,
        title="Churn Rate by Internet Service Type",
        xlabel="Internet Service",
        output_path=output_dir / "churn_by_internet.png",
    )


def generate_all_plots(
    data: Optional[pd.DataFrame] = None,
    output_dir: Path = config.FIGURES_DIR,
) -> list[Path]:
    """Generate all four EDA churn charts and return paths to saved files."""
    if data is None:
        data = clean_data(load_raw_data())
    if config.TARGET_COLUMN not in data.columns or data[config.TARGET_COLUMN].isna().all():
        raise ValueError("The dataset has no churn labels, so the charts cannot be created.")
    labelled = data.dropna(subset=[config.TARGET_COLUMN])
    return [
        plot_churn_by_contract(labelled, output_dir),
        plot_churn_by_tenure(labelled, output_dir),
        plot_churn_by_payment(labelled, output_dir),
        plot_churn_by_internet(labelled, output_dir),
    ]


def main() -> None:
    """CLI entry point for ``python -m data.eda``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    saved_paths = generate_all_plots()
    print(f"Generated {len(saved_paths)} EDA plots in {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
