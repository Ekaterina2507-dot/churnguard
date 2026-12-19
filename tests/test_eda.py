"""Tests of the EDA charts."""
import pandas as pd
import pytest

import config
from data.clean import clean_data
from data.eda import generate_all_plots, group_tenure


def test_generate_all_plots_saves_four_png_files(raw_customers, tmp_path):
    """All charts required by the report are saved as valid PNG files."""
    paths = generate_all_plots(clean_data(raw_customers), tmp_path / "figures")
    assert {path.name for path in paths} == {
        "churn_by_contract.png",
        "churn_by_tenure.png",
        "churn_by_payment.png",
        "churn_by_internet.png",
    }
    for path in paths:
        assert path.read_bytes().startswith(b"\x89PNG")


def test_group_tenure_boundaries():
    """Brand-new customers (tenure 0) are kept and bucket edges match the labels."""
    groups = group_tenure(pd.Series([0, 12, 13, 24, 25, 48, 49, 72]))
    assert groups.tolist() == [
        "0-12", "0-12", "13-24", "13-24", "25-48", "25-48", "49+", "49+",
    ]


def test_generate_all_plots_requires_churn_labels(raw_customers, tmp_path):
    """A missing or empty churn column gives a readable error and saves no charts."""
    cleaned = clean_data(raw_customers)
    unlabelled = cleaned.drop(columns=config.TARGET_COLUMN)
    empty_labels = cleaned.assign(**{config.TARGET_COLUMN: float("nan")})
    for data in (unlabelled, empty_labels):
        with pytest.raises(ValueError, match="no churn labels"):
            generate_all_plots(data, tmp_path)
    assert not list(tmp_path.iterdir())
