"""Tests of the input validation."""
import io

import pandas as pd
import pytest

from app.ui import read_uploaded_file
from data.clean import clean_data
from data.validate import validate_customers
from model.predict import score_customers
from tests.conftest import make_raw_customers


def with_value(column: str, value, rows: int = 5) -> pd.DataFrame:
    """Return valid customers with ``value`` put into ``column`` of the second row."""
    customers = make_raw_customers(rows=rows, seed=3)
    customers[column] = customers[column].astype(object)
    customers.loc[1, column] = value
    return customers


def test_valid_customers_of_both_dataset_versions_are_accepted(raw_customers):
    """The IBM CSV and the Excel naming pass, including blank charges of new customers."""
    assert (raw_customers["TotalCharges"] == " ").any()
    validate_customers(raw_customers)
    excel_style = raw_customers.rename(
        columns={"tenure": "Tenure Months", "SeniorCitizen": "Senior Citizen"}
    )
    excel_style["Senior Citizen"] = excel_style["Senior Citizen"].map({0: "No", 1: "Yes"})
    validate_customers(excel_style)


def test_empty_data_is_rejected(raw_customers):
    """No columns at all and a header without rows are both reported as empty."""
    for data in (pd.DataFrame(), raw_customers.iloc[:0]):
        with pytest.raises(ValueError, match="data is empty"):
            validate_customers(data)


def test_missing_and_duplicated_columns_are_named(raw_customers):
    """The message names the columns that are missing or given twice."""
    with pytest.raises(ValueError, match="Missing required columns: tenure_months, contract"):
        validate_customers(raw_customers.drop(columns=["tenure", "Contract"]))
    with pytest.raises(ValueError, match="more than once: tenure_months"):
        validate_customers(raw_customers.assign(**{"Tenure Months": 1}))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("tenure", -1, r"tenure_months must be 0 or more \(row 2: -1\)"),
        ("MonthlyCharges", -0.5, r"monthly_charges must be 0 or more \(row 2: -0.5\)"),
        ("TotalCharges", "-10", r"total_charges must be 0 or more \(row 2: '-10'\)"),
        ("tenure", "abc", r"tenure_months must be a number \(row 2: 'abc'\)"),
        ("TotalCharges", "12,50", r"total_charges must be a number \(row 2: '12,50'\)"),
        ("MonthlyCharges", float("inf"), r"monthly_charges must be a number \(row 2: inf\)"),
        ("Contract", "Weekly", r"contract must be one of: Month-to-month, .*\(row 2: 'Weekly'\)"),
        ("Partner", None, r"partner must be one of: Yes, No \(row 2: empty\)"),
        ("SeniorCitizen", 2, r"senior_citizen must be one of: .*\(row 2: 2\)"),
    ],
)
def test_invalid_value_is_reported_with_column_and_row(column, value, message):
    """Wrong ranges, types and categories are described precisely."""
    with pytest.raises(ValueError, match=message):
        validate_customers(with_value(column, value))


def test_all_problems_are_reported_at_once_and_long_lists_are_shortened():
    """One message covers every wrong column, but shows only a few example rows."""
    customers = with_value("Contract", "Weekly").assign(tenure=-1)
    with pytest.raises(ValueError) as error:
        validate_customers(customers)
    assert "row 3: -1 and 2 more" in str(error.value)
    assert "'Weekly'" in str(error.value)


@pytest.mark.parametrize("value", [1, "1", "Yes"])
def test_senior_citizen_formats_are_accepted_and_unified(value):
    """0/1 as numbers or text and Yes/No mean the same after cleaning."""
    customers = with_value("SeniorCitizen", value)
    validate_customers(customers)
    cleaned = clean_data(customers)["senior_citizen"]
    assert cleaned[1] == "Yes"
    assert set(cleaned) <= {"Yes", "No"}


def test_score_customers_validates_before_using_the_model(monkeypatch):
    """Invalid customers are rejected before the model is even loaded."""
    monkeypatch.setattr("model.predict.load_model", lambda: pytest.fail("model was loaded"))
    with pytest.raises(ValueError, match="contract must be one of"):
        score_customers(with_value("Contract", "Weekly"))


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("empty.csv", b"", "file is empty"),
        ("broken.csv", b"a,b\n1,2\n1,2,3\n", "damaged"),
        ("fake.xlsx", b"not an Excel file", "damaged"),
    ],
)
def test_unreadable_upload_gives_readable_error(name, content, message):
    """Empty and damaged uploads raise ``ValueError``, which the web app displays."""
    uploaded_file = io.BytesIO(content)
    uploaded_file.name = name
    with pytest.raises(ValueError, match=message):
        read_uploaded_file(uploaded_file)
