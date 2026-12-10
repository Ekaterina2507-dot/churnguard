"""Tests of the data layer."""
import pandas as pd
import pytest

import config
from data.clean import clean_data, get_features, split_features_target, to_snake_case
from data.split import split_train_test


def test_to_snake_case_handles_both_dataset_styles():
    """Names from the Excel and the CSV version end up identical."""
    assert to_snake_case("Tenure Months") == "tenure_months"
    assert to_snake_case("customerID") == "customer_id"
    assert to_snake_case("StreamingTV") == "streaming_tv"
    assert to_snake_case("Streaming TV") == "streaming_tv"
    assert to_snake_case("CLTV") == "cltv"


def test_clean_data_fixes_csv_format(raw_customers):
    """Blank total charges become 0, senior citizen becomes Yes/No, target is 0/1."""
    cleaned = clean_data(raw_customers)
    assert cleaned["total_charges"].notna().all()
    assert set(cleaned["senior_citizen"].unique()) <= {"Yes", "No"}
    assert set(cleaned[config.TARGET_COLUMN].unique()) <= {0.0, 1.0}
    assert "tenure_months" in cleaned.columns


def test_clean_data_removes_leakage_from_excel_format():
    """The Kaggle Excel version contains columns that reveal the answer; they must go."""
    excel_style = pd.DataFrame(
        {
            "CustomerID": ["a"],
            "Tenure Months": [5],
            "Churn Label": ["Yes"],
            "Churn Value": [1],
            "Churn Score": [90],
            "CLTV": [3000],
            "Churn Reason": ["Price"],
            "City": ["Los Angeles"],
        }
    )
    cleaned = clean_data(excel_style)
    for column in config.LEAKAGE_COLUMNS + config.IGNORED_COLUMNS:
        assert column not in cleaned.columns
    assert cleaned.loc[0, config.TARGET_COLUMN] == 1


def test_get_features_reports_missing_columns():
    """Uploading a file with wrong columns gives a readable error."""
    with pytest.raises(ValueError, match="Missing required columns"):
        get_features(pd.DataFrame({"gender": ["Male"]}))


def test_split_keeps_all_rows_and_class_balance(raw_customers):
    """The split is stratified: churn share is about the same in both parts."""
    features, target = split_features_target(clean_data(raw_customers))
    features_train, features_test, target_train, target_test = split_train_test(features, target)
    assert len(features_train) + len(features_test) == len(features)
    assert abs(target_train.mean() - target_test.mean()) < 0.02
