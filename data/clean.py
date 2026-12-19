"""Cleaning and feature preparation shared by model training and prediction.

Both versions of the dataset are supported: the Kaggle/IBM Cognos Excel file
(``Tenure Months``, ``Churn Value``, ...) and the IBM CSV (``tenure``, ``Churn``, ...).
"""
import re

import pandas as pd

import config

COLUMN_ALIASES = {"tenure": "tenure_months"}
YES_NO_TO_BINARY = {"yes": 1, "no": 0}
NUMBER_TO_YES_NO = {0: "No", 1: "Yes"}


def to_snake_case(name: str) -> str:
    """Convert ``Tenure Months`` / ``customerID`` / ``StreamingTV`` to snake_case."""
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name.strip())
    name = re.sub(r"[\s\-]+", "_", name)
    return name.lower()


def standardize_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Rename all columns to snake_case and unify the names used by both dataset versions."""
    renamed = data.rename(columns=lambda column: to_snake_case(str(column)))
    return renamed.rename(columns=COLUMN_ALIASES)


def _strip_text_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Remove leading and trailing whitespace from all text columns."""
    for column in data.columns:
        if pd.api.types.is_string_dtype(data[column]) or data[column].dtype == object:
            data[column] = data[column].astype("string").str.strip()
    return data


def _to_binary(series: pd.Series) -> pd.Series:
    """Turn a Yes/No or 0/1 column into numbers 1 (churned) and 0 (stayed)."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype("float")
    return series.astype("string").str.strip().str.lower().map(YES_NO_TO_BINARY).astype("float")


def senior_citizen_to_yes_no(series: pd.Series) -> pd.Series:
    """Turn 0/1 (numbers or text) into No/Yes; values that are already Yes/No stay the same."""
    if pd.api.types.is_numeric_dtype(series):
        return series.map(NUMBER_TO_YES_NO)
    text_to_yes_no = {str(number): answer for number, answer in NUMBER_TO_YES_NO.items()}
    return series.astype("string").str.strip().replace(text_to_yes_no)


def _prepare_target(data: pd.DataFrame) -> pd.DataFrame:
    """Create the ``churn`` column (1/0) from whichever source column the dataset has."""
    if config.TARGET_COLUMN not in data.columns:
        for source in config.TARGET_SOURCE_COLUMNS:
            if source in data.columns:
                data[config.TARGET_COLUMN] = data[source]
                break
    if config.TARGET_COLUMN in data.columns:
        data[config.TARGET_COLUMN] = _to_binary(data[config.TARGET_COLUMN])
    return data


def clean_data(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of ``raw_data`` without leakage columns.

    Steps: standardise column names, trim text, convert numeric columns, fill the blank
    ``total_charges`` of brand-new customers with 0, unify ``senior_citizen`` to Yes/No,
    create the binary target and drop columns that leak the answer.
    """
    data = standardize_columns(raw_data.copy())
    data = _strip_text_columns(data)

    for column in config.NUMERIC_FEATURES:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    if "total_charges" in data.columns:
        # Customers with tenure 0 have an empty value because they have not been billed yet.
        data["total_charges"] = data["total_charges"].fillna(0.0)

    if "senior_citizen" in data.columns:
        data["senior_citizen"] = senior_citizen_to_yes_no(data["senior_citizen"])

    data = _prepare_target(data)
    columns_to_drop = config.LEAKAGE_COLUMNS + config.IGNORED_COLUMNS
    return data.drop(columns=columns_to_drop, errors="ignore")


def get_features(cleaned_data: pd.DataFrame) -> pd.DataFrame:
    """Select the model input columns and fail with a clear message if some are missing."""
    missing = [column for column in config.FEATURE_COLUMNS if column not in cleaned_data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    return cleaned_data[config.FEATURE_COLUMNS].copy()


def split_features_target(cleaned_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(features, target)`` for training; rows without a known target are dropped."""
    if config.TARGET_COLUMN not in cleaned_data.columns:
        raise ValueError("The dataset has no churn column, so the model cannot be trained.")
    labelled = cleaned_data.dropna(subset=[config.TARGET_COLUMN])
    return get_features(labelled), labelled[config.TARGET_COLUMN].astype(int)
