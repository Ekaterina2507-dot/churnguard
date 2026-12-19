"""Validation of customers before scoring: problems are reported as one readable ``ValueError``.

The raw values are checked, because cleaning silently turns text such as ``abc`` into a missing
value or into 0.
"""
import reprlib

import numpy as np
import pandas as pd

import config
from data.clean import get_features, senior_citizen_to_yes_no, standardize_columns

MAX_EXAMPLES = 3


def _describe_rows(values: pd.Series, invalid: pd.Series) -> str:
    """List the first invalid values, e.g. ``row 2: 'abc', row 7: empty and 4 more``."""
    rows = [
        f"row {number}: {'empty' if blank else reprlib.repr(value)}"
        for number, (value, blank, is_invalid) in enumerate(
            zip(values.tolist(), _to_text(values).isna(), invalid), start=1
        )
        if is_invalid
    ]
    hidden = len(rows) - MAX_EXAMPLES
    return ", ".join(rows[:MAX_EXAMPLES]) + (f" and {hidden} more" if hidden > 0 else "")


def _to_text(values: pd.Series) -> pd.Series:
    """Return trimmed text with blank values marked as missing."""
    text = values.astype("string").str.strip()
    return text.mask(text == "")


def _check_numbers(values: pd.Series) -> list[str]:
    """Check that filled-in values are finite and not negative; blanks are handled later."""
    text = _to_text(values)
    numbers = pd.to_numeric(text, errors="coerce").astype("Float64").to_numpy(
        dtype=float, na_value=np.nan
    )
    not_a_number = text.notna().to_numpy() & ~np.isfinite(numbers)
    negative = np.isfinite(numbers) & (numbers < 0)

    problems = []
    if not_a_number.any():
        problems.append(f"{values.name} must be a number ({_describe_rows(values, not_a_number)})")
    if negative.any():
        problems.append(f"{values.name} must be 0 or more ({_describe_rows(values, negative)})")
    return problems


def _check_categories(values: pd.Series) -> list[str]:
    """Check that every value is one of the categories the model knows."""
    allowed = config.ALLOWED_CATEGORIES[values.name]
    is_senior_citizen = values.name == "senior_citizen"
    categories = _to_text(senior_citizen_to_yes_no(values) if is_senior_citizen else values)
    unknown = ~categories.isin(allowed).to_numpy(dtype=bool)
    if not unknown.any():
        return []
    expected = ", ".join(allowed) + (" (or 1, 0)" if is_senior_citizen else "")
    return [f"{values.name} must be one of: {expected} ({_describe_rows(values, unknown)})"]


def validate_customers(raw_customers: pd.DataFrame) -> None:
    """Raise ``ValueError`` describing everything that is wrong with the customers to score.

    Both dataset versions are accepted. Blank numbers are allowed (``total_charges`` is blank for
    brand-new customers, the model imputes the others); blank categories are not.
    """
    if raw_customers.empty:
        raise ValueError("The data is empty: there are no customers to score.")

    data = standardize_columns(raw_customers)
    duplicated = data.columns[data.columns.duplicated()].unique()
    if len(duplicated) > 0:
        raise ValueError(f"Columns given more than once: {', '.join(duplicated)}")
    features = get_features(data)  # reports missing columns

    problems = []
    for column in config.NUMERIC_FEATURES:
        problems += _check_numbers(features[column])
    for column in config.CATEGORICAL_FEATURES:
        problems += _check_categories(features[column])
    if problems:
        raise ValueError("Invalid values: " + "; ".join(problems))
