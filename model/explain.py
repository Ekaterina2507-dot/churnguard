"""Explanation of single predictions with SHAP: which features push a customer towards churn."""
import logging

import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

import config

LOGGER = logging.getLogger(__name__)


def readable_feature_name(encoded_name: str) -> str:
    """Turn ``categorical__contract_Month-to-month`` into ``contract = Month-to-month``."""
    name = encoded_name.split("__", maxsplit=1)[-1]
    for feature in config.CATEGORICAL_FEATURES:
        if name.startswith(feature + "_"):
            return f"{feature} = {name[len(feature) + 1:]}"
    return name


def describe_factor(name: str, customer: pd.Series) -> str:
    """Add the customer's own value to numeric features, e.g. ``tenure_months = 3``."""
    if name in config.NUMERIC_FEATURES:
        return f"{name} = {customer[name]:g}"
    return name


def _shap_values(classifier, matrix, background):
    """Compute SHAP values for the churn class with the explainer that fits the model type."""
    if isinstance(classifier, LogisticRegression):
        explainer = shap.LinearExplainer(classifier, background)
        values = explainer.shap_values(matrix)
    else:
        values = shap.TreeExplainer(classifier).shap_values(matrix)
    if isinstance(values, list):  # older SHAP versions return one array per class
        values = values[1]
    if values.ndim == 3:  # newer SHAP versions return (rows, features, classes)
        values = values[:, :, 1]
    return values


def top_risk_factors(pipeline, features: pd.DataFrame, top_n: int = 0) -> list[str]:
    """Return, for every customer, the features that raise churn risk the most.

    Each item looks like ``"contract = Month-to-month; tenure_months = 3"``. An empty string is
    returned for a customer without any risk-increasing feature.
    """
    top_n = top_n or config.TOP_FACTORS_COUNT
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    names = [readable_feature_name(name) for name in preprocessor.get_feature_names_out()]

    background = preprocessor.transform(pd.read_csv(config.BACKGROUND_PATH))
    values = _shap_values(classifier, preprocessor.transform(features), background)

    explanations = []
    for position, row in enumerate(values):
        strongest = row.argsort()[::-1][:top_n]
        factors = [
            describe_factor(names[index], features.iloc[position])
            for index in strongest
            if row[index] > 0
        ]
        explanations.append("; ".join(factors))
    return explanations
