"""Scoring of customers with the trained churn model."""
import json
import logging
from functools import lru_cache

import joblib
import pandas as pd

import config
from data.clean import clean_data, get_features
from data.validate import validate_customers
from model.explain import top_risk_factors
from model.train import train_and_save

LOGGER = logging.getLogger(__name__)


def ensure_model() -> None:
    """Train the model automatically when no saved model exists (first run on a new machine)."""
    if not config.MODEL_PATH.exists():
        LOGGER.info("No saved model found - training one now")
        train_and_save()


@lru_cache(maxsize=1)
def load_model():
    """Load the saved model pipeline (trained on demand) and keep it in memory."""
    ensure_model()
    return joblib.load(config.MODEL_PATH)


def load_metrics() -> dict:
    """Return the metrics saved during training, or an empty dict when there are none."""
    if not config.METRICS_PATH.exists():
        return {}
    return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))


def risk_level(probability: float) -> str:
    """Translate a churn probability into ``low``, ``medium`` or ``high`` risk."""
    low_limit, medium_limit = config.RISK_THRESHOLDS
    if probability < low_limit:
        return "low"
    if probability < medium_limit:
        return "medium"
    return "high"


def score_customers(raw_customers: pd.DataFrame) -> pd.DataFrame:
    """Score customers and return them sorted from the highest to the lowest churn risk.

    ``raw_customers`` may be in the format of either dataset version; unknown columns are
    ignored. Raises ``ValueError`` with a readable message when the data is empty, required
    columns are missing or some values are invalid.
    """
    validate_customers(raw_customers)
    cleaned = clean_data(raw_customers)
    features = get_features(cleaned)
    model = load_model()
    probabilities = model.predict_proba(features)[:, 1]

    scored = pd.DataFrame({"row_number": range(1, len(features) + 1)}, index=features.index)
    if config.ID_COLUMN in cleaned.columns:
        scored[config.ID_COLUMN] = cleaned[config.ID_COLUMN]
    scored["churn_probability"] = probabilities.round(4)
    scored["risk_level"] = [risk_level(value) for value in probabilities]
    try:
        scored["top_factors"] = top_risk_factors(model, features)
    except (ValueError, TypeError, OSError) as error:  # explanations are optional
        LOGGER.warning("Could not compute explanations: %s", error)
        scored["top_factors"] = ""
    return scored.sort_values("churn_probability", ascending=False).reset_index(drop=True)
