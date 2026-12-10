"""Tests of the model layer (a small model is trained on synthetic data)."""
import config
from model.predict import risk_level, score_customers
from tests.conftest import make_raw_customers


def test_training_saves_artifacts_and_metrics(trained_model):
    """Training writes the model file and reports sensible quality numbers."""
    assert config.MODEL_PATH.exists()
    assert config.METRICS_PATH.exists()
    assert trained_model["best_model"] in trained_model["cross_validation_roc_auc"]
    assert trained_model["test_metrics"]["roc_auc"] > 0.6


def test_risk_level_boundaries():
    """Probabilities map to low / medium / high using the configured thresholds."""
    assert risk_level(0.05) == "low"
    assert risk_level(0.45) == "medium"
    assert risk_level(0.90) == "high"


def test_score_customers_returns_sorted_probabilities(trained_model):
    """Scores are probabilities, sorted from the riskiest customer down."""
    assert trained_model
    scored = score_customers(make_raw_customers(rows=50, seed=5))
    assert len(scored) == 50
    assert scored["churn_probability"].between(0, 1).all()
    assert scored["churn_probability"].is_monotonic_decreasing
    assert set(scored["risk_level"]) <= {"low", "medium", "high"}
    assert "top_factors" in scored.columns
