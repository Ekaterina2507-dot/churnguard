"""Evaluation metrics for the churn classifier."""
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config


def evaluate_model(model, features: pd.DataFrame, target: pd.Series) -> dict[str, float]:
    """Compute ROC-AUC (ranking quality) and threshold based metrics on held-out data.

    Recall is the share of customers who really left that the model caught - the number
    that matters most for a retention campaign.
    """
    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= config.DECISION_THRESHOLD).astype(int)
    return {
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(target, predictions)),
    }
