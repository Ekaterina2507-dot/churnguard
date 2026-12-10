"""Training of the churn model: compare candidates, keep the best, save it to disk.

Run from the project root with ``python -m model.train``.
"""
import json
import logging
from typing import Optional

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from data.clean import clean_data, split_features_target
from data.load import load_raw_data
from data.split import split_train_test
from model.evaluate import evaluate_model

LOGGER = logging.getLogger(__name__)


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric columns and one-hot encode categorical ones (missing values imputed)."""
    numeric_steps = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_steps = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_steps, config.NUMERIC_FEATURES),
            ("categorical", categorical_steps, config.CATEGORICAL_FEATURES),
        ]
    )


def get_candidate_models(target: pd.Series) -> dict:
    """Return the classifiers to compare; XGBoost is skipped if it is not installed."""
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        ),
    }
    try:
        from xgboost import XGBClassifier  # pylint: disable=import-outside-toplevel
    except ImportError:
        LOGGER.warning("xgboost is not installed - skipping the XGBoost candidate")
        return candidates

    positives = max(int(target.sum()), 1)
    candidates["xgboost"] = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        eval_metric="logloss",
        scale_pos_weight=(len(target) - positives) / positives,
        random_state=config.RANDOM_STATE,
    )
    return candidates


def make_pipeline(classifier) -> Pipeline:
    """Combine preprocessing and a classifier so raw cleaned data can be fed to the model."""
    return Pipeline([("preprocessor", build_preprocessor()), ("classifier", classifier)])


def compare_models(
    candidates: dict, features: pd.DataFrame, target: pd.Series
) -> dict[str, float]:
    """Return the mean cross-validated ROC-AUC of every candidate."""
    folds = StratifiedKFold(
        n_splits=config.CROSS_VALIDATION_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    scores = {}
    for name, classifier in candidates.items():
        fold_scores = cross_val_score(
            make_pipeline(classifier), features, target, cv=folds, scoring="roc_auc"
        )
        scores[name] = float(fold_scores.mean())
        LOGGER.info("%s: cross-validated ROC-AUC = %.4f", name, scores[name])
    return scores


def train_and_save(raw_data: Optional[pd.DataFrame] = None) -> dict:
    """Run the whole training workflow and store the model, metrics and a SHAP background sample.

    Returns the metrics dictionary that is also saved to ``artifacts/metrics.json``.
    """
    raw_data = load_raw_data() if raw_data is None else raw_data
    features, target = split_features_target(clean_data(raw_data))
    features_train, features_test, target_train, target_test = split_train_test(features, target)

    candidates = get_candidate_models(target_train)
    cross_validation_scores = compare_models(candidates, features_train, target_train)
    best_name = max(cross_validation_scores, key=cross_validation_scores.get)
    LOGGER.info("Best model: %s", best_name)

    best_model = make_pipeline(candidates[best_name])
    best_model.fit(features_train, target_train)
    test_metrics = evaluate_model(best_model, features_test, target_test)

    metrics = {
        "best_model": best_name,
        "cross_validation_roc_auc": cross_validation_scores,
        "test_metrics": test_metrics,
        "train_rows": int(len(features_train)),
        "test_rows": int(len(features_test)),
        "churn_rate": float(target.mean()),
    }
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, config.MODEL_PATH)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    background_size = min(config.BACKGROUND_SAMPLE_SIZE, len(features_train))
    features_train.sample(background_size, random_state=config.RANDOM_STATE).to_csv(
        config.BACKGROUND_PATH, index=False
    )
    return metrics


def main() -> None:
    """Command line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    metrics = train_and_save()
    print(json.dumps(metrics, indent=2))
    print(f"Model saved to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
