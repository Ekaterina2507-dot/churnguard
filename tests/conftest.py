"""Shared fixtures: a small synthetic dataset and a model trained in a temporary folder."""
import numpy as np
import pandas as pd
import pytest

import config
from model import predict, train


def make_raw_customers(rows: int = 400, seed: int = 0) -> pd.DataFrame:
    """Create fake customers in the IBM CSV format; month-to-month contracts churn more."""
    generator = np.random.default_rng(seed)
    contract = generator.choice(["Month-to-month", "One year", "Two year"], rows, p=[0.6, 0.2, 0.2])
    tenure = generator.integers(0, 72, rows)
    monthly = generator.uniform(20, 110, rows).round(2)
    churn_probability = np.where(contract == "Month-to-month", 0.45, 0.08)
    churned = generator.random(rows) < churn_probability
    yes_no = ["Yes", "No"]
    data = {
        "customerID": [f"ID-{index:04d}" for index in range(rows)],
        "gender": generator.choice(["Female", "Male"], rows),
        "SeniorCitizen": generator.integers(0, 2, rows),
        "Partner": generator.choice(yes_no, rows),
        "Dependents": generator.choice(yes_no, rows),
        "tenure": tenure,
        "PhoneService": generator.choice(yes_no, rows),
        "MultipleLines": generator.choice(["Yes", "No", "No phone service"], rows),
        "InternetService": generator.choice(["DSL", "Fiber optic", "No"], rows),
        "OnlineSecurity": generator.choice(["Yes", "No", "No internet service"], rows),
        "OnlineBackup": generator.choice(["Yes", "No", "No internet service"], rows),
        "DeviceProtection": generator.choice(["Yes", "No", "No internet service"], rows),
        "TechSupport": generator.choice(["Yes", "No", "No internet service"], rows),
        "StreamingTV": generator.choice(["Yes", "No", "No internet service"], rows),
        "StreamingMovies": generator.choice(["Yes", "No", "No internet service"], rows),
        "Contract": contract,
        "PaperlessBilling": generator.choice(yes_no, rows),
        "PaymentMethod": generator.choice(["Electronic check", "Mailed check"], rows),
        "MonthlyCharges": monthly,
        "TotalCharges": (tenure * monthly).astype(str),
        "Churn": np.where(churned, "Yes", "No"),
    }
    frame = pd.DataFrame(data)
    frame.loc[frame["tenure"] == 0, "TotalCharges"] = " "  # blank like in the real file
    return frame


@pytest.fixture(name="raw_customers")
def raw_customers_fixture() -> pd.DataFrame:
    """Synthetic customers in the IBM CSV format."""
    return make_raw_customers()


@pytest.fixture(name="trained_model", scope="module")
def trained_model_fixture(tmp_path_factory):
    """Train a model into a temporary folder so tests never touch the real artifacts."""
    folder = tmp_path_factory.mktemp("artifacts")
    patcher = pytest.MonkeyPatch()
    patcher.setattr(config, "ARTIFACTS_DIR", folder)
    patcher.setattr(config, "MODEL_PATH", folder / "model.joblib")
    patcher.setattr(config, "METRICS_PATH", folder / "metrics.json")
    patcher.setattr(config, "BACKGROUND_PATH", folder / "background.csv")
    predict.load_model.cache_clear()
    metrics = train.train_and_save(make_raw_customers())
    yield metrics
    predict.load_model.cache_clear()
    patcher.undo()
