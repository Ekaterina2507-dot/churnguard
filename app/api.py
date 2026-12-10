"""FastAPI service: send customers as JSON, receive churn probabilities.

Run from the project root with ``uvicorn app.api:app --reload``; docs at ``/docs``.
"""
from contextlib import asynccontextmanager
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model.predict import ensure_model, load_metrics, score_customers


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Make sure a trained model exists before the first request arrives."""
    ensure_model()
    yield


app = FastAPI(title="ChurnGuard API", version="1.0.0", lifespan=lifespan)


class CustomerBatch(BaseModel):
    """Request body: one or more customers described by the dataset columns."""

    customers: list[dict[str, Any]] = Field(min_length=1)


class ChurnPrediction(BaseModel):
    """Prediction for one customer."""

    row_number: int
    customer_id: Optional[str] = None
    churn_probability: float
    risk_level: str
    top_factors: str


class PredictionResponse(BaseModel):
    """Predictions sorted from the highest to the lowest risk."""

    predictions: list[ChurnPrediction]


@app.get("/health")
def health() -> dict:
    """Simple liveness check."""
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> dict:
    """Quality metrics of the deployed model measured during training."""
    return load_metrics()


@app.post("/predict", response_model=PredictionResponse)
def predict(batch: CustomerBatch) -> PredictionResponse:
    """Score customers; responds with 422 when required columns are missing."""
    try:
        scored = score_customers(pd.DataFrame(batch.customers))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    records = scored.astype(object).where(scored.notna(), None).to_dict(orient="records")
    return PredictionResponse(predictions=records)
