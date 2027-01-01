"""Fraud scoring API for a guest checkout: approve, review or block each purchase."""

import pickle
from typing import Literal

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field


class Purchase(BaseModel):
    """What a guest checkout knows when the buyer clicks Pay."""

    purchase_value: float = Field(..., gt=0)
    source: Literal["SEO", "Ads", "Direct"]
    browser: Literal["Chrome", "IE", "Safari", "FireFox", "Opera"]
    country: str = Field("Unknown", description="Country of the IP address, or Unknown")
    purchase_hour: int = Field(..., ge=0, le=23)
    purchase_weekday: int = Field(..., ge=0, le=6, description="0 = Monday, 6 = Sunday")
    device_purchases_before: int = Field(..., ge=0, description="Earlier purchases from the same device")
    ip_purchases_before: int = Field(..., ge=0, description="Earlier purchases from the same IP address")


class PredictResponse(BaseModel):
    fraud_probability: float
    decision: Literal["approve", "review", "block"]


app = FastAPI(title="guest-checkout-fraud-detection")

with open("model.bin", "rb") as f_in:
    model = pickle.load(f_in)

pipeline = model["pipeline"]
T_REVIEW = model["t_review"]
T_BLOCK = model["t_block"]


def decide(probability):
    if probability >= T_BLOCK:
        return "block"
    if probability >= T_REVIEW:
        return "review"
    return "approve"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(purchase: Purchase) -> PredictResponse:
    probability = float(pipeline.predict_proba([purchase.model_dump()])[0, 1])
    return PredictResponse(fraud_probability=probability, decision=decide(probability))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9696)
