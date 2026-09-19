from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import os

MODEL_PATH = "loan_approval_xgboost.pkl"

app = FastAPI(
    title="Loan Approval Prediction API",
    description="XGBoost-based loan approval prediction service",
    version="1.0.0",
)

model = joblib.load(MODEL_PATH)


class Applicant(BaseModel):
    no_of_dependents: int = Field(..., ge=0)
    education: str
    self_employed: str
    income_annum: int = Field(..., ge=0)
    loan_amount: int = Field(..., ge=0)
    loan_term: int = Field(..., ge=0)
    cibil_score: int = Field(..., ge=0, le=900)
    residential_assets_value: int = Field(..., ge=0)
    commercial_assets_value: int = Field(..., ge=0)
    luxury_assets_value: int = Field(..., ge=0)
    bank_asset_value: int = Field(..., ge=0)


@app.get("/")
def root():
    return {
        "message": "Loan Approval Prediction API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict")
def predict(applicant: Applicant):
    data = pd.DataFrame([applicant.model_dump()])

    prediction = int(model.predict(data)[0])
    probability = float(model.predict_proba(data)[0, 1])

    return {
        "prediction": "Approved" if prediction == 1 else "Rejected",
        "approval_probability": round(probability, 4),
    }
