from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib
from pathlib import Path
from typing import Literal

MODEL_PATH = Path(__file__).with_name("loan_approval_xgboost.pkl")

app = FastAPI(
    title="Loan Approval Prediction API",
    description="XGBoost-based loan approval prediction service",
    version="1.0.0",
)

model = joblib.load(MODEL_PATH)


class Applicant(BaseModel):
    no_of_dependents: int = Field(..., ge=0, le=10**15)
    education: Literal["Graduate", "Not Graduate"]
    self_employed: Literal["Yes", "No"]
    income_annum: int = Field(..., ge=0, le=10**15)
    loan_amount: int = Field(..., ge=0, le=10**15)
    loan_term: int = Field(..., gt=0, le=100)
    cibil_score: int = Field(..., ge=300, le=900)
    residential_assets_value: int = Field(..., ge=0, le=10**15)
    commercial_assets_value: int = Field(..., ge=0, le=10**15)
    luxury_assets_value: int = Field(..., ge=0, le=10**15)
    bank_asset_value: int = Field(..., ge=0, le=10**15)


from fastapi.responses import FileResponse


@app.head("/", include_in_schema=False)
@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/api")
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
