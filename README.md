# Loan Approval XGBoost API

## Files

- `app.py` — FastAPI application and `/predict` endpoint.
- `loan_approval_xgboost.pkl` — trained scikit-learn/XGBoost pipeline.
- `requirements.txt` — Python dependencies.
- `Dockerfile` — container configuration for Render.
- `render.yaml` — optional Render Blueprint configuration.

## Local test

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```
