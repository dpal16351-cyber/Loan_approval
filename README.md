# LoanLens | Loan Approval Predictor

LoanLens is an interactive machine learning demo by Dipanshu Pal. Enter a fictional applicant’s income, loan details, CIBIL score and assets to see how a trained XGBoost classifier scores the application. The responsive dashboard shows the predicted class and estimated approval probability.

[Open LoanLens](https://loan-approval-api-iqoe.onrender.com/) · [Swagger UI](https://loan-approval-api-iqoe.onrender.com/docs) · [Service health](https://loan-approval-api-iqoe.onrender.com/health)

## Try it

Select **Load sample** and **Predict approval**. Change the CIBIL score from 850 to 350 and run the prediction again. Compare the two estimates while keeping the other ten inputs fixed.

Use fictional data only. This educational demo sends form values to the prediction API. Model probabilities are estimates, and the demo cannot approve a real loan.

## How it works

- The HTML, CSS and JavaScript interface formats INR amounts and clears stale predictions when inputs change.
- FastAPI validates 11 fields with Pydantic. The saved scikit-learn pipeline handles preprocessing and XGBoost inference.
- Docker packages the application for Render. The free instance may take time to wake up after inactivity.

## Run locally

Use Python 3.12 on Linux with libgomp1 installed. Load only trusted model files.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_api.py
uvicorn app:app --reload
~~~

Open http://127.0.0.1:8000 in your browser after the server starts.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | / | Interactive dashboard |
| GET | /api | Service information |
| GET | /health | Model loading status |
| GET | /docs | Interactive API documentation |
| POST | /predict | Returns prediction and approval_probability |

The tests cover API availability, two synthetic predictions and seven validation errors. They check application behavior and do not measure accuracy on a held-out dataset.
