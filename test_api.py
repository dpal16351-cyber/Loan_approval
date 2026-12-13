from fastapi.testclient import TestClient
from app import app

sample = dict(no_of_dependents=2, education="Graduate", self_employed="No",
              income_annum=5000000, loan_amount=12000000, loan_term=10,
              residential_assets_value=4000000, commercial_assets_value=2000000,
              luxury_assets_value=8000000, bank_asset_value=2000000)

def test_api():
    with TestClient(app) as client:
        for route in ["/", "/docs", "/openapi.json", "/health"]:
            assert client.get(route).status_code == 200
        assert client.get("/health").json()["model_loaded"]
        for score, label in [(850, "Approved"), (350, "Rejected")]:
            result = client.post("/predict", json=dict(sample, cibil_score=score))
            assert result.status_code == 200
            print(result.json())
            assert result.json()["prediction"] == label
            assert 0 <= result.json()["approval_probability"] <= 1
        for invalid in [{},dict(cibil_score=901),dict(cibil_score=0),
                        dict(cibil_score=700, education="unknown"),
                        dict(cibil_score=700, self_employed="maybe"),
                        dict(cibil_score=700, loan_term=0),
                        dict(cibil_score=700, loan_amount=-1)]:
            assert client.post("/predict", json=sample | invalid).status_code == 422

if __name__ == "__main__":
    test_api()
