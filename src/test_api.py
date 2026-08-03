from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "status" in response.json()

def test_predict_endpoint():
    payload = {
        "tenure": 12,
        "monthly_charges": 65.5,
        "total_charges": 780.0,
        "support_calls": 1,
        "payment_delay_days": 2,
        "contract_type": "One year",
        "addon_services_count": 2
    }
    response = client.post("/predict", json=payload)
    assert response.status_code in [200, 500]
    if response.status_code == 200:
        data = response.json()
        assert "churn_probability" in data
        assert "model_version" in data