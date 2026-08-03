import requests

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

    response = requests.post("http://localhost:8000/predict", json=payload)
    print("Status Code:", response.status_code)
    print("Prediction Result:", response.json())

if __name__ == "__main__":
    test_predict_endpoint()