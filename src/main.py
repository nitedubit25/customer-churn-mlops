import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from features import engineer_features
import time

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")

MODEL_PATH = "models/model.pkl"
try:
    model = joblib.load(MODEL_PATH)
except Exception:
    model = None

class CustomerInput(BaseModel):
    tenure: int
    monthly_charges: float
    total_charges: float
    support_calls: int
    payment_delay_days: int
    contract_type: str
    addon_services_count: int

@app.get("/")
def read_root():
    return {"status": "online", "model_loaded": model is not None, "version": "1.0.0"}

@app.post("/predict")
def predict_churn(data: CustomerInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model artifact not found. Train model first.")
        
    start_time = time.time()
    
    input_dict = data.dict()
    df = pd.DataFrame([input_dict])
    
    # Feature engineering
    df_processed = engineer_features(df)
    
    # Encode categorical 'contract_type' to numeric matching training schema
    if 'contract_type' in df_processed.columns:
        contract_mapping = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
        df_processed['contract_type'] = df_processed['contract_type'].map(contract_mapping).fillna(0).astype(int)
    
    feature_cols = [
        'tenure', 'monthly_charges', 'total_charges', 'support_calls',
        'payment_delay_days', 'addon_services_count', 'contract_type',
        'usage_ratio', 'support_ticket_density', 'payment_delay_index',
        'tenure_contract_interaction', 'service_intensity'
    ]
    
    X = df_processed[feature_cols].fillna(0)
    
    pred_prob = float(model.predict_proba(X)[:, 1][0])
    prediction = int(pred_prob >= 0.5)
    
    latency = (time.time() - start_time) * 1000 # ms
    
    return {
        "churn_probability": pred_prob,
        "churn_prediction": prediction,
        "model_version": "v1.0.0",
        "latency_ms": round(latency, 2)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)