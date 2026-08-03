import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from features import engineer_features

def train_and_evaluate():
    master_path = "data/processed/training_data.csv"
    if not os.path.exists(master_path):
        raise FileNotFoundError("Master training data not found. Run ingest.py first.")
        
    df = pd.read_csv(master_path)
    df = engineer_features(df)
    
    # Include contract_type back into feature_cols to match inference and avoid feature name mismatch
    feature_cols = [
        'tenure', 'monthly_charges', 'total_charges', 'support_calls',
        'payment_delay_days', 'addon_services_count', 'contract_type',
        'usage_ratio', 'support_ticket_density', 'payment_delay_index',
        'tenure_contract_interaction', 'service_intensity'
    ]
    
    X = df[feature_cols].fillna(0)
    y = df['churn']
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Baseline Model: Logistic Regression
    baseline = LogisticRegression(max_iter=1000, random_state=42)
    baseline.fit(X_train, y_train)
    base_preds = baseline.predict_proba(X_val)[:, 1]
    base_auc = roc_auc_score(y_val, base_preds)
    
    # Candidate Model: Random Forest
    candidate = RandomForestClassifier(n_estimators=50, random_state=42)
    candidate.fit(X_train, y_train)
    cand_preds = candidate.predict_proba(X_val)[:, 1]
    cand_auc = roc_auc_score(y_val, cand_preds)
    
    print(f"Baseline ROC-AUC: {base_auc:.4f}")
    print(f"Candidate ROC-AUC: {cand_auc:.4f}")
    
    # Promotion Guardrail Check
    if cand_auc >= base_auc:
        promoted_model = candidate
        model_name = "RandomForest_Candidate"
    else:
        promoted_model = baseline
        model_name = "LogisticRegression_Baseline"
        
    os.makedirs("models", exist_ok=True)
    os.makedirs("artifacts/eval", exist_ok=True)
    
    model_path = "models/model.pkl"
    joblib.dump(promoted_model, model_path)
    
    eval_report = {
        "model_name": model_name,
        "baseline_auc": float(base_auc),
        "candidate_auc": float(cand_auc),
        "promoted": True,
        "model_version": "v1.0.0"
    }
    
    with open("artifacts/eval/metrics.json", "w") as f:
        json.dump(eval_report, f, indent=4)
        
    print(f"[TRAIN] Promotion complete. Winner: {model_name} saved to {model_path}")

if __name__ == "__main__":
    train_and_evaluate()