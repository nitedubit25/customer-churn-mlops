import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, 
    roc_curve, 
    confusion_matrix, 
    classification_report, 
    f1_score, 
    precision_score, 
    recall_score
)

from features import engineer_features

# Import quality gate if available
try:
    from quality_check import validate_incoming_data
except ImportError:
    validate_incoming_data = None

def train_and_evaluate():
    # 1. Dataset Path Alignment
    master_path = "data/processed/training_data.csv"
    if not os.path.exists(master_path):
        master_path = "data/training_data.csv"
        if not os.path.exists(master_path):
            raise FileNotFoundError("Master training data not found. Run ingest.py first.")
        
    df = pd.read_csv(master_path)

    # 2. Data Quality Gate Check
    if validate_incoming_data is not None:
        is_valid = validate_incoming_data(df)
        if not is_valid:
            print("[WARNING] Data quality checks reported warnings. Proceeding with caution...")

    # 3. Feature Engineering & Categorical Encoding
    df = engineer_features(df)
    
    # Encode categorical 'contract_type' to numeric values matching inference pipeline
    if 'contract_type' in df.columns:
        contract_mapping = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
        df['contract_type'] = df['contract_type'].map(contract_mapping).fillna(0).astype(int)
    
    feature_cols = [
        'tenure', 'monthly_charges', 'total_charges', 'support_calls',
        'payment_delay_days', 'addon_services_count', 'contract_type',
        'usage_ratio', 'support_ticket_density', 'payment_delay_index',
        'tenure_contract_interaction', 'service_intensity'
    ]
    
    X = df[feature_cols].fillna(0)
    y = df['churn']
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 4. Baseline Model: Scaled Logistic Regression Pipeline
    baseline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))
    ])
    baseline.fit(X_train, y_train)
    base_preds_proba = baseline.predict_proba(X_val)[:, 1]
    base_auc = roc_auc_score(y_val, base_preds_proba)
    
    # 5. Candidate Model: Random Forest
    candidate = RandomForestClassifier(n_estimators=50, random_state=42)
    candidate.fit(X_train, y_train)
    cand_preds_proba = candidate.predict_proba(X_val)[:, 1]
    cand_auc = roc_auc_score(y_val, cand_preds_proba)
    
    print(f"Baseline (Scaled Logistic Regression) ROC-AUC: {base_auc:.4f}")
    print(f"Candidate (Random Forest) ROC-AUC:            {cand_auc:.4f}")
    
    # 6. Promotion Guardrail Check
    if cand_auc >= base_auc:
        promoted_model = candidate
        model_name = "RandomForest_Candidate"
        winning_preds_proba = cand_preds_proba
    else:
        promoted_model = baseline
        model_name = "LogisticRegression_Baseline"
        winning_preds_proba = base_preds_proba
        
    winning_preds = (winning_preds_proba >= 0.5).astype(int)
    
    # Calculate detailed evaluation metrics
    promoted_f1 = f1_score(y_val, winning_preds)
    promoted_precision = precision_score(y_val, winning_preds, zero_division=0)
    promoted_recall = recall_score(y_val, winning_preds, zero_division=0)
    cm = confusion_matrix(y_val, winning_preds)
    
    print(f"\n--- Classification Report ({model_name}) ---")
    print(classification_report(y_val, winning_preds))

    # 7. Persistence & Artifact Logging
    os.makedirs("models", exist_ok=True)
    os.makedirs("artifacts/eval", exist_ok=True)
    
    model_path = "models/model.pkl"
    joblib.dump(promoted_model, model_path)
    
    # 8. Generate and Save Visual Evaluation Artifacts (ROC Curve & Confusion Matrix)
    plt.figure(figsize=(6, 6))
    fpr, tpr, _ = roc_curve(y_val, winning_preds_proba)
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {max(base_auc, cand_auc):.4f})', color='blue', lw=2)
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.savefig("artifacts/eval/roc_curve.png")
    plt.close()

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.savefig("artifacts/eval/confusion_matrix.png")
    plt.close()

    # 9. Save JSON Evaluation Report
    eval_report = {
        "model_name": model_name,
        "baseline_auc": float(base_auc),
        "candidate_auc": float(cand_auc),
        "promoted_metrics": {
            "roc_auc": float(max(base_auc, cand_auc)),
            "f1_score": float(promoted_f1),
            "precision": float(promoted_precision),
            "recall": float(promoted_recall)
        },
        "promoted": True,
        "model_version": "v1.0.0"
    }
    
    with open("artifacts/eval/metrics.json", "w") as f:
        json.dump(eval_report, f, indent=4)
        
    print(f"[TRAIN] Promotion complete. Winner: {model_name} saved to {model_path}")
    print("[TRAIN] Evaluation plots saved to artifacts/eval/ (roc_curve.png, confusion_matrix.png)")

if __name__ == "__main__":
    train_and_evaluate()