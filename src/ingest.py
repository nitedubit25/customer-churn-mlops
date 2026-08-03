import os
import datetime
import pandas as pd

def ingest_data(source_file: str = "training_data.csv", target_dir: str = "data/processed") -> pd.DataFrame:
    """
    Ingests raw customer data, ensures schema alignment, performs logging,
    and appends/saves to the master processed dataset repository.
    """
    # 1. Ensure target directory exists
    os.makedirs(target_dir, exist_ok=True)
    master_path = os.path.join(target_dir, "training_data.csv")
    
    # 2. Check if source file exists
    if not os.path.exists(source_file):
        raise FileNotFoundError(f"Source data file '{source_file}' not found.")
        
    print(f"[INGEST] Reading raw data from {source_file}...")
    df_new = pd.read_csv(source_file)
    
    # 3. Enforce expected schema columns
    expected_columns = [
        'tenure', 'monthly_charges', 'total_charges', 'support_calls',
        'payment_delay_days', 'contract_type', 'addon_services_count', 'churn'
    ]
    
    missing_cols = [col for col in expected_columns if col not in df_new.columns]
    if missing_cols:
        raise ValueError(f"[INGEST ERROR] Missing required schema columns: {missing_cols}")
        
    # 4. Handle consolidation with master dataset if it already exists
    if os.path.exists(master_path):
        df_master = pd.read_csv(master_path)
        # Append new records (or deduplicate if necessary)
        df_combined = pd.concat([df_master, df_new], ignore_index=True).drop_duplicates()
        print(f"[INGEST] Appended new batch. Master dataset expanded from {len(df_master)} to {len(df_combined)} rows.")
    else:
        df_combined = df_new
        print(f"[INGEST] Initialized master training dataset with {len(df_combined)} rows.")
        
    # 5. Save back to processed storage
    df_combined.to_csv(master_path, index=False)
    
    # 6. Log Ingestion Metadata
    metadata = {
        "timestamp": datetime.datetime.now().isoformat(),
        "source_file": source_file,
        "rows_ingested": len(df_new),
        "total_master_rows": len(df_combined),
        "status": "SUCCESS"
    }
    
    os.makedirs("artifacts/logs", exist_ok=True)
    log_path = "artifacts/logs/ingest_metadata.json"
    with open(log_path, "w") as f:
        import json
        json.dump(metadata, f, indent=4)
        
    print(f"[INGEST] Success! Metadata logged to {log_path}")
    return df_combined

if __name__ == "__main__":
    ingest_data()