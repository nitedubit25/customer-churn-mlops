import pandas as pd
import numpy as np

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # 1. Rolling / Estimated Usage Ratio (handles division by zero safely)
    df['usage_ratio'] = df['monthly_charges'] / ((df['total_charges'] / (df['tenure'] + 1e-5)) + 1e-5)
    
    # 2. Support Ticket Density (calls per month of tenure)
    df['support_ticket_density'] = df['support_calls'] / (df['tenure'] + 1.0)
    
    # 3. Payment Delay Index (normalized proxy)
    df['payment_delay_index'] = df['payment_delay_days'] / 30.0
    
    # 4. Tenure-to-Contract Interaction (maps contract types to numerical weights)
    contract_mapping = {"Month-to-month": 1.0, "One year": 2.0, "Two year": 3.0}
    if 'contract_type' in df.columns:
        if df['contract_type'].dtype == object:
            df['contract_numeric'] = df['contract_type'].map(contract_mapping).fillna(1.0)
        else:
            df['contract_numeric'] = df['contract_type']
    else:
        df['contract_numeric'] = 1.0
        
    df['tenure_contract_interaction'] = df['tenure'] * df['contract_numeric']
    
    # 5. Service Intensity Ratio
    df['service_intensity'] = df['addon_services_count'] / (df['monthly_charges'] + 1.0)
    
    return df