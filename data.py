import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)
n_samples = 5000

# Generate synthetic columns matching your schema
tenure = np.random.randint(1, 72, size=n_samples)
monthly_charges = np.round(np.random.uniform(20.0, 120.0, size=n_samples), 2)
total_charges = np.round(tenure * monthly_charges * np.random.uniform(0.9, 1.1, size=n_samples), 2)
support_calls = np.random.randint(0, 6, size=n_samples)
payment_delay_days = np.random.randint(0, 30, size=n_samples)
contract_type = np.random.choice(['Month-to-month', 'One year', 'Two year'], size=n_samples, p=[0.5, 0.25, 0.25])
addon_services_count = np.random.randint(0, 5, size=n_samples)

# Create logical churn probability based on features
churn_prob = (
    (contract_type == 'Month-to-month') * 0.4 +
    (support_calls > 2) * 0.3 +
    (tenure < 6) * 0.2 - 0.3
)
churn_prob = np.clip(churn_prob, 0.05, 0.95)
churn = np.random.binomial(1, churn_prob)

# Build DataFrame
df = pd.DataFrame({
    'tenure': tenure,
    'monthly_charges': monthly_charges,
    'total_charges': total_charges,
    'support_calls': support_calls,
    'payment_delay_days': payment_delay_days,
    'contract_type': contract_type,
    'addon_services_count': addon_services_count,
    'churn': churn
})

# Save to your dataset path
df.to_csv('data/processed/training_data.csv', index=False)
print("Generated 5,000 rows successfully with both classes!")