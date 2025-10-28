import pandas as pd
from models.regression_models import train_regression_models

# Load your cleaned data
df = pd.read_csv('data/financial_data_cleaned.csv')

# Train models
results, scaler, encoders = train_regression_models(df)

# Print results
for name, result in results.items():
    print(f"\n{name.upper()} MODEL:")
    print(f"RMSE: {result['rmse']:.2f}")
    print(f"MAE: {result['mae']:.2f}")
    print(f"R2 Score: {result['r2']:.4f}")