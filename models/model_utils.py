import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def prepare_data(df: pd.DataFrame):
    """Prepare features for modeling"""
    
    # Encode categorical variables
    categorical_cols = ['gender', 'marital_status', 'education', 'employment_type', 'company_type', 'house_type']
    label_encoders = {}
    
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
    
    # Select features for modeling
    feature_cols = [
        'age', 'monthly_salary', 'years_of_employment', 'family_size',
        'dependents', 'monthly_rent', 'school_fees', 'college_fees',
        'travel_expenses', 'groceries_utilities', 'other_monthly_expenses',
        'existing_loans', 'current_emi_amount', 'credit_score', 'bank_balance',
        'emergency_fund', 'requested_amount', 'requested_tenure'
    ] + [f'{col}_encoded' for col in categorical_cols if col in df.columns]
    
    return df[feature_cols], label_encoders

def split_and_scale_data(X: pd.DataFrame, y: pd.Series):
    """Split data and scale features"""
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(set(y)) < 10 else None
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler