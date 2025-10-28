"""
Enhanced Data Preprocessing and Feature Engineering for EMI Prediction
Includes comprehensive data cleaning, validation, and feature creation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EMIDataPreprocessor:
    """Comprehensive data preprocessing for EMI prediction"""
    
    def __init__(self, data_path='emi_prediction_dataset.csv'):
        self.data_path = data_path
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load raw dataset"""
        logger.info(f"Loading data from {self.data_path}")
        df = pd.read_csv(self.data_path, low_memory=False)
        logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns")
        return df
    
    def handle_missing_values(self, df):
        """Handle missing values with domain-specific logic"""
        logger.info("Handling missing values...")
        
        # Categorical columns - fill with mode
        categorical_cols = ['gender', 'marital_status', 'education', 'employment_type', 
                           'company_type', 'house_type', 'existing_loans']
        for col in categorical_cols:
            if col in df.columns:
                mode_value = df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown'
                df[col] = df[col].fillna(mode_value)
        
        # Monthly rent - set to 0 for owned/family houses
        if 'house_type' in df.columns and 'monthly_rent' in df.columns:
            df.loc[df['house_type'].isin(['Own', 'Owned', 'Family']), 'monthly_rent'] = 0
            df['monthly_rent'] = pd.to_numeric(df['monthly_rent'], errors='coerce')
            df['monthly_rent'] = df['monthly_rent'].fillna(0)
        
        # Numeric columns - fill with median
        numeric_cols = ['age', 'monthly_salary', 'years_of_employment', 'family_size',
                       'dependents', 'school_fees', 'college_fees', 'travel_expenses',
                       'groceries_utilities', 'other_monthly_expenses', 'current_emi_amount',
                       'credit_score', 'bank_balance', 'emergency_fund', 'requested_amount',
                       'requested_tenure']
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                median_value = df[col].median()
                df[col] = df[col].fillna(median_value)
        
        logger.info(f"Missing values after cleaning:\n{df.isnull().sum().sum()} total missing values")
        return df
    
    def create_financial_features(self, df):
        """Create advanced financial ratio features"""
        logger.info("Creating financial features...")
        
        # Total monthly expenses
        expense_cols = ['monthly_rent', 'school_fees', 'college_fees', 'travel_expenses',
                       'groceries_utilities', 'other_monthly_expenses', 'current_emi_amount']
        df['total_monthly_expenses'] = df[expense_cols].sum(axis=1)
        
        # Disposable income
        df['disposable_income'] = df['monthly_salary'] - df['total_monthly_expenses']
        df['disposable_income'] = df['disposable_income'].clip(lower=0)
        
        # Financial ratios
        df['debt_to_income_ratio'] = df['current_emi_amount'] / (df['monthly_salary'] + 1)
        df['expense_to_income_ratio'] = df['total_monthly_expenses'] / (df['monthly_salary'] + 1)
        df['savings_rate'] = df['disposable_income'] / (df['monthly_salary'] + 1)
        
        # Affordability metrics
        df['emi_to_salary_ratio'] = df['requested_amount'] / (df['monthly_salary'] * df['requested_tenure'] + 1)
        df['emergency_fund_ratio'] = df['emergency_fund'] / (df['monthly_salary'] + 1)
        df['bank_balance_ratio'] = df['bank_balance'] / (df['requested_amount'] + 1)
        
        # Credit utilization
        df['credit_score_normalized'] = (df['credit_score'] - 300) / 550  # Normalize 300-850 to 0-1
        
        # Family burden
        df['dependents_ratio'] = df['dependents'] / (df['family_size'] + 1)
        df['per_capita_income'] = df['monthly_salary'] / (df['family_size'] + 1)
        
        # Loan characteristics
        df['monthly_emi_estimate'] = df['requested_amount'] / (df['requested_tenure'] + 1)
        df['loan_affordability'] = df['disposable_income'] / (df['monthly_emi_estimate'] + 1)
        
        # Employment stability
        df['employment_stability_score'] = df['years_of_employment'] * df['credit_score_normalized']
        
        # Risk indicators
        df['high_expense_flag'] = (df['expense_to_income_ratio'] > 0.7).astype(int)
        df['low_savings_flag'] = (df['savings_rate'] < 0.1).astype(int)
        df['existing_loan_flag'] = (df['existing_loans'] == 'Yes').astype(int)
        
        logger.info(f"Created {df.shape[1]} total features (including engineered features)")
        return df
    
    def encode_categorical_features(self, df):
        """Encode categorical variables"""
        logger.info("Encoding categorical features...")
        
        categorical_cols = ['gender', 'marital_status', 'education', 'employment_type',
                           'company_type', 'house_type', 'emi_scenario', 'existing_loans']
        
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = df[col].astype(str)
                df[f'{col}_encoded'] = le.fit_transform(df[col])
                self.label_encoders[col] = le
        
        return df
    
    def remove_outliers(self, df, columns=None, threshold=3):
        """Remove outliers using Z-score method (optional - can be skipped for large datasets)"""
        if columns is None:
            return df
        
        logger.info(f"Checking for outliers in {len(columns)} columns...")
        original_len = len(df)
        
        for col in columns:
            if col in df.columns:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df = df[z_scores < threshold]
        
        logger.info(f"Removed {original_len - len(df)} outlier records")
        return df
    
    def preprocess_pipeline(self, save_cleaned=True):
        """Complete preprocessing pipeline"""
        logger.info("Starting preprocessing pipeline...")
        
        # Load data
        df = self.load_data()
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Create financial features
        df = self.create_financial_features(df)
        
        # Encode categorical features
        df = self.encode_categorical_features(df)
        
        # Save cleaned data
        if save_cleaned:
            output_path = 'financial_data_cleaned.csv'
            df.to_csv(output_path, index=False)
            logger.info(f"Saved cleaned data to {output_path}")
            
            # Save encoders
            encoder_path = Path('models/encoders')
            encoder_path.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.label_encoders, encoder_path / 'label_encoders.joblib')
            logger.info(f"Saved label encoders to {encoder_path}")
        
        logger.info(f"Preprocessing complete! Final dataset shape: {df.shape}")
        return df
    
    def get_feature_names(self, df):
        """Get list of feature columns for modeling"""
        # Exclude target variables and original categorical columns
        exclude_cols = ['emi_eligibility', 'max_monthly_emi', 'gender', 'marital_status',
                       'education', 'employment_type', 'company_type', 'house_type',
                       'emi_scenario', 'existing_loans']
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        logger.info(f"Selected {len(feature_cols)} features for modeling")
        return feature_cols


def main():
    """Run preprocessing pipeline"""
    preprocessor = EMIDataPreprocessor()
    df_cleaned = preprocessor.preprocess_pipeline(save_cleaned=True)
    
    # Display summary statistics
    print("\n" + "="*80)
    print("PREPROCESSING SUMMARY")
    print("="*80)
    print(f"Total records: {len(df_cleaned):,}")
    print(f"Total features: {len(df_cleaned.columns)}")
    print(f"\nTarget Variable Distribution:")
    print(f"\nEMI Eligibility:")
    print(df_cleaned['emi_eligibility'].value_counts())
    print(f"\nMax Monthly EMI Statistics:")
    print(df_cleaned['max_monthly_emi'].describe())
    print("\n" + "="*80)


if __name__ == "__main__":
    main()

