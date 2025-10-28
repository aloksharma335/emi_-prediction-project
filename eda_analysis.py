import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

pd.options.mode.chained_assignment = None  # suppress SettingWithCopyWarning

# Load dataset - universal path
data_file = Path("financial_data_cleaned.csv")
if not data_file.exists():
    print("❌ ERROR: financial_data_cleaned.csv not found!")
    print("Please run data_preprocessing.py first")
    exit(1)

df = pd.read_csv(data_file)
print(f"✓ Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# Helper: robust numeric cleaner (handles "58.0.0", "$1,200.00", "1,200", etc.)
def clean_numeric_series(series: pd.Series) -> pd.Series:
    s = series.fillna("").astype(str).str.replace(",", "", regex=False).str.strip()
    # extract first numeric token with optional decimal/sign
    extracted = s.str.extract(r'([+-]?\d+(?:\.\d+)?)', expand=False)
    return pd.to_numeric(extracted, errors='coerce')

# Clean numeric columns if they exist
if 'age' in df.columns:
    df['age'] = clean_numeric_series(df['age'])
    df['age'] = df['age'].fillna(df['age'].median())  # fill remaining NaNs with median

if 'monthly_salary' in df.columns:
    df['monthly_salary'] = clean_numeric_series(df['monthly_salary'])
    df['monthly_salary'] = df['monthly_salary'].fillna(df['monthly_salary'].median())

# Ensure categorical columns exist and are clean
for col in ['gender', 'marital_status', 'education']:
    if col in df.columns:
        df[col] = df[col].fillna('Unknown').astype(str).str.strip()
        df.loc[df[col] == "", col] = "Unknown"
        df[col] = df[col].astype('category')
    else:
        df[col] = pd.Series(['Unknown'] * len(df), dtype='category')

# Basic info
print("=== Dataset Info ===")
print(df.shape)
print(df.info())
print(df.describe(include='all'))
print(df.head())
print("Missing values per column:")
print(df.isnull().sum())

# Safe plotting helpers
def safe_hist(series, title, xlabel=None, bins=30, color=None):
    s = series.dropna()
    if s.empty:
        print(f"Skipping {title}: no numeric data")
        return
    sns.histplot(s, bins=bins, kde=True, color=color)
    plt.title(title)
    if xlabel:
        plt.xlabel(xlabel)
    plt.show()

def safe_countplot(col, title, rotation=0, palette=None):
    if col not in df.columns:
        print(f"Skipping {title}: column '{col}' not found")
        return
    if df[col].dropna().empty:
        print(f"Skipping {title}: no data in '{col}'")
        return
    sns.countplot(x=col, data=df, palette=palette)
    plt.title(title)
    if rotation:
        plt.xticks(rotation=rotation)
    plt.show()

# Univariate Analysis
safe_hist(df.get('age', pd.Series(dtype=float)), 'Age Distribution', xlabel='Age', bins=20, color='skyblue')
safe_countplot('gender', 'Gender Distribution', palette='Set2')
safe_countplot('marital_status', 'Marital Status Distribution', palette='pastel')
safe_countplot('education', 'Education Levels', rotation=45, palette='cool')
safe_hist(df.get('monthly_salary', pd.Series(dtype=float)), 'Monthly Salary Distribution', xlabel='Monthly Salary', bins=30, color='lightgreen')

# Bivariate Analysis (skip plots if required columns missing)
if {'age', 'monthly_salary'}.issubset(df.columns) and not df[['age','monthly_salary']].dropna().empty:
    sns.scatterplot(x='age', y='monthly_salary', data=df, hue='gender' if 'gender' in df.columns else None, alpha=0.7)
    plt.title('Age vs Monthly Salary')
    plt.show()
else:
    print("Skipping Age vs Monthly Salary: required columns missing or empty")

if {'marital_status','monthly_salary'}.issubset(df.columns) and not df[['marital_status','monthly_salary']].dropna().empty:
    sns.boxplot(x='marital_status', y='monthly_salary', data=df)
    plt.title('Salary Distribution by Marital Status')
    plt.show()
else:
    print("Skipping Salary by Marital Status: required columns missing or empty")

if {'education','monthly_salary'}.issubset(df.columns) and not df[['education','monthly_salary']].dropna().empty:
    sns.boxplot(x='education', y='monthly_salary', data=df)
    plt.title('Salary Distribution by Education')
    plt.xticks(rotation=45)
    plt.show()
else:
    print("Skipping Salary by Education: required columns missing or empty")

# Correlation heatmap of numeric columns
numeric_df = df.select_dtypes(include=['int64', 'float64'])
if not numeric_df.empty:
    plt.figure(figsize=(10, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.show()
else:
    print("Skipping correlation heatmap: no numeric columns available")

print("✅ EDA Completed Successfully!")