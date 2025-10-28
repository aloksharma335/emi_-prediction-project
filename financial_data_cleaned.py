import pandas as pd
# data = {
#     'name':[ 'alok', 'abcd' ],
#     'age':[ 22,33],
#     'city':['sss','dd']

df= pd.read_csv(r"C:\Users\RRanjan\Desktop\EMI predict\emi predict\emi_prediction_dataset.csv")
print(df)

df.head()
print(df.head())

df.tail()
print(df.tail(10))


df.info()
print(df.info())

# df.isnull().sum()
# print(df.isnull().sum())



# --- ⿡ Fill missing categorical value ---
if 'education' in df.columns:
    df['education'] = df['education'].fillna(df['education'].mode()[0])

# --- ⿢ Fill monthly_rent ---
if 'house_type' in df.columns and 'monthly_rent' in df.columns:
    df.loc[df['house_type'] == 'Owned', 'monthly_rent'] = 0
    # Convert to numeric safely before filling
    df['monthly_rent'] = pd.to_numeric(df['monthly_rent'], errors='coerce')
    df['monthly_rent'] = df['monthly_rent'].fillna(df['monthly_rent'].median())

# --- ⿣ Fill numeric columns with median safely ---
numeric_cols = ['credit_score', 'bank_balance', 'emergency_fund']

for col in numeric_cols:
    if col in df.columns:
        # Convert any text or symbols to NaN
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].fillna(df[col].median())

# --- ⿤ Final check ---
print("✅ Missing values after cleaning:\n", df.isnull().sum())

df.to_csv("financial_data_cleaned.csv", index=False)
print("✅ Cleaned data saved successfully!")