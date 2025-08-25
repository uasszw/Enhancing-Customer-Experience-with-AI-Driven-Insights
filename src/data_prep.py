import pandas as pd
import numpy as np

# ==============================
# Load Data
# ==============================
def load_data(path):
    """
    Load dataset from a CSV file.
    """
    try:
        df = pd.read_csv(path)
        print(f"✅ Data loaded successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

# ==============================
# Basic Cleaning
# ==============================
def basic_clean(df):
    """
    Perform basic data cleaning:
    - Remove duplicates
    - Handle missing values
    - Strip column names
    """
    df = df.copy()

    # Remove duplicates
    df = df.drop_duplicates()

    # Handle missing values (simple strategy: fill numeric with mean, categorical with mode)
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            df[col] = df[col].fillna(df[col].mean())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    # Strip spaces from column names
    df.columns = df.columns.str.strip()

    print("✅ Basic cleaning done.")
    return df

# ==============================
# Feature Engineering
# ==============================
def make_features(df):
    """
    Example feature engineering:
    - Create tenure categories
    - Create average monthly spend
    """
    df = df.copy()

    # Example: if 'tenure' column exists, bucketize it
    if "tenure" in df.columns:
        df['tenure_group'] = pd.cut(
            df['tenure'],
            bins=[0, 12, 24, 48, 60, np.inf],
            labels=['0-12m', '12-24m', '24-48m', '48-60m', '60m+']
        )

    # Example: if 'TotalCharges' and 'tenure' exist, create AvgMonthlySpend
    if "TotalCharges" in df.columns and "tenure" in df.columns:
        df['AvgMonthlySpend'] = df['TotalCharges'] / (df['tenure'].replace(0, 1))

    print("✅ Feature engineering complete.")
    return df
