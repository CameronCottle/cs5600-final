"""
preprocess.py

Cleans and prepares the Ethereum Fraud Detection dataset for modeling.

Steps:
1. Load raw CSV.
2. Drop index-like and address columns.
3. Handle missing values:
   - ERC20 numeric features: fill with 0 (no ERC20 activity).
   - ERC20 token-type categorical features: fill with "None".
4. Encode categorical token-type features with LabelEncoder.
5. Optionally drop obviously redundant columns.
6. Split into train/test sets.
7. Save cleaned full dataset to processed_data.csv.
"""

import os
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


RAW_DATA_PATH = "data/transaction_dataset.csv"      # adjust if needed
PROCESSED_DATA_PATH = "data/processed_data.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_raw_dataset(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Ethereum fraud dataset from CSV."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    df = pd.read_csv(path)
    return df


def drop_irrelevant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop non-predictive columns:
    - CSV/positional indices
    - Address (unique identifier, can cause overfitting / leakage)
    """
    cols_to_drop = ["Unnamed: 0", "Index", "Address"]
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors="ignore")
    return df


def handle_missing_erc20_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """
    For ERC20-related numeric features, missing values represent
    'no ERC20 activity'. Fill these with 0.
    """
    # Automatically detect ERC20 numeric columns by name + dtype
    erc20_numeric_cols = [
        col for col in df.columns
        if ("ERC20" in col or " Total ERC20" in col)
        and df[col].dtype != "object"
    ]

    if erc20_numeric_cols:
        df[erc20_numeric_cols] = df[erc20_numeric_cols].fillna(0)

    return df


def handle_erc20_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle ERC20 categorical features:
    - Fill missing with "None"
    - Label encode them
    """
    # Columns that contain token type information
    erc20_cat_cols = [
        col for col in df.columns
        if "token type" in col or "ERC20_most_rec_token_type" in col
    ]

    if not erc20_cat_cols:
        return df

    df[erc20_cat_cols] = df[erc20_cat_cols].fillna("None")

    # Label-encode each categorical column separately
    for col in erc20_cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    return df


def drop_redundant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optionally drop columns that are clearly redundant/duplicated.
    Example: ' ERC20 uniq sent addr.1' often duplicates ' ERC20 uniq sent addr'.
    """
    col_main = " ERC20 uniq sent addr"
    col_dup = " ERC20 uniq sent addr.1"

    if col_main in df.columns and col_dup in df.columns:
        try:
            if df[col_main].equals(df[col_dup]):
                df = df.drop(columns=[col_dup])
        except Exception:
            # If comparison fails for any reason, keep both
            pass

    return df


def preprocess(
    raw_path: str = RAW_DATA_PATH,
    processed_path: str = PROCESSED_DATA_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Full preprocessing pipeline:
    - Load raw data
    - Clean & encode features
    - Split into train/test
    - Save processed full dataset to CSV

    Returns:
        X_train, X_test, y_train, y_test
    """
    # 1. Load
    df = load_raw_dataset(raw_path)

    # 2. Drop irrelevant columns
    df = drop_irrelevant_columns(df)

    # 3. Handle ERC20 numeric missing values
    df = handle_missing_erc20_numeric(df)

    # 4. Handle ERC20 categorical features
    df = handle_erc20_categorical(df)

    # 5. Drop obvious redundant columns (if applicable)
    df = drop_redundant_columns(df)

    # 6. Separate features and labels
    if "FLAG" not in df.columns:
        raise KeyError("Expected label column 'FLAG' not found in dataset.")
    y = df["FLAG"]
    X = df.drop(columns=["FLAG"])

    # 7. Train/test split (stratified to preserve fraud ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # 8. Save processed full dataset
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Run the preprocessing pipeline and print some quick stats
    X_train, X_test, y_train, y_test = preprocess()

    print("=== Preprocessing Complete ===")
    print(f"Processed dataset saved to: {PROCESSED_DATA_PATH}")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"y_train distribution:\n{y_train.value_counts(normalize=True)}")
    print(f"y_test distribution:\n{y_test.value_counts(normalize=True)}")
