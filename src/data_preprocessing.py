"""
====================================================
Credit Risk Score Prediction
Data Preprocessing Module
Author: Lavanya
====================================================
"""

import logging
from pathlib import Path

import pandas as pd

from config import RAW_DATA, PROCESSED_DATA

# --------------------------------------------------
# Logging Configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Required Columns
# --------------------------------------------------

FEATURE_MAPPING = {
    "loan_amnt": "loan_amnt",
    "revenue": "annual_income",
    "dti_n": "dti",
    "fico_n": "fico_score",
    "experience_c": "experience",
    "emp_length": "emp_length",
    "purpose": "purpose",
    "home_ownership_n": "home_ownership",
    "addr_state": "state",
    "zip_code": "zip_code",
    "Default": "target"
}


# --------------------------------------------------
# Employment Length Mapping
# --------------------------------------------------

EMP_LENGTH_MAP = {
    "< 1 year": 0,
    "1 year": 1,
    "2 years": 2,
    "3 years": 3,
    "4 years": 4,
    "5 years": 5,
    "6 years": 6,
    "7 years": 7,
    "8 years": 8,
    "9 years": 9,
    "10+ years": 10,
    "10 years": 10,
    "n/a": 0,
    "NI": 0
}


# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

def load_dataset() -> pd.DataFrame:

    logger.info("Loading dataset...")

    if not Path(RAW_DATA).exists():
        raise FileNotFoundError(f"Dataset not found:\n{RAW_DATA}")

    df = pd.read_csv(RAW_DATA, low_memory=False)

    logger.info(f"Dataset Loaded Successfully")
    logger.info(f"Rows : {df.shape[0]:,}")
    logger.info(f"Columns : {df.shape[1]}")

    return df


# --------------------------------------------------
# Select Required Features
# --------------------------------------------------

def select_features(df: pd.DataFrame) -> pd.DataFrame:

    logger.info("Selecting required features...")

    df = df[list(FEATURE_MAPPING.keys())]

    df = df.rename(columns=FEATURE_MAPPING)

    logger.info(f"Selected {len(df.columns)} columns")

    return df


# --------------------------------------------------
# Clean Employment Length
# --------------------------------------------------

def clean_emp_length(df: pd.DataFrame):

    logger.info("Cleaning Employment Length...")

    df["emp_length"] = (
        df["emp_length"]
        .map(EMP_LENGTH_MAP)
        .fillna(0)
        .astype(int)
    )

    return df


# --------------------------------------------------
# Handle Missing Values
# --------------------------------------------------

def handle_missing_values(df):

    logger.info("Handling Missing Values...")

    numeric_columns = [
        "loan_amnt",
        "annual_income",
        "dti",
        "fico_score",
        "experience",
        "emp_length"
    ]

    categorical_columns = [
        "purpose",
        "home_ownership",
        "state",
        "zip_code"
    ]

    for col in numeric_columns:

        if df[col].isnull().sum():

            median = df[col].median()

            df[col] = df[col].fillna(median)

    for col in categorical_columns:

        if df[col].isnull().sum():

            mode = df[col].mode()[0]

            df[col] = df[col].fillna(mode)

    return df


# --------------------------------------------------
# Remove Duplicate Records
# --------------------------------------------------

def remove_duplicates(df):

    before = len(df)

    df = df.drop_duplicates()

    after = len(df)

    logger.info(f"Removed {before-after} duplicate rows")

    return df


# --------------------------------------------------
# Dataset Summary
# --------------------------------------------------

def dataset_summary(df):

    logger.info("=" * 50)

    logger.info("Dataset Summary")

    logger.info("=" * 50)

    logger.info(df.info())

    logger.info(df.describe(include="all"))

    logger.info("Target Distribution")

    logger.info(df["target"].value_counts())

    logger.info(
        f"Default Rate : {df['target'].mean()*100:.2f}%"
    )


# --------------------------------------------------
# Save Dataset
# --------------------------------------------------

def save_dataset(df):

    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(PROCESSED_DATA, index=False)

    logger.info(f"Saved cleaned dataset")

    logger.info(PROCESSED_DATA)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    logger.info("=" * 60)
    logger.info("Credit Risk Data Preprocessing Started")
    logger.info("=" * 60)

    df = load_dataset()

    df = select_features(df)

    df = clean_emp_length(df)

    df = handle_missing_values(df)

    df = remove_duplicates(df)

    dataset_summary(df)

    save_dataset(df)

    logger.info("=" * 60)
    logger.info("Preprocessing Completed Successfully")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()