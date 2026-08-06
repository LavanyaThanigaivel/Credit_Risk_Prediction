"""
=========================================================
Credit Risk Score Prediction
Utility Functions
=========================================================
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from config import MODEL_DIR


# =========================================================
# PICKLE FUNCTIONS
# =========================================================

def save_pickle(obj, filename):
    """
    Save Python object
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / filename
    joblib.dump(obj, path)


def load_pickle(filename):
    """
    Load Python object
    """
    path = MODEL_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"{filename} not found.")

    return joblib.load(path)


# =========================================================
# FEATURE ENGINEERING
# =========================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    df = add_ratio_features(df)

    df = add_credit_features(df)

    df = add_risk_flags(df)

    return df


# =========================================================
# RATIO FEATURES
# =========================================================

def add_ratio_features(df):

    df["loan_income_ratio"] = (
        df["loan_amnt"] /
        (df["annual_income"] + 1)
    )

    df["loan_percent_income"] = (
        df["loan_amnt"] /
        (df["annual_income"] + 1)
    ) * 100

    df["fico_dti_interaction"] = (
        df["fico_score"] *
        df["dti"]
    )

    return df


# =========================================================
# CREDIT FEATURES
# =========================================================

def create_fico_category(score):

    if score < 580:
        return "Poor"

    elif score < 670:
        return "Fair"

    elif score < 740:
        return "Good"

    elif score < 800:
        return "Very Good"

    else:
        return "Excellent"


def create_dti_category(dti):

    if dti < 20:
        return "Low"

    elif dti < 35:
        return "Medium"

    elif dti < 50:
        return "High"

    else:
        return "Very High"


def create_income_category(income):

    if income < 40000:
        return "Low"

    elif income < 80000:
        return "Medium"

    elif income < 150000:
        return "High"

    else:
        return "Very High"


def add_credit_features(df):

    df["fico_category"] = df["fico_score"].apply(
        create_fico_category
    )

    df["dti_category"] = df["dti"].apply(
        create_dti_category
    )

    df["income_category"] = df["annual_income"].apply(
        create_income_category
    )

    return df

# =========================================================
# RISK FLAGS
# =========================================================

def add_risk_flags(df):

    df["high_dti_flag"] = (
        df["dti"] >= 35
    ).astype(int)

    df["excellent_credit_flag"] = (
        df["fico_score"] >= 750
    ).astype(int)

    df["low_income_flag"] = (
        df["annual_income"] < 40000
    ).astype(int)

    df["large_loan_flag"] = (
        df["loan_amnt"] >= 25000
    ).astype(int)

    return df


# =========================================================
# INPUT VALIDATION
# =========================================================

def validate_input(df: pd.DataFrame):

    required_columns = [
        "loan_amnt",
        "annual_income",
        "dti",
        "fico_score",
        "experience",
        "emp_length",
        "purpose",
        "home_ownership",
        "state",
        "zip_code"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    return True


# =========================================================
# RISK SCORE
# =========================================================

def calculate_risk_score(probability):

    probability = float(probability)

    score = (1 - probability) * 100

    return round(score, 2)


# =========================================================
# RISK CATEGORY
# =========================================================

def get_risk_category(probability):

    if probability < 0.30:
        return "Low"

    elif probability < 0.60:
        return "Medium"

    else:
        return "High"


# =========================================================
# MODEL INFORMATION
# =========================================================

def get_model_info(model_name, roc_auc):

    return {
        "model": model_name,
        "roc_auc": round(roc_auc, 4)
    }


# =========================================================
# FEATURE LIST
# =========================================================

def get_feature_columns():

    return [

        # Numerical
        "loan_amnt",
        "annual_income",
        "dti",
        "fico_score",
        "experience",
        "emp_length",

        # Engineered Numerical
        "loan_income_ratio",
        "loan_percent_income",
        "fico_dti_interaction",

        # Engineered Binary
        "high_dti_flag",
        "excellent_credit_flag",
        "low_income_flag",
        "large_loan_flag",

        # Categorical
        "purpose",
        "home_ownership",
        "state",
        "zip_code",
        "fico_category",
        "dti_category",
        "income_category"
    ]


# =========================================================
# PIPELINE FILE NAME
# =========================================================

PIPELINE_FILE = "credit_risk_pipeline.pkl"


# =========================================================
# SAVE MODEL
# =========================================================

def save_pipeline(pipeline):

    save_pickle(
        pipeline,
        PIPELINE_FILE
    )


# =========================================================
# LOAD MODEL
# =========================================================

def load_pipeline():

    return load_pickle(
        PIPELINE_FILE
    )


# =========================================================
# CREATE SINGLE RECORD DATAFRAME
# =========================================================

def create_dataframe(data: dict):

    df = pd.DataFrame([data])

    validate_input(df)

    df = engineer_features(df)

    return df