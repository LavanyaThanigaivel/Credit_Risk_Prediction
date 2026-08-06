"""
=========================================================
Credit Risk Score Prediction
Model Training
=========================================================
"""

import json
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from config import (
    MODEL_DIR,
    PROCESSED_DATA,
)

from utils import (
    engineer_features,
    get_feature_columns,
    save_pipeline,
)

warnings.filterwarnings("ignore")


# =====================================================
# LOAD DATA
# =====================================================

print("=" * 60)
print("Loading Processed Dataset...")
print("=" * 60)

df = pd.read_csv(PROCESSED_DATA)

df = engineer_features(df)

X = df.drop(columns=["target"])
y = df["target"]


# =====================================================
# FEATURE TYPES
# =====================================================

numeric_features = [
    "loan_amnt",
    "annual_income",
    "dti",
    "fico_score",
    "experience",
    "emp_length",
    "loan_income_ratio",
    "loan_percent_income",
    "fico_dti_interaction",
    "high_dti_flag",
    "excellent_credit_flag",
    "low_income_flag",
    "large_loan_flag",
]

categorical_features = [
    "purpose",
    "home_ownership",
    "state",
    "zip_code",
    "fico_category",
    "dti_category",
    "income_category",
]


# =====================================================
# PREPROCESSOR
# =====================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numeric_features,
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
    ]
)


# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print(f"Training Samples : {len(X_train):,}")
print(f"Testing Samples  : {len(X_test):,}")


# =====================================================
# MODELS
# =====================================================

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "XGBoost":
        XGBClassifier(
            random_state=42,
            eval_metric="logloss",
        ),

    "LightGBM":
        LGBMClassifier(
            random_state=42,
            verbose=-1,
        ),
}


# =====================================================
# VARIABLES
# =====================================================

results = []

best_auc = 0

best_pipeline = None

best_model_name = ""

# =====================================================
# TRAIN MODELS
# =====================================================

for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline(
        [
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                model
            ),
        ]
    )

    pipeline.fit(
        X_train,
        y_train
    )

    y_prob = pipeline.predict_proba(
        X_test
    )[:,1]

    auc = roc_auc_score(
        y_test,
        y_prob
    )

    y_pred = pipeline.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred
    )

    recall = recall_score(
        y_test,
        y_pred
    )

    f1 = f1_score(
        y_test,
        y_pred
    )

    print(
        f"{name} ROC-AUC : {auc:.4f}"
    )


    results.append(
        {
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": auc
        }
    )


    if auc > best_auc:

        best_auc = auc
        best_pipeline = pipeline
        best_model_name = name



# =====================================================
# SAVE BEST MODEL
# =====================================================

print("\nBest Model:")
print(best_model_name)

print(
    "Best ROC-AUC:",
    best_auc
)


save_pipeline(
    best_pipeline
)

print(
    "Pipeline Saved Successfully"
)

# =====================================================
# SAVE MODEL INFORMATION
# =====================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_info = {

    "best_model": best_model_name,
    "roc_auc": round(best_auc, 4),
    "train_samples": len(X_train),
    "test_samples": len(X_test)

}

with open(
    MODEL_DIR / "model_info.json",
    "w"
) as f:

    json.dump(
        model_info,
        f,
        indent=4
    )


# =====================================================
# SAVE METRICS
# =====================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    MODEL_DIR / "model_comparison.csv",
    index=False
)

print(results_df)


# =====================================================
# ROC CURVE
# =====================================================

y_prob = best_pipeline.predict_proba(X_test)[:, 1]

fpr, tpr, _ = roc_curve(
    y_test,
    y_prob
)

plt.figure(figsize=(8,6))

plt.plot(
    fpr,
    tpr,
    label=f"{best_model_name} (AUC={best_auc:.4f})"
)

plt.plot(
    [0,1],
    [0,1],
    "--"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.grid(True)

plt.savefig(
    MODEL_DIR / "roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =====================================================
# CLASSIFICATION REPORT
# =====================================================

y_pred = best_pipeline.predict(X_test)

report = classification_report(
    y_test,
    y_pred
)

with open(
    MODEL_DIR / "classification_report.txt",
    "w"
) as f:

    f.write(report)


# =====================================================
# CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

pd.DataFrame(cm).to_csv(
    MODEL_DIR / "confusion_matrix.csv",
    index=False
)

print("\nTraining Completed Successfully.")
print("All model artifacts saved in models/")