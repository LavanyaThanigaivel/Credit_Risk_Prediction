"""
=========================================================
Credit Risk Score Prediction
Model Evaluation
=========================================================
"""

import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)

from config import MODEL_DIR, PROCESSED_DATA
from utils import engineer_features


# =========================================================
# LOAD MODEL
# =========================================================

print("=" * 60)
print("Loading Saved Pipeline...")
print("=" * 60)


pipeline = joblib.load(
    MODEL_DIR / "credit_risk_pipeline.pkl"
)



# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(
    PROCESSED_DATA
)


df = engineer_features(df)


X = df.drop(
    columns=["target"]
)

y = df["target"]



# =========================================================
# PREDICTIONS
# =========================================================

print("\nGenerating Predictions...")


# Probability prediction

y_prob = pipeline.predict_proba(X)[:, 1]


# Threshold selected from tuning

threshold = 0.2


# Apply threshold

y_pred = (
    y_prob >= threshold
).astype(int)



# =========================================================
# METRICS
# =========================================================

accuracy = accuracy_score(
    y,
    y_pred
)

precision = precision_score(
    y,
    y_pred
)

recall = recall_score(
    y,
    y_pred
)

f1 = f1_score(
    y,
    y_pred
)

auc = roc_auc_score(
    y,
    y_prob
)



print("\nModel Performance")
print("-" * 40)

print(
    f"Threshold: {threshold}"
)

print(
    f"Accuracy : {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall   : {recall:.4f}"
)

print(
    f"F1 Score : {f1:.4f}"
)

print(
    f"ROC AUC  : {auc:.4f}"
)



# =========================================================
# SAVE METRICS
# =========================================================

metrics = {

    "Threshold": threshold,

    "Accuracy": round(
        accuracy,
        4
    ),

    "Precision": round(
        precision,
        4
    ),

    "Recall": round(
        recall,
        4
    ),

    "F1 Score": round(
        f1,
        4
    ),

    "ROC AUC": round(
        auc,
        4
    )

}


with open(
    MODEL_DIR / "evaluation_metrics.json",
    "w"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )



# =========================================================
# CLASSIFICATION REPORT
# =========================================================

report = classification_report(
    y,
    y_pred
)


print("\nClassification Report")
print("-" * 40)

print(report)



with open(
    MODEL_DIR / "classification_report.txt",
    "w"
) as f:

    f.write(report)



# =========================================================
# CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(
    y,
    y_pred
)


cm_df = pd.DataFrame(
    cm,
    index=[
        "Actual 0",
        "Actual 1"
    ],
    columns=[
        "Pred 0",
        "Pred 1"
    ],
)


print("\nConfusion Matrix")
print(cm_df)



cm_df.to_csv(
    MODEL_DIR / "confusion_matrix.csv"
)



# =========================================================
# ROC CURVE
# =========================================================

fpr, tpr, _ = roc_curve(
    y,
    y_prob
)


plt.figure(
    figsize=(8,6)
)


plt.plot(
    fpr,
    tpr,
    label=f"AUC = {auc:.4f}"
)


plt.plot(
    [0,1],
    [0,1],
    "--"
)


plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "ROC Curve"
)


plt.legend()

plt.grid(True)


plt.savefig(
    MODEL_DIR / "roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close()



# =========================================================
# SAVE THRESHOLD
# =========================================================

joblib.dump(
    threshold,
    MODEL_DIR / "threshold.pkl"
)



# =========================================================
# FINISHED
# =========================================================

print("\nEvaluation Completed Successfully.")

print(
    f"Results saved to: {MODEL_DIR}"
)