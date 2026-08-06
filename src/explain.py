"""
=========================================================
Credit Risk Score Prediction
SHAP Explainability Module
=========================================================
"""

import shap
import pandas as pd
import matplotlib.pyplot as plt

from config import MODEL_DIR, PROCESSED_DATA
from utils import (
    load_pipeline,
    engineer_features
)


# =========================================================
# LOAD PIPELINE
# =========================================================

print("=" * 60)
print("Loading Pipeline...")
print("=" * 60)


pipeline = load_pipeline()



# =========================================================
# LOAD DATA
# =========================================================

print("Loading Dataset...")

df = pd.read_csv(
    PROCESSED_DATA
)


df = engineer_features(
    df
)


X = df.drop(
    columns=["target"]
)


# Use sample because dataset is large

X_sample = X.sample(
    n=1000,
    random_state=42
)


print(
    "Using 1000 samples for SHAP."
)



# =========================================================
# EXTRACT STEPS
# =========================================================

preprocessor = pipeline.named_steps[
    "preprocessor"
]


model = pipeline.named_steps[
    "classifier"
]



# =========================================================
# TRANSFORM FEATURES
# =========================================================

print(
    "Transforming Features..."
)


X_transformed = preprocessor.transform(
    X_sample
)


# Convert sparse matrix to dense

if hasattr(
    X_transformed,
    "toarray"
):

    X_transformed = X_transformed.toarray()



# Feature names

feature_names = (
    preprocessor
    .get_feature_names_out()
)


X_transformed_df = pd.DataFrame(
    X_transformed,
    columns=feature_names
)



# =========================================================
# SHAP EXPLAINER
# =========================================================

print(
    "Generating SHAP Explainer..."
)


explainer = shap.TreeExplainer(
    model
)


shap_values = explainer.shap_values(
    X_transformed_df
)



# =========================================================
# FEATURE IMPORTANCE
# =========================================================

if isinstance(
    shap_values,
    list
):

    values = shap_values[1]

else:

    values = shap_values



importance = pd.DataFrame(
    {

        "feature":
            feature_names,

        "importance":
            abs(values).mean(axis=0)

    }
)



importance = importance.sort_values(
    by="importance",
    ascending=False
)



importance.to_csv(
    MODEL_DIR / "feature_importance.csv",
    index=False
)



# =========================================================
# SHAP SUMMARY PLOT
# =========================================================

plt.figure(
    figsize=(10,8)
)


shap.summary_plot(
    values,
    X_transformed_df,
    show=False
)



plt.savefig(
    MODEL_DIR / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)


plt.close()



print(
    "\nSHAP explanation completed successfully."
)

print(
    "Saved:",
    MODEL_DIR / "feature_importance.csv"
)