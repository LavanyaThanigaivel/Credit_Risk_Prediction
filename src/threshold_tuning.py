import pandas as pd
import joblib

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

from config import MODEL_DIR, PROCESSED_DATA
from utils import engineer_features


# Load model

pipeline = joblib.load(
    MODEL_DIR / "credit_risk_pipeline.pkl"
)


# Load data

df = pd.read_csv(PROCESSED_DATA)

df = engineer_features(df)


X = df.drop(columns=["target"])
y = df["target"]


# Probability

prob = pipeline.predict_proba(X)[:,1]


for threshold in [0.2,0.3,0.4,0.5]:

    pred = (prob >= threshold).astype(int)

    print("\nThreshold:", threshold)

    print(
        "Precision:",
        precision_score(y,pred)
    )

    print(
        "Recall:",
        recall_score(y,pred)
    )

    print(
        "F1:",
        f1_score(y,pred)
    )