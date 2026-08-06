"""
=========================================================
Credit Risk Score Prediction
Flask Application
=========================================================
"""

import sys
from pathlib import Path

from flask import Flask, render_template, request


# =========================================================
# ADD SRC DIRECTORY TO PATH
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.append(str(BASE_DIR / "src"))

from predict import CreditRiskPredictor


# =========================================================
# INITIALIZE FLASK
# =========================================================

app = Flask(__name__)

predictor = CreditRiskPredictor()


# =========================================================
# HOME PAGE
# =========================================================

@app.route("/")
def home():

    return render_template("index.html")


# =========================================================
# PREDICTION
# =========================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        input_data = {

            "loan_amnt": float(
                request.form["loan_amnt"]
            ),

            "annual_income": float(
                request.form["annual_income"]
            ),

            "dti": float(
                request.form["dti"]
            ),

            "fico_score": int(
                request.form["fico_score"]
            ),

            "experience": int(
                request.form["experience"]
            ),

            "emp_length": int(
                request.form["emp_length"]
            ),

            "purpose": request.form[
                "purpose"
            ],

            "home_ownership": request.form[
                "home_ownership"
            ],

            "state": request.form[
                "state"
            ],

            "zip_code": request.form[
                "zip_code"
            ]

        }

        result = predictor.predict(
            input_data
        )

        return render_template(
            "index.html",
            result=result
        )

    except Exception as e:

        return render_template(
            "index.html",
            error=str(e)
        )


# =========================================================
# HEALTH CHECK
# =========================================================

@app.route("/health")
def health():

    return {
        "status": "Running",
        "model": "LightGBM",
        "application": "Credit Risk Score Prediction"
    }


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )