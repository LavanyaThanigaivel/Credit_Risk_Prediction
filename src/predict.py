"""
=========================================================
Credit Risk Score Prediction
Prediction Module
=========================================================
"""

from utils import (
    create_dataframe,
    load_pipeline,
    calculate_risk_score,
    get_risk_category,
)

from explanation_engine import ExplanationEngine


class CreditRiskPredictor:

    def __init__(self):

        print("Loading trained pipeline...")

        self.pipeline = load_pipeline()

        print("Pipeline Loaded Successfully.")

        print("Loading Explanation Engine...")

        self.explainer = ExplanationEngine()

        print("Prediction System Ready.")


    # =====================================================
    # Predict
    # =====================================================

    def predict(self, input_data: dict):

        # Convert input dictionary to dataframe
        df = create_dataframe(input_data)

        # Predict probability
        probability = self.pipeline.predict_proba(df)[0][1]

        # Threshold tuning
        threshold = 0.2

        prediction = (
            1
            if probability >= threshold
            else 0
        )

        # Risk calculations
        risk_score = calculate_risk_score(
            probability
        )

        risk_category = get_risk_category(
            probability
        )

        # Generate SHAP explanation
        explanation = self.explainer.explain(
            input_data
        )

        result = {

            "prediction": int(prediction),

            "default_probability": round(
                probability * 100,
                2
            ),

            "risk_score": risk_score,

            "risk_category": risk_category,

            "loan_status": (
                "Default"
                if prediction == 1
                else "Non Default"
            ),

            "explanation": explanation

        }

        return result


# =====================================================
# Example Testing
# =====================================================

if __name__ == "__main__":

    predictor = CreditRiskPredictor()

    sample = {

       "loan_amnt": 8000,

    "annual_income": 120000,

    "dti": 8,

    "fico_score": 790,

    "experience": 1,

    "emp_length": 10,

    "purpose": "home_improvement",

    "home_ownership": "MORTGAGE",

    "state": "TX",

    "zip_code": "750xx"

    }

    result = predictor.predict(sample)

    print("\nPrediction Result")
    print("-" * 40)

    for key, value in result.items():

        if key == "explanation":

            print(f"\n{key.upper()}")

            for item in value:

                print(f"  • {item}")

        else:

            print(f"{key:25}: {value}")