"""
=========================================================
Credit Risk Score Prediction
Local SHAP Explanation Engine
=========================================================
"""

import pandas as pd
import shap

from utils import (
    load_pipeline,
    create_dataframe,
)


# =========================================================
# FEATURE DESCRIPTIONS
# =========================================================

FEATURE_DESCRIPTIONS = {

    "num__fico_score":
        lambda d: f"Low FICO Score ({d['fico_score']})",

    "num__loan_income_ratio":
        lambda d: (
            f"High Loan-to-Income Ratio "
            f"({d['loan_amnt'] / d['annual_income']:.2f})"
        ),

    "num__loan_amnt":
        lambda d: (
            f"Large Loan Amount "
            f"({d['loan_amnt']:,})"
        ),

    "num__dti":
        lambda d: (
            f"High Debt-to-Income Ratio "
            f"({d['dti']}%)"
        ),

    "num__annual_income":
        lambda d: (
            f"Annual Income "
            f"({d['annual_income']:,})"
        ),

    "num__emp_length":
        lambda d: (
            f"Employment Length "
            f"({d['emp_length']} years)"
        ),

    "cat__purpose_small_business":
        lambda d: "Loan Purpose: Small Business",

    "cat__purpose_credit_card":
        lambda d: "Loan Purpose: Credit Card",

    "cat__purpose_debt_consolidation":
        lambda d: "Loan Purpose: Debt Consolidation",

    "cat__home_ownership_RENT":
        lambda d: "Applicant Lives in a Rented House",

    "cat__home_ownership_MORTGAGE":
        lambda d: "Applicant Owns a Mortgaged House",
}


class ExplanationEngine:

    def __init__(self):

        print("Loading model for explanation...")

        self.pipeline = load_pipeline()

        self.preprocessor = (
            self.pipeline.named_steps["preprocessor"]
        )

        self.model = (
            self.pipeline.named_steps["classifier"]
        )

        self.explainer = shap.TreeExplainer(
            self.model
        )

        self.feature_names = (
            self.preprocessor
            .get_feature_names_out()
        )

        print("Explanation Engine Ready.")


    # =====================================================
    # Explain Prediction
    # =====================================================

    def explain(self, input_data: dict):

        df = create_dataframe(input_data)

        transformed = self.preprocessor.transform(df)

        if hasattr(transformed, "toarray"):

            transformed = transformed.toarray()

        transformed_df = pd.DataFrame(
            transformed,
            columns=self.feature_names
        )

        shap_values = self.explainer.shap_values(
            transformed_df
        )

        if isinstance(shap_values, list):

            shap_values = shap_values[1][0]

        else:

            shap_values = shap_values[0]

        explanation_df = pd.DataFrame({

            "feature": self.feature_names,

            "impact": shap_values

        })

        explanation_df["abs_impact"] = (
            explanation_df["impact"].abs()
        )

        explanation_df = explanation_df.sort_values(
            by="abs_impact",
            ascending=False
        )

        top_features = explanation_df.head(5)

        explanations = []

        for _, row in top_features.iterrows():

            feature = row["feature"]

            impact = row["impact"]

            if feature in FEATURE_DESCRIPTIONS:

                description = FEATURE_DESCRIPTIONS[
                    feature
                ](input_data)

            else:

                description = feature.replace(
                    "num__", ""
                ).replace(
                    "cat__", ""
                ).replace(
                    "_", " "
                ).title()

            if impact > 0:

                explanations.append(
                    f"{description} increased the default risk."
                )

            else:

                explanations.append(
                    f"{description} reduced the default risk."
                )

        return explanations


# =====================================================
# Example
# =====================================================

if __name__ == "__main__":

    engine = ExplanationEngine()

    sample = {

        "loan_amnt": 50000,

        "annual_income": 25000,

        "dti": 45,

        "fico_score": 580,

        "experience": 1,

        "emp_length": 1,

        "purpose": "small_business",

        "home_ownership": "RENT",

        "state": "CA",

        "zip_code": "900xx"

    }

    explanation = engine.explain(sample)

    print("\nRisk Explanation")
    print("-" * 40)

    for item in explanation:

        print("•", item)