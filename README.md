# 💳 Credit Risk Score Prediction using Machine Learning

A complete end-to-end Machine Learning application that predicts the probability of loan default using historical loan data. The project compares multiple classification algorithms, performs feature engineering, provides explainable AI (SHAP), and deploys the trained model through a Flask web application.

---

## 📌 Features

- Data preprocessing and cleaning
- Feature engineering
- Multiple ML model comparison
  - Logistic Regression
  - XGBoost
  - LightGBM
- Automatic best model selection
- Threshold tuning for improved recall
- Model evaluation with multiple metrics
- SHAP Explainable AI (XAI)
- AI-generated risk explanation
- Flask-based web application
- Interactive frontend for loan prediction

---

## 🛠️ Tech Stack

### Programming Language
- Python 3.10

### Machine Learning
- Scikit-learn
- LightGBM
- XGBoost
- SHAP

### Backend
- Flask

### Data Processing
- Pandas
- NumPy

### Visualization
- Matplotlib

### Model Persistence
- Joblib

---

## 📂 Project Structure

```text
Credit_Risk_Prediction/
│
├── app/
│   ├── app.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       ├── css/
│       └── js/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── credit_risk_pipeline.pkl
│   ├── evaluation_metrics.json
│   ├── feature_importance.csv
│   ├── roc_curve.png
│   ├── shap_summary.png
│   └── model_comparison.csv
│
├── src/
│   ├── config.py
│   ├── utils.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   ├── threshold_tuning.py
│   ├── evaluation.py
│   ├── predict.py
│   ├── explain.py
│   └── explanation_engine.py
│
├── requirements.txt
└── README.md
```

---

## 📊 Machine Learning Workflow

```
Raw Loan Dataset
        │
        ▼
Data Cleaning
        │
        ▼
Feature Engineering
        │
        ▼
Train/Test Split
        │
        ▼
Model Training
(Logistic Regression,
XGBoost,
LightGBM)
        │
        ▼
Best Model Selection
        │
        ▼
Threshold Tuning
        │
        ▼
Model Evaluation
        │
        ▼
SHAP Explainability
        │
        ▼
Flask Web Application
```

---

## 📈 Model Performance

### Best Performing Model

**LightGBM**

| Metric | Score |
|---------|-------|
| ROC-AUC | **0.6708** |
| Accuracy | **0.8005** |
| Precision | **0.5592** |
| Recall | **0.0067** (Default threshold) |

### After Threshold Tuning (0.2)

| Metric | Score |
|---------|-------|
| Accuracy | 0.6138 |
| Precision | 0.2901 |
| Recall | **0.6447** |
| F1 Score | 0.4001 |
| ROC-AUC | 0.6751 |

Threshold tuning significantly improved recall, making the model more suitable for identifying high-risk loan applicants.

---

## 📊 Feature Engineering

The following features were created to improve prediction performance:

- Loan to Income Ratio
- Loan Percent Income
- FICO × DTI Interaction
- High DTI Flag
- Excellent Credit Flag
- Low Income Flag
- Large Loan Flag
- Income Category
- FICO Category
- DTI Category

---

## 🤖 Explainable AI

The project integrates SHAP (SHapley Additive exPlanations) to improve model transparency.

Generated outputs include:

- SHAP Summary Plot
- Feature Importance
- Human-readable AI Risk Explanation

Example:

```
Risk Explanation

• Low FICO Score increased default risk.
• High Loan-to-Income Ratio increased default risk.
• Large Loan Amount increased default risk.
• High Debt-to-Income Ratio increased default risk.
• Loan Purpose: Small Business increased default risk.
```

---

## 🌐 Web Application

The Flask application allows users to:

- Enter loan applicant information
- Predict default probability
- View risk score
- View risk category
- View AI-generated explanation

Example Output:

```
Loan Status:
Default

Default Probability:
61.48%

Risk Score:
38.52

Risk Category:
High
```

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/LavanyaThanigaivel/Credit_Risk_Prediction.git
```

Move into the project

```bash
cd Credit_Risk_Prediction
```

Create virtual environment

```bash
python -m venv venv
```

Activate environment

Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run Flask application

```bash
python app/app.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

## 📁 Dataset

The dataset is **not included** in this repository because of GitHub file size limitations.

Place the dataset as:

```
data/raw/loan_zenodo.csv
```

Then run:

```bash
python src/data_preprocessing.py
```

to generate the processed dataset.

---

## 📸 Screenshots

Add screenshots here after uploading them.

Example:

- Home Page
- Prediction Result
- SHAP Summary Plot
- ROC Curve

---

## 🔮 Future Enhancements

- User Authentication
- REST API
- Docker Deployment
- Cloud Deployment (Render/AWS/Azure)
- Real-time Loan Approval Dashboard
- PDF Report Generation

---

## 👩‍💻 Author

**Lavanya Thanigaivel**

B.E. Computer Science and Engineering  
Madras Institute of Technology (MIT), Anna University

GitHub:
https://github.com/LavanyaThanigaivel

---

## 📜 License

This project is developed for educational and learning purposes.