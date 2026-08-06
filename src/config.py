from pathlib import Path

# Project Root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data
RAW_DATA = PROJECT_ROOT / "data" / "raw" / "loan_zenodo.csv"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed" / "cleaned_loan_zenodo.csv"

# Models
MODEL_DIR = PROJECT_ROOT / "models"

FINAL_MODEL = MODEL_DIR / "final_model.pkl"
SCALER = MODEL_DIR / "scaler.pkl"
ENCODERS = MODEL_DIR / "encoders.pkl"
FEATURE_COLUMNS = MODEL_DIR / "columns.pkl"
MODEL_NAME = MODEL_DIR / "model_name.pkl"
THRESHOLD = MODEL_DIR / "threshold.pkl"

# Reports
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)