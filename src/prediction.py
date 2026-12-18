from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
THRESHOLD = 0.35  # lowered from 0.5 so fewer diabetic patients are missed


def predict_patient(values):
    """values: dict with the 8 features. Use 0 for an unknown value."""
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    imputer = joblib.load(MODELS_DIR / "imputer.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")

    row = pd.DataFrame([values], columns=FEATURES)
    for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        row[col] = row[col].replace(0, np.nan)