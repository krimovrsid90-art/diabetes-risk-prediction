import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_data(path):
    """Load the diabetes CSV file."""
    return pd.read_csv(path)


def replace_hidden_zeros(df):
    """Impossible zeros mean missing values, so replace them with NaN."""
    df = df.copy()
    df[ZERO_COLS] = df[ZERO_COLS].replace(0, np.nan)
    return df


def split_data(df, test_size=0.2, random_state=42):
    """Stratified train/test split."""
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def fit_preprocessors(X_train):
    """Fit the imputer and scaler on the training data only."""
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_train)
    scaler = StandardScaler()
    scaler.fit(X_imp)
    return imputer, scaler


def apply_preprocessors(X, imputer, scaler):
    """Apply an already fitted imputer and scaler."""
    return scaler.transform(imputer.transform(X))