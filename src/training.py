import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score


def get_models():
    """The models compared in the project."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Logistic Regression (balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Random Forest (balanced)": RandomForestClassifier(
            class_weight="balanced", random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }


def evaluate(model, X_test, y_test, threshold=0.5):
    """Return precision, recall and F1 at a chosen threshold."""
    pred = (model.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    return {
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
    }


def save_model(model, path):
    joblib.dump(model, path)