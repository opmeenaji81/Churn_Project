"""Rebuild the final churn model from the raw data.

`Churn_Model.ipynb` is where the model is developed and selected. This module
contains the *result* of that work (the selected stacking ensemble with its
tuned hyperparameters) so the model can be re-fitted in any environment in
about a minute. `app.py` uses it automatically when the saved
`churn_pipeline.pkl` cannot be loaded, which happens when the installed
scikit-learn version differs from the one that created the file.

Run directly to regenerate the pickle for the current environment:
    python train_model.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Churn_Modelling.csv"
MODEL_PATH = BASE_DIR / "churn_pipeline.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "Exited"
NUMERIC_FEATURES = ["CreditScore", "Age", "Tenure", "Balance",
                    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
CATEGORICAL_FEATURES = ["Geography", "Gender"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_pipeline():
    """Un-fitted pipeline identical to the one selected in Churn_Model.ipynb."""
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])

    # Base learners with the hyperparameters found by RandomizedSearchCV.
    base_learners = [
        ("Random Forest", RandomForestClassifier(
            n_estimators=339, max_depth=7, min_samples_leaf=17, max_features=0.5,
            class_weight="balanced_subsample", random_state=RANDOM_STATE)),
        ("Gradient Boosting", GradientBoostingClassifier(
            n_estimators=263, learning_rate=0.021648036763001914, max_depth=3,
            subsample=0.672894435115225, min_samples_leaf=21, random_state=RANDOM_STATE)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(
            max_iter=101, learning_rate=0.030427486853307414, max_leaf_nodes=13,
            min_samples_leaf=51, l2_regularization=0.036664218320637224,
            class_weight="balanced", random_state=RANDOM_STATE)),
        ("Logistic Regression", LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
    ]
    stack = StackingClassifier(
        estimators=base_learners,
        final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        stack_method="predict_proba",
        cv=3,
    )
    return Pipeline([("preprocessing", preprocessor), ("model", stack)])


def fit_model():
    """Fit the pipeline on the same 80% training split used in the notebook."""
    df = pd.read_csv(DATA_PATH)
    X_train, _, y_train, _ = train_test_split(
        df[FEATURES], df[TARGET], test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_STATE)
    return build_pipeline().fit(X_train, y_train)


def save_model(pipeline):
    """Write the pickle and stamp the metadata with the current scikit-learn version."""
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    meta = json.loads(METADATA_PATH.read_text())
    meta["sklearn_version"] = sklearn.__version__
    METADATA_PATH.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    model = fit_model()
    save_model(model)
    print(f"Saved {MODEL_PATH.name} for scikit-learn {sklearn.__version__}")
