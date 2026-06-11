from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
DATA_PATH = DATA_DIR / "synthetic_claims.csv"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
FEATURE_IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"
EXPLAINER_PATH = MODEL_DIR / "shap_explainer.joblib"

TARGET_COLUMN = "fraud_label"

CATEGORICAL_FEATURES = [
    "gender",
    "hospital_type",
    "treatment_type",
    "chronic_disease",
]

NUMERIC_FEATURES = [
    "age",
    "claim_amount",
    "number_of_days_admitted",
    "past_claims",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def ensure_directories() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def generate_synthetic_claims(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """Generate realistic, imbalanced healthcare insurance claim records."""
    rng = np.random.default_rng(random_state)

    age = np.clip(rng.normal(46, 16, n_samples).round(), 18, 90).astype(int)
    gender = rng.choice(["Male", "Female", "Other"], n_samples, p=[0.49, 0.49, 0.02])
    hospital_type = rng.choice(
        ["Government", "Private", "Clinic", "Specialty"],
        n_samples,
        p=[0.32, 0.42, 0.16, 0.10],
    )
    treatment_type = rng.choice(
        ["Emergency", "Surgery", "Diagnostic", "Therapy", "Medication"],
        n_samples,
        p=[0.18, 0.18, 0.24, 0.20, 0.20],
    )
    chronic_disease = rng.choice(["No", "Yes"], n_samples, p=[0.72, 0.28])
    past_claims = rng.poisson(1.3, n_samples).clip(0, 8)
    number_of_days_admitted = rng.poisson(3.2, n_samples).clip(0, 28)

    treatment_cost_multiplier = pd.Series(treatment_type).map(
        {
            "Medication": 0.55,
            "Diagnostic": 0.75,
            "Therapy": 1.00,
            "Emergency": 1.35,
            "Surgery": 2.25,
        }
    ).to_numpy()
    hospital_multiplier = pd.Series(hospital_type).map(
        {
            "Government": 0.75,
            "Clinic": 0.90,
            "Private": 1.25,
            "Specialty": 1.65,
        }
    ).to_numpy()
    chronic_multiplier = np.where(chronic_disease == "Yes", 1.22, 1.0)

    base_amount = rng.lognormal(mean=8.85, sigma=0.55, size=n_samples)
    claim_amount = (
        base_amount
        * treatment_cost_multiplier
        * hospital_multiplier
        * chronic_multiplier
        * (1 + number_of_days_admitted * 0.045)
    )
    claim_amount = np.round(np.clip(claim_amount, 500, 250000), 2)

    amount_z = (claim_amount - claim_amount.mean()) / claim_amount.std()
    risk_score = (
        -3.35
        + 0.72 * (amount_z > 1.0)
        + 0.55 * (amount_z > 1.8)
        + 0.45 * (past_claims >= 4)
        + 0.38 * (number_of_days_admitted >= 10)
        + 0.40 * (hospital_type == "Private")
        + 0.52 * (hospital_type == "Specialty")
        + 0.52 * (treatment_type == "Surgery")
        + 0.36 * (treatment_type == "Emergency")
        + 0.28 * (chronic_disease == "Yes")
        + rng.normal(0, 0.42, n_samples)
    )
    fraud_probability = 1 / (1 + np.exp(-risk_score))
    fraud_label = rng.binomial(1, fraud_probability)

    missing_mask = rng.random(n_samples) < 0.025
    claim_amount = claim_amount.astype(float)
    claim_amount[missing_mask] = np.nan

    age_missing_mask = rng.random(n_samples) < 0.012
    age_with_missing = age.astype(float)
    age_with_missing[age_missing_mask] = np.nan

    return pd.DataFrame(
        {
            "age": age_with_missing,
            "gender": gender,
            "claim_amount": claim_amount,
            "hospital_type": hospital_type,
            "treatment_type": treatment_type,
            "number_of_days_admitted": number_of_days_admitted,
            "past_claims": past_claims,
            "chronic_disease": chronic_disease,
            TARGET_COLUMN: fraud_label,
        }
    )


def load_or_create_dataset(force_regenerate: bool = False) -> pd.DataFrame:
    ensure_directories()
    if DATA_PATH.exists() and not force_regenerate:
        return pd.read_csv(DATA_PATH)

    df = generate_synthetic_claims()
    df.to_csv(DATA_PATH, index=False)
    return df


def evaluate_classifier(model: Any, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    y_pred = model.predict(x_test)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(x_test)[:, 1]
    else:
        y_score = model.decision_function(x_test)

    fpr, tpr, thresholds = roc_curve(y_test, y_score)
    matrix = confusion_matrix(y_test, y_pred)

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_score)),
        "confusion_matrix": matrix.tolist(),
        "roc_curve": {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": thresholds.tolist(),
        },
    }


def risk_category(probability: float) -> str:
    if probability >= 0.70:
        return "High Risk"
    if probability >= 0.35:
        return "Medium Risk"
    return "Low Risk"


def load_artifacts() -> dict[str, Any]:
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        raise FileNotFoundError("Model artifacts not found. Run `python train.py` first.")

    artifacts = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    feature_importance = pd.read_csv(FEATURE_IMPORTANCE_PATH)
    explainer = joblib.load(EXPLAINER_PATH) if EXPLAINER_PATH.exists() else None

    return {
        **artifacts,
        "metrics": metrics,
        "feature_importance": feature_importance,
        "explainer": explainer,
    }


def predict_claim(model: Any, claim: pd.DataFrame) -> pd.DataFrame:
    probabilities = model.predict_proba(claim[FEATURE_COLUMNS])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    result = claim.copy()
    result["fraud_prediction"] = predictions
    result["fraud_probability"] = probabilities
    result["risk_category"] = [risk_category(float(prob)) for prob in probabilities]
    return result


def build_human_explanation(row: pd.Series, feature_importance: pd.DataFrame) -> str:
    important = feature_importance.head(5)["feature"].tolist()
    signals: list[str] = []

    if "claim_amount" in important and row.get("claim_amount", 0) >= 50000:
        signals.append("high claim amount")
    if "past_claims" in important and row.get("past_claims", 0) >= 4:
        signals.append("frequent past claims")
    if "number_of_days_admitted" in important and row.get("number_of_days_admitted", 0) >= 8:
        signals.append("long hospital stay")
    if row.get("hospital_type") in {"Private", "Specialty"}:
        signals.append(f"{str(row.get('hospital_type')).lower()} hospital claim")
    if row.get("treatment_type") in {"Surgery", "Emergency"}:
        signals.append(f"{str(row.get('treatment_type')).lower()} treatment")

    if not signals:
        return "The claim does not show strong fraud-risk signals compared with the model's leading features."

    return "Key drivers for this prediction include " + ", ".join(signals[:4]) + "."
