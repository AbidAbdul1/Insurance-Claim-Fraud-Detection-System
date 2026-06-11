from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import (
    CATEGORICAL_FEATURES,
    EXPLAINER_PATH,
    FEATURE_COLUMNS,
    FEATURE_IMPORTANCE_PATH,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    evaluate_classifier,
    load_or_create_dataset,
)

warnings.filterwarnings("ignore", category=UserWarning)


def get_xgboost_classifier(random_state: int = 42):
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=350,
            max_depth=4,
            learning_rate=0.045,
            subsample=0.88,
            colsample_bytree=0.86,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    except Exception:
        return GradientBoostingClassifier(random_state=random_state)


def build_preprocessor() -> ColumnTransformer:
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def make_model_pipeline(classifier) -> ImbPipeline:
    return ImbPipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("smote", SMOTE(random_state=42)),
            ("classifier", classifier),
        ]
    )


def get_feature_names(pipeline: ImbPipeline) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    return preprocessor.get_feature_names_out().tolist()


def extract_feature_importance(pipeline: ImbPipeline) -> pd.DataFrame:
    classifier = pipeline.named_steps["classifier"]
    feature_names = get_feature_names(pipeline)

    if hasattr(classifier, "feature_importances_"):
        importance = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        importance = np.abs(classifier.coef_[0])
    else:
        importance = np.zeros(len(feature_names))

    cleaned_names = [
        name.replace("num__", "").replace("cat__", "").replace("_", " ")
        for name in feature_names
    ]
    return (
        pd.DataFrame({"feature": cleaned_names, "importance": importance})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def save_shap_explainer(best_pipeline: ImbPipeline, x_train: pd.DataFrame) -> None:
    try:
        import shap

        transformed = best_pipeline.named_steps["preprocessor"].transform(x_train)
        background = shap.sample(transformed, min(250, transformed.shape[0]), random_state=42)
        explainer = shap.Explainer(best_pipeline.named_steps["classifier"], background)
        joblib.dump(
            {
                "explainer": explainer,
                "feature_names": get_feature_names(best_pipeline),
            },
            EXPLAINER_PATH,
        )
    except Exception as exc:
        if EXPLAINER_PATH.exists():
            EXPLAINER_PATH.unlink()
        EXPLAINER_PATH.with_suffix(".txt").write_text(
            f"SHAP explainer could not be serialized in this environment: {exc}",
            encoding="utf-8",
        )


def train() -> None:
    df = load_or_create_dataset(force_regenerate=True)
    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.22,
        random_state=42,
        stratify=y,
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1200, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=280,
            max_depth=11,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": get_xgboost_classifier(),
    }

    trained_models = {}
    metrics = {}

    for name, classifier in models.items():
        pipeline = make_model_pipeline(classifier)
        pipeline.fit(x_train, y_train)
        trained_models[name] = pipeline
        metrics[name] = evaluate_classifier(pipeline, x_test, y_test)
        print(
            f"{name}: "
            f"recall={metrics[name]['recall']:.3f}, "
            f"f1={metrics[name]['f1_score']:.3f}, "
            f"roc_auc={metrics[name]['roc_auc']:.3f}"
        )

    best_model_name = max(
        metrics,
        key=lambda name: (metrics[name]["recall"], metrics[name]["roc_auc"], metrics[name]["f1_score"]),
    )
    best_pipeline = trained_models[best_model_name]

    feature_importance = extract_feature_importance(best_pipeline)
    feature_importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    artifact = {
        "model": best_pipeline,
        "best_model_name": best_model_name,
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
    }
    joblib.dump(artifact, MODEL_PATH)

    metrics_payload = {
        "best_model": best_model_name,
        "fraud_rate": float(y.mean()),
        "test_size": int(len(y_test)),
        "models": metrics,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    save_shap_explainer(best_pipeline, x_train)

    print(f"\nBest model: {best_model_name}")
    print(f"Artifacts saved to: {MODEL_PATH.parent}")


if __name__ == "__main__":
    train()
