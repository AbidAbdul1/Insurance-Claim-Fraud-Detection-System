from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    DATA_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    TARGET_COLUMN,
    build_human_explanation,
    load_artifacts,
    load_or_create_dataset,
    predict_claim,
)


APP_DIR = Path(__file__).resolve().parent
BRAND_BLUE = "#174ea6"
INK = "#101828"
MUTED = "#667085"
SUCCESS = "#067647"
WARNING = "#b54708"
DANGER = "#b42318"


st.set_page_config(
    page_title="Insurance Claim Fraud Detection",
    page_icon=":material/health_and_safety:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --brand: #174ea6;
            --ink: #101828;
            --muted: #667085;
            --line: #e4e7ec;
            --surface: #ffffff;
            --soft: #f8fafc;
        }

        .stApp {
            background:
                linear-gradient(180deg, rgba(240, 247, 255, .96) 0%, rgba(255,255,255,1) 380px),
                #ffffff;
            color: var(--ink);
        }

        .main .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }

        section[data-testid="stSidebar"] {
            background: #0f172a;
        }

        section[data-testid="stSidebar"] * {
            color: #f8fafc !important;
        }

        section[data-testid="stSidebar"] [role="radiogroup"] label {
            border-radius: 8px;
            padding: .35rem .55rem;
            margin: .12rem 0;
        }

        section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: rgba(255,255,255,.09);
        }

        .hero {
            border: 1px solid rgba(23, 78, 166, .16);
            border-radius: 8px;
            padding: 1.6rem 1.65rem;
            background:
                linear-gradient(120deg, rgba(23,78,166,.95), rgba(26,115,232,.86)),
                #174ea6;
            color: white;
            box-shadow: 0 18px 42px rgba(16, 24, 40, .12);
            margin-bottom: 1.15rem;
        }

        .hero h1 {
            font-size: clamp(2rem, 4vw, 3.2rem);
            line-height: 1.02;
            margin: 0 0 .65rem 0;
            letter-spacing: 0;
        }

        .hero p {
            max-width: 760px;
            font-size: 1.02rem;
            line-height: 1.6;
            margin: 0;
            color: rgba(255,255,255,.88);
        }

        .section-title {
            font-size: 1.15rem;
            font-weight: 760;
            margin: 1.35rem 0 .5rem 0;
            color: var(--ink);
        }

        .kpi-card {
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem 1.05rem;
            background: rgba(255,255,255,.96);
            box-shadow: 0 8px 22px rgba(16,24,40,.06);
            min-height: 122px;
        }

        .kpi-label {
            color: var(--muted);
            font-size: .79rem;
            font-weight: 680;
            text-transform: uppercase;
            letter-spacing: .04em;
        }

        .kpi-value {
            color: var(--ink);
            font-size: 1.72rem;
            line-height: 1.15;
            font-weight: 790;
            margin-top: .45rem;
        }

        .kpi-help {
            color: var(--muted);
            font-size: .84rem;
            line-height: 1.35;
            margin-top: .35rem;
        }

        .insight-card {
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
            background: white;
            min-height: 120px;
        }

        .insight-card b {
            display: block;
            margin-bottom: .35rem;
            color: var(--ink);
        }

        .insight-card span {
            color: var(--muted);
            line-height: 1.45;
        }

        .risk-pill {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-width: 132px;
            border-radius: 8px;
            padding: .65rem .9rem;
            font-weight: 780;
            border: 1px solid;
        }

        .risk-low {
            color: #067647;
            background: #ecfdf3;
            border-color: #abefc6;
        }

        .risk-medium {
            color: #b54708;
            background: #fffaeb;
            border-color: #fedf89;
        }

        .risk-high {
            color: #b42318;
            background: #fef3f2;
            border-color: #fecdca;
        }

        div[data-testid="stMetric"] {
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: .85rem .95rem;
            background: white;
            box-shadow: 0 8px 22px rgba(16,24,40,.05);
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 8px;
            overflow: hidden;
        }

        .stButton > button,
        .stDownloadButton > button {
            border-radius: 8px;
            border: 1px solid #174ea6;
            background: #174ea6;
            color: white;
            font-weight: 700;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            border-color: #0b3b86;
            background: #0b3b86;
            color: white;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def chart_layout(fig: go.Figure, height: int = 390) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Arial", "color": INK},
        title={"font": {"size": 18, "color": INK}},
        margin={"l": 24, "r": 24, "t": 58, "b": 36},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    fig.update_xaxes(showgrid=True, gridcolor="#edf2f7", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#edf2f7", zeroline=False)
    return fig


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(text: str) -> None:
    st.markdown(f"<div class='section-title'>{text}</div>", unsafe_allow_html=True)


def kpi_card(label: str, value: str, help_text: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def insight_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="insight-card">
            <b>{title}</b>
            <span>{body}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def ensure_model_ready() -> None:
    if MODEL_PATH.exists():
        return
    with st.spinner("Training initial model artifacts. This runs once."):
        subprocess.run([sys.executable, "train.py"], check=True, cwd=APP_DIR)


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return load_or_create_dataset()


@st.cache_resource(show_spinner=False)
def get_artifacts() -> dict:
    ensure_model_ready()
    return load_artifacts()


def render_home(df: pd.DataFrame, artifacts: dict) -> None:
    hero(
        "Insurance Claim Fraud Detection System",
        "A production-style machine learning dashboard for healthcare claim screening, fraud probability scoring, and explainable investigation support.",
    )

    best_model = artifacts["metrics"]["best_model"]
    fraud_rate = artifacts["metrics"]["fraud_rate"] * 100
    best_metrics = artifacts["metrics"]["models"][best_model]

    cols = st.columns(4)
    with cols[0]:
        kpi_card("Claims analyzed", f"{len(df):,}", "Synthetic healthcare insurance records")
    with cols[1]:
        kpi_card("Fraud rate", f"{fraud_rate:.1f}%", "Imbalanced data resembling real claims")
    with cols[2]:
        kpi_card("Best model", best_model, "Selected by recall, ROC-AUC, and F1")
    with cols[3]:
        kpi_card("Recall", f"{best_metrics['recall']:.1%}", "Priority metric for missed fraud reduction")

    section_title("Operational Workflow")
    workflow_cols = st.columns(3)
    with workflow_cols[0]:
        insight_card("Data intelligence", "Missing values, categories, and numeric signals are cleaned through a reusable preprocessing pipeline.")
    with workflow_cols[1]:
        insight_card("Fraud modeling", "SMOTE balances rare fraud cases before Logistic Regression, Random Forest, and boosting models are compared.")
    with workflow_cols[2]:
        insight_card("Decision support", "Each prediction includes probability, risk tier, feature drivers, and downloadable analyst reports.")

    section_title("Latest Claims Snapshot")
    st.dataframe(df.head(12), width="stretch", hide_index=True)


def render_data_overview(df: pd.DataFrame) -> None:
    hero(
        "Data Overview",
        "Explore claim volume, target imbalance, high-value claims, hospital patterns, and treatment-level fraud signals.",
    )

    cols = st.columns(4)
    cols[0].metric("Rows", f"{df.shape[0]:,}")
    cols[1].metric("Columns", df.shape[1])
    cols[2].metric("Fraud Claims", f"{int(df[TARGET_COLUMN].sum()):,}")
    cols[3].metric("Missing Values", f"{int(df.isna().sum().sum()):,}")

    chart_cols = st.columns(2)
    with chart_cols[0]:
        fraud_counts = df[TARGET_COLUMN].map({0: "Legitimate", 1: "Fraud"}).value_counts()
        fig = px.pie(
            values=fraud_counts.values,
            names=fraud_counts.index,
            title="Claim Class Distribution",
            hole=0.58,
            color=fraud_counts.index,
            color_discrete_map={"Legitimate": BRAND_BLUE, "Fraud": DANGER},
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(chart_layout(fig, 390), width="stretch")

    with chart_cols[1]:
        fig = px.histogram(
            df,
            x="claim_amount",
            color=df[TARGET_COLUMN].map({0: "Legitimate", 1: "Fraud"}),
            nbins=45,
            title="Claim Amount Distribution",
            labels={"x": "Claim Amount", "color": "Class"},
            color_discrete_map={"Legitimate": BRAND_BLUE, "Fraud": DANGER},
        )
        st.plotly_chart(chart_layout(fig, 390), width="stretch")

    section_title("Fraud Rate by Treatment and Hospital")
    grouped = (
        df.groupby(["treatment_type", "hospital_type"])[TARGET_COLUMN]
        .mean()
        .reset_index(name="fraud_rate")
    )
    fig = px.bar(
        grouped,
        x="treatment_type",
        y="fraud_rate",
        color="hospital_type",
        barmode="group",
        title="Segmented Fraud Rate",
        labels={"fraud_rate": "Fraud Rate", "treatment_type": "Treatment Type"},
        color_discrete_sequence=["#174ea6", "#12b76a", "#f79009", "#7a5af8"],
    )
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(chart_layout(fig, 430), width="stretch")

    section_title("Claim Records")
    st.dataframe(df, width="stretch", height=380, hide_index=True)


def render_model_performance(artifacts: dict) -> None:
    hero(
        "Model Performance",
        "Compare candidate models across recall, precision, F1-score, ROC-AUC, and confusion-matrix behavior.",
    )

    metrics = artifacts["metrics"]["models"]
    best_model = artifacts["metrics"]["best_model"]

    metrics_df = pd.DataFrame(
        [
            {
                "Model": model_name,
                "Accuracy": values["accuracy"],
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1-score": values["f1_score"],
                "ROC-AUC": values["roc_auc"],
            }
            for model_name, values in metrics.items()
        ]
    )

    st.dataframe(
        metrics_df.style.format(
            {
                "Accuracy": "{:.3f}",
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "F1-score": "{:.3f}",
                "ROC-AUC": "{:.3f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    chart_cols = st.columns(2)
    with chart_cols[0]:
        fig = px.bar(
            metrics_df.melt(id_vars="Model", var_name="Metric", value_name="Score"),
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Model Comparison",
            color_discrete_sequence=["#174ea6", "#12b76a", "#f79009", "#7a5af8", "#d92d20"],
        )
        st.plotly_chart(chart_layout(fig, 430), width="stretch")

    with chart_cols[1]:
        cm = np.array(metrics[best_model]["confusion_matrix"])
        fig = px.imshow(
            cm,
            text_auto=True,
            labels={"x": "Predicted", "y": "Actual", "color": "Claims"},
            x=["Legitimate", "Fraud"],
            y=["Legitimate", "Fraud"],
            color_continuous_scale=[[0, "#eff6ff"], [1, BRAND_BLUE]],
            title=f"Confusion Matrix: {best_model}",
        )
        st.plotly_chart(chart_layout(fig, 430), width="stretch")

    section_title("ROC Curves")
    fig = go.Figure()
    for model_name, values in metrics.items():
        curve = values["roc_curve"]
        fig.add_trace(
            go.Scatter(
                x=curve["fpr"],
                y=curve["tpr"],
                mode="lines",
                name=f"{model_name} AUC={values['roc_auc']:.3f}",
                line={"width": 3},
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Baseline",
            line={"dash": "dash", "color": MUTED},
        )
    )
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    st.plotly_chart(chart_layout(fig, 440), width="stretch")


def single_claim_form() -> pd.DataFrame:
    with st.form("claim_form"):
        cols = st.columns(2)
        age = cols[0].number_input("Age", min_value=18, max_value=95, value=45)
        gender = cols[1].selectbox("Gender", ["Male", "Female", "Other"])
        claim_amount = cols[0].number_input(
            "Claim Amount",
            min_value=500.0,
            max_value=250000.0,
            value=32000.0,
            step=500.0,
        )
        hospital_type = cols[1].selectbox("Hospital Type", ["Government", "Private", "Clinic", "Specialty"])
        treatment_type = cols[0].selectbox(
            "Treatment Type",
            ["Emergency", "Surgery", "Diagnostic", "Therapy", "Medication"],
        )
        days = cols[1].number_input("Number of Days Admitted", min_value=0, max_value=60, value=4)
        past_claims = cols[0].number_input("Past Claims", min_value=0, max_value=20, value=1)
        chronic_disease = cols[1].selectbox("Chronic Disease", ["No", "Yes"])
        submitted = st.form_submit_button("Predict Fraud Risk", width="stretch")

    if not submitted:
        return pd.DataFrame()

    return pd.DataFrame(
        [
            {
                "age": age,
                "gender": gender,
                "claim_amount": claim_amount,
                "hospital_type": hospital_type,
                "treatment_type": treatment_type,
                "number_of_days_admitted": days,
                "past_claims": past_claims,
                "chronic_disease": chronic_disease,
            }
        ]
    )


def render_prediction(artifacts: dict) -> None:
    hero(
        "Fraud Prediction",
        "Score a single claim, review the predicted fraud likelihood, and export an analyst-ready report.",
    )

    claim = single_claim_form()
    if claim.empty:
        section_title("Risk Scoring Preview")
        insight_card("Ready for scoring", "Enter claim details above and submit the form to generate a fraud likelihood score.")
        return

    result = predict_claim(artifacts["model"], claim)
    probability = float(result.loc[0, "fraud_probability"])
    category = result.loc[0, "risk_category"]
    css_class = {
        "Low Risk": "risk-low",
        "Medium Risk": "risk-medium",
        "High Risk": "risk-high",
    }[category]

    cols = st.columns(3)
    cols[0].metric("Fraud Probability", f"{probability:.1%}")
    cols[1].metric("Prediction", "Fraud" if result.loc[0, "fraud_prediction"] == 1 else "Legitimate")
    cols[2].markdown(f"<div class='risk-pill {css_class}'>{category}</div>", unsafe_allow_html=True)

    st.progress(min(max(probability, 0.0), 1.0))
    section_title("Prediction Explanation")
    insight_card("Primary decision drivers", build_human_explanation(result.loc[0], artifacts["feature_importance"]))

    st.dataframe(result, width="stretch", hide_index=True)
    csv = result.to_csv(index=False).encode("utf-8")
    st.download_button("Download Prediction Report", csv, "single_claim_prediction.csv", "text/csv")


def render_batch_prediction(artifacts: dict) -> None:
    hero(
        "Batch Prediction",
        "Upload a claim file, score every row, and download a consolidated fraud-risk report.",
    )
    st.code(", ".join(FEATURE_COLUMNS), language="text")

    uploaded = st.file_uploader("Upload claims CSV", type=["csv"])
    if uploaded is None:
        insight_card("Expected upload schema", "Use the feature list above. Extra columns are allowed, but the required feature columns must be present.")
        return

    batch = pd.read_csv(uploaded)
    missing = [column for column in FEATURE_COLUMNS if column not in batch.columns]
    if missing:
        st.error(f"Missing required columns: {', '.join(missing)}")
        return

    result = predict_claim(artifacts["model"], batch[FEATURE_COLUMNS])
    st.success(f"Scored {len(result):,} claims.")
    st.dataframe(result, width="stretch", height=420, hide_index=True)

    csv = result.to_csv(index=False).encode("utf-8")
    st.download_button("Download Batch Report", csv, "batch_fraud_predictions.csv", "text/csv")


def render_explainability(artifacts: dict) -> None:
    hero(
        "Explainability",
        "Inspect global feature importance and local claim-level risk drivers for transparent fraud screening.",
    )

    importance = artifacts["feature_importance"].head(15)
    fig = px.bar(
        importance.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        title="Top Feature Importance",
        labels={"importance": "Importance", "feature": "Feature"},
        color="importance",
        color_continuous_scale=[[0, "#dbeafe"], [1, BRAND_BLUE]],
    )
    st.plotly_chart(chart_layout(fig, 500), width="stretch")

    section_title("Explain a Sample Claim")
    df = get_dataset()
    selected_index = st.slider("Claim row", 0, len(df) - 1, 0)
    claim = df.loc[[selected_index], FEATURE_COLUMNS]
    result = predict_claim(artifacts["model"], claim)
    st.dataframe(result, width="stretch", hide_index=True)
    insight_card("Local explanation", build_human_explanation(result.iloc[0], artifacts["feature_importance"]))

    explainer_bundle = artifacts.get("explainer")
    if isinstance(explainer_bundle, dict):
        try:
            transformed = artifacts["model"].named_steps["preprocessor"].transform(claim)
            shap_values = explainer_bundle["explainer"](transformed)
            values = np.abs(shap_values.values[0])
            shap_df = (
                pd.DataFrame(
                    {
                        "feature": [
                            name.replace("num__", "").replace("cat__", "").replace("_", " ")
                            for name in explainer_bundle["feature_names"]
                        ],
                        "impact": values,
                    }
                )
                .sort_values("impact", ascending=False)
                .head(10)
            )
            fig = px.bar(
                shap_df.sort_values("impact"),
                x="impact",
                y="feature",
                orientation="h",
                title="Local SHAP Impact",
                color="impact",
                color_continuous_scale=[[0, "#dbeafe"], [1, BRAND_BLUE]],
            )
            st.plotly_chart(chart_layout(fig, 430), width="stretch")
        except Exception as exc:
            st.warning(f"SHAP visualization is unavailable in this runtime: {exc}")
    else:
        st.info("Global feature importance is available. Install SHAP to enable local SHAP plots.")


def main() -> None:
    inject_css()
    with st.spinner("Loading fraud detection workspace..."):
        df = get_dataset()
        artifacts = get_artifacts()

    st.sidebar.markdown("## FraudOps AI")
    st.sidebar.caption("Healthcare insurance claim risk console")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Home",
            "Data Overview",
            "Model Performance",
            "Fraud Prediction",
            "Batch Prediction",
            "Explainability",
        ],
    )
    st.sidebar.divider()
    st.sidebar.caption(f"Dataset: {DATA_PATH.name}")
    st.sidebar.caption(f"Best model: {artifacts['metrics']['best_model']}")

    if page == "Home":
        render_home(df, artifacts)
    elif page == "Data Overview":
        render_data_overview(df)
    elif page == "Model Performance":
        render_model_performance(artifacts)
    elif page == "Fraud Prediction":
        render_prediction(artifacts)
    elif page == "Batch Prediction":
        render_batch_prediction(artifacts)
    elif page == "Explainability":
        render_explainability(artifacts)


if __name__ == "__main__":
    main()
