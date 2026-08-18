"""
Streamlit app — Student Dropout & Academic Success prediction.

Lets a user upload the test CSV, pick one of 5 trained classification
models, and see predictions plus evaluation metrics / confusion matrix
computed on the uploaded data.
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
TARGET_COL = "Target"

st.set_page_config(page_title="Student Dropout Predictor", layout="wide")


@st.cache_resource
def load_artifacts():
    with open(MODEL_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)
    label_encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")
    model_files = {
        "Logistic Regression": "logistic_regression.joblib",
        "Decision Tree": "decision_tree.joblib",
        "kNN": "knn.joblib",
        "Naive Bayes": "naive_bayes.joblib",
        "Random Forest (Ensemble)": "random_forest.joblib",
    }
    models = {name: joblib.load(MODEL_DIR / fname) for name, fname in model_files.items()}
    comparison = pd.read_csv(MODEL_DIR / "metrics_comparison.csv", index_col="Model")
    return feature_cols, label_encoder, models, comparison


feature_cols, label_encoder, models, comparison_df = load_artifacts()

st.title("🎓 Student Dropout & Academic Success — Model Demo")
st.caption(
    "Dataset: UCI ML Repository — *Predict Students' Dropout and Academic Success* "
    "(36 features, 4424 students, 3-class target: Dropout / Enrolled / Graduate)."
)

with st.expander("📊 Model comparison on the official held-out test set", expanded=True):
    st.dataframe(comparison_df.style.highlight_max(axis=0, color="#c6f6d5"), width="stretch")

st.divider()

# ---- Sidebar: data upload + model selection ---------------------------------
st.sidebar.header("1. Upload test data")
uploaded_file = st.sidebar.file_uploader(
    "Upload a CSV (same columns as test_data.csv)", type=["csv"]
)

default_path = ROOT / "test_data.csv"
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.sidebar.success(f"Loaded uploaded file: {data.shape[0]} rows")
elif default_path.exists():
    data = pd.read_csv(default_path)
    st.sidebar.info(f"Using bundled test_data.csv ({data.shape[0]} rows)")
else:
    st.sidebar.warning("Please upload a CSV to continue.")
    st.stop()

st.sidebar.header("2. Choose a model")
model_name = st.sidebar.selectbox("Classification model", list(models.keys()))
model = models[model_name]

# ---- Main panel ---------------------------------------------------------------
st.subheader("Uploaded data preview")
st.dataframe(data.head(10), width="stretch")

missing_cols = [c for c in feature_cols if c not in data.columns]
if missing_cols:
    st.error(f"Uploaded CSV is missing required feature columns: {missing_cols}")
    st.stop()

X = data[feature_cols]
has_target = TARGET_COL in data.columns

y_pred_enc = model.predict(X)
y_proba = model.predict_proba(X)
y_pred_label = label_encoder.inverse_transform(y_pred_enc)

st.subheader(f"Predictions — {model_name}")
result_df = data.copy()
result_df["Predicted_" + TARGET_COL] = y_pred_label
st.dataframe(result_df.head(20), width="stretch")
st.download_button(
    "Download predictions as CSV",
    result_df.to_csv(index=False).encode("utf-8"),
    file_name="predictions.csv",
    mime="text/csv",
)

if has_target:
    y_true_enc = label_encoder.transform(data[TARGET_COL])

    st.subheader("Evaluation metrics on this data")
    acc = accuracy_score(y_true_enc, y_pred_enc)
    auc = roc_auc_score(y_true_enc, y_proba, multi_class="ovr", average="weighted")
    prec = precision_score(y_true_enc, y_pred_enc, average="weighted", zero_division=0)
    rec = recall_score(y_true_enc, y_pred_enc, average="weighted", zero_division=0)
    f1 = f1_score(y_true_enc, y_pred_enc, average="weighted", zero_division=0)
    mcc = matthews_corrcoef(y_true_enc, y_pred_enc)

    metric_cols = st.columns(6)
    for col, (label, value) in zip(
        metric_cols,
        [
            ("Accuracy", acc),
            ("AUC", auc),
            ("Precision", prec),
            ("Recall", rec),
            ("F1 Score", f1),
            ("MCC", mcc),
        ],
    ):
        col.metric(label, f"{value:.3f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion Matrix**")
        cm = confusion_matrix(y_true_enc, y_pred_enc)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay(cm, display_labels=label_encoder.classes_).plot(
            ax=ax, cmap="Blues", colorbar=False
        )
        plt.xticks(rotation=30, ha="right")
        st.pyplot(fig)

    with right:
        st.markdown("**Classification Report**")
        report = classification_report(
            y_true_enc, y_pred_enc, target_names=label_encoder.classes_, zero_division=0
        )
        st.code(report)
else:
    st.info(
        f"Uploaded CSV has no '{TARGET_COL}' column, so only predictions are shown "
        "(metrics/confusion matrix require ground-truth labels)."
    )

st.divider()
st.caption("BITS Pilani WILP — M.Tech (AIML/DSE) — Machine Learning Assignment 2")
