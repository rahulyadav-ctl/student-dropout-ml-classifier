"""
Train 5 classification models on the UCI "Predict Students' Dropout and
Academic Success" dataset and export everything the Streamlit app needs:
  - one fitted pipeline per model (model/<key>.joblib)
  - the label encoder for the 3-class target (model/label_encoder.joblib)
  - the ordered list of feature columns (model/feature_columns.json)
  - a metrics comparison table (model/metrics_comparison.csv)
  - the held-out test split written to test_data.csv at the repo root
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT / "data" / "student_dropout_raw.csv"
MODEL_DIR = ROOT / "model"
TEST_DATA_PATH = ROOT / "test_data.csv"
RANDOM_STATE = 42

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
    "kNN": KNeighborsClassifier(n_neighbors=11),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
    ),
}


def load_data():
    df = pd.read_csv(RAW_DATA_PATH, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


def main():
    MODEL_DIR.mkdir(exist_ok=True)

    df = load_data()
    target_col = "Target"
    feature_cols = [c for c in df.columns if c != target_col]

    X = df[feature_cols]
    y_raw = df[target_col]

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test, y_raw_train, y_raw_test = train_test_split(
        X, y, y_raw, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Write the held-out test split (raw feature values + original text label)
    # to the repo root — this is the file that gets uploaded to the Streamlit app.
    test_df = X_test.copy()
    test_df[target_col] = y_raw_test.values
    test_df.to_csv(TEST_DATA_PATH, index=False)

    results = []
    for name, estimator in MODELS.items():
        key = name.lower().replace(" ", "_")
        pipeline = Pipeline([("scaler", StandardScaler()), ("clf", estimator)])
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "AUC": roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted"),
            "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "F1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "MCC": matthews_corrcoef(y_test, y_pred),
        }
        results.append(metrics)

        joblib.dump(pipeline, MODEL_DIR / f"{key}.joblib")
        print(f"[trained] {name:<22} acc={metrics['Accuracy']:.4f}  f1={metrics['F1']:.4f}")

    joblib.dump(label_encoder, MODEL_DIR / "label_encoder.joblib")
    with open(MODEL_DIR / "feature_columns.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    metrics_df = pd.DataFrame(results).set_index("Model").round(4)
    metrics_df.to_csv(MODEL_DIR / "metrics_comparison.csv")

    print("\n=== Comparison Table ===")
    print(metrics_df.to_string())


if __name__ == "__main__":
    main()
