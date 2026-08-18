# Student Dropout & Academic Success — Classification Models with Streamlit

**BITS Pilani WILP — M.Tech (AIML/DSE) — Machine Learning, Assignment 2**

- **GitHub Repository:** https://github.com/rahulyadav-ctl/student-dropout-ml-classifier
- **Live Streamlit App:** `<PASTE_YOUR_STREAMLIT_APP_URL_HERE>` (see deployment steps below)

---

## a. Problem Statement

Higher-education institutions want to identify, as early as possible, students who
are at risk of dropping out so that timely academic support can be offered. This
project frames that need as a **3-class classification problem**: given a student's
demographic, socio-economic and academic-performance data (captured at
enrollment and after the first two semesters), predict whether the student's final
outcome will be **Dropout**, **Enrolled**, or **Graduate**.

Six classification models (Logistic Regression, Decision Tree, kNN, Naive Bayes,
and Random Forest as an ensemble) are trained on the same dataset, evaluated with
a common set of metrics, and served through an interactive Streamlit app so the
models can be inspected and compared on held-out test data.

## b. Dataset Description

- **Source:** UCI Machine Learning Repository — [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
- **Instances:** 4,424 students
- **Features:** 36 (demographic, socio-economic, and academic features such as
  marital status, admission grade, scholarship status, curricular units
  enrolled/approved/graded per semester, unemployment rate, inflation rate, GDP, etc.)
- **Target variable:** `Target` — categorical with 3 classes: `Dropout`, `Enrolled`, `Graduate`
- **Split used:** 80% train / 20% stratified test. The held-out 20% (885 rows) is
  saved as [`test_data.csv`](test_data.csv) and is what the Streamlit app expects
  to be uploaded for evaluation.

## c. GitHub Repository Link

https://github.com/rahulyadav-ctl/student-dropout-ml-classifier

Repository contents:
```
project-folder/
│-- app.py                  # Streamlit app
│-- requirements.txt
│-- README.md
│-- test_data.csv           # held-out test split (features + Target)
│-- data/
│   └── student_dropout_raw.csv   # full raw dataset used for training
│-- model/
│   ├── train_models.py     # trains all 5 models + computes metrics
│   ├── *.joblib             # saved fitted pipelines (one per model)
│   ├── label_encoder.joblib
│   ├── feature_columns.json
│   └── metrics_comparison.csv
```

## d. Models Used

All 5 models were trained on an identical 80/20 stratified train/test split of the
same dataset, each wrapped in a `StandardScaler → Classifier` pipeline. Metrics
below are computed on the 20% held-out test set (see `model/train_models.py`).

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7684 | 0.8961 | 0.7500 | 0.7684 | 0.7531 | 0.6150 |
| Decision Tree | 0.7277 | 0.8339 | 0.7261 | 0.7277 | 0.7242 | 0.5527 |
| kNN | 0.6949 | 0.8293 | 0.6672 | 0.6949 | 0.6679 | 0.4866 |
| Naive Bayes | 0.6588 | 0.8118 | 0.6334 | 0.6588 | 0.6417 | 0.4279 |
| Random Forest (Ensemble) | 0.7718 | 0.9068 | 0.7588 | 0.7718 | 0.7566 | 0.6210 |

*(Precision/Recall/F1 use weighted averaging since this is a 3-class problem;
AUC is one-vs-rest, weighted.)*

### Observations on model performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Strong, well-balanced baseline (76.8% accuracy, 0.896 AUC). A linear decision boundary works reasonably well because several features (curricular units approved/graded per semester) are close to linearly separable with respect to the target. |
| Decision Tree | Noticeably lower AUC (0.834) than the linear/ensemble models despite decent accuracy — a single tree overfits noisy features and is less confident/well-calibrated on the `Enrolled` class, which is the hardest of the three to separate. |
| kNN | Weakest precision/recall/F1 among the non-Bayes models. Performance is sensitive to the mix of scaled numeric and count-like features (e.g. "curricular units enrolled"), and distance in 36-D space is less informative — a classic curse-of-dimensionality symptom. |
| Naive Bayes | Lowest scores overall. The conditional-independence assumption is a poor fit here since many features are correlated (e.g. units enrolled/approved/graded within a semester), which violates Naive Bayes' core assumption and hurts its predictions the most. |
| Random Forest (Ensemble) | Best model on every metric (77.2% accuracy, 0.907 AUC, 0.621 MCC). Averaging many decision trees reduces the overfitting seen in the single Decision Tree while still capturing non-linear feature interactions, giving the most robust and best-calibrated predictions. |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)** — highest score on all six metrics, making it the most reliable choice for this dataset. |

## How to Run Locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python model/train_models.py   # regenerates model/*.joblib and test_data.csv
streamlit run app.py
```

## Streamlit App Features

1. **Dataset upload (CSV)** — upload `test_data.csv` (or any CSV with the same
   36 feature columns, optionally including the `Target` column).
2. **Model selection dropdown** — choose among the 5 trained models.
3. **Evaluation metrics display** — Accuracy, AUC, Precision, Recall, F1, MCC
   computed live on the uploaded data (when a `Target` column is present).
4. **Confusion matrix & classification report** — rendered per selected model.
5. A static **model-comparison table** (trained on the official test split) is
   always visible at the top of the app.
