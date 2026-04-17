import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = os.path.join("datasets", "kyc_openstack_with_iforest.csv")
OUT_CSV = os.path.join("report_assets", "tables", "table_6_if_vs_rf_ml_comparison.csv")
OUT_MD = os.path.join("report_assets", "tables", "table_6_if_vs_rf_ml_comparison.md")


@dataclass
class ModelMetrics:
    model: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc_roc: float


def _build_features(df: pd.DataFrame):
    target_col = "Label"
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)

    # Keep this comparison independent from precomputed IF labels/scores.
    drop_cols = ["Label", "anomaly", "anomaly_label", "IF_Anomaly_Score"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )
    return X, y, preprocessor


def evaluate_models() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    X, y, preprocessor = _build_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    Xt_train = preprocessor.fit_transform(X_train)
    Xt_test = preprocessor.transform(X_test)

    # Isolation Forest (unsupervised fit, threshold tuned on train labels for fair metric extraction).
    if_model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )
    if_model.fit(Xt_train)

    train_if_score = -if_model.score_samples(Xt_train)
    test_if_score = -if_model.score_samples(Xt_test)

    thresholds = np.linspace(float(train_if_score.min()), float(train_if_score.max()), 200)
    best_threshold = float(thresholds[0])
    best_f1 = -1.0
    for threshold in thresholds:
        train_pred = (train_if_score > threshold).astype(int)
        score = f1_score(y_train, train_pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    if_pred = (test_if_score > best_threshold).astype(int)
    if_norm_score = (test_if_score - test_if_score.min()) / max(
        float(test_if_score.max() - test_if_score.min()), 1e-9
    )

    if_metrics = ModelMetrics(
        model="Isolation Forest",
        accuracy=float(accuracy_score(y_test, if_pred)),
        precision=float(precision_score(y_test, if_pred, zero_division=0)),
        recall=float(recall_score(y_test, if_pred, zero_division=0)),
        f1=float(f1_score(y_test, if_pred, zero_division=0)),
        auc_roc=float(roc_auc_score(y_test, if_norm_score)),
    )

    # Random Forest (supervised classifier on same train/test split and features).
    rf_model = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    rf_model.fit(Xt_train, y_train)

    rf_pred = rf_model.predict(Xt_test)
    rf_prob = rf_model.predict_proba(Xt_test)[:, 1]

    rf_metrics = ModelMetrics(
        model="Random Forest",
        accuracy=float(accuracy_score(y_test, rf_pred)),
        precision=float(precision_score(y_test, rf_pred, zero_division=0)),
        recall=float(recall_score(y_test, rf_pred, zero_division=0)),
        f1=float(f1_score(y_test, rf_pred, zero_division=0)),
        auc_roc=float(roc_auc_score(y_test, rf_prob)),
    )

    rows = []
    for m in (if_metrics, rf_metrics):
        rows.append(
            {
                "Model": m.model,
                "Accuracy": round(m.accuracy, 6),
                "Precision": round(m.precision, 6),
                "Recall": round(m.recall, 6),
                "F1": round(m.f1, 6),
                "AUC_ROC": round(m.auc_roc, 6),
            }
        )

    out_df = pd.DataFrame(rows)
    return out_df


def write_outputs(result_df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    result_df.to_csv(OUT_CSV, index=False)

    cols = ["Model", "Accuracy", "Precision", "Recall", "F1", "AUC_ROC"]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in result_df[cols].iterrows():
        rows.append("| " + " | ".join(str(row[c]) for c in cols) + " |")

    md_lines = [
        "# Isolation Forest vs Random Forest (ML-Only Comparison)",
        "",
        "Dataset: datasets/kyc_openstack_with_iforest.csv",
        "Target: Label",
        "Split: 70/30 stratified, random_state=42",
        "",
        header,
        sep,
        *rows,
        "",
        "Notes:",
        "- Isolation Forest is fitted unsupervised; threshold is tuned on train split for metric extraction.",
        "- Random Forest is supervised on the same features and split.",
        "- This file is standalone and does not modify the current pipeline.",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(md_lines))


if __name__ == "__main__":
    df_result = evaluate_models()
    write_outputs(df_result)
    print(f"Saved: {OUT_CSV}")
    print(f"Saved: {OUT_MD}")
    print(df_result.to_string(index=False))
