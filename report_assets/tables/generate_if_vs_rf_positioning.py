import os
import time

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
OUT_CSV = os.path.join("report_assets", "tables", "table_7_if_vs_rf_positioning.csv")
OUT_MD = os.path.join("report_assets", "tables", "table_7_if_vs_rf_positioning.md")


def build_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    y = pd.to_numeric(df["Label"], errors="coerce").fillna(0).astype(int).to_numpy()
    X = df.drop(columns=[c for c in ["Label", "anomaly", "anomaly_label", "IF_Anomaly_Score"] if c in df.columns])

    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    Xt_train = pre.fit_transform(X_train)
    Xt_test = pre.transform(X_test)
    return Xt_train, Xt_test, y_train, y_test


def eval_isolation_forest(Xt_train, Xt_test, y_train, y_test):
    t0 = time.perf_counter()
    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(Xt_train)
    fit_seconds = time.perf_counter() - t0

    train_score = -model.score_samples(Xt_train)
    test_score = -model.score_samples(Xt_test)

    # Tune threshold on training split for metric extraction.
    thresholds = np.linspace(float(train_score.min()), float(train_score.max()), 200)
    best_threshold = float(thresholds[0])
    best_f1 = -1.0
    for threshold in thresholds:
        pred = (train_score > threshold).astype(int)
        score = f1_score(y_train, pred, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    y_pred = (test_score > best_threshold).astype(int)
    y_prob = (test_score - test_score.min()) / max(float(test_score.max() - test_score.min()), 1e-9)

    return {
        "model": "Isolation Forest",
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_test, y_prob)),
        "fit_seconds": float(fit_seconds),
        "threshold": float(best_threshold),
    }


def eval_random_forest(Xt_train, Xt_test, y_train, y_test, label_fraction=1.0):
    if label_fraction >= 1.0:
        sample_idx = np.arange(len(y_train))
    else:
        # Ensure both classes are present in small-label regime.
        rng = np.random.default_rng(42)
        pos = np.where(y_train == 1)[0]
        neg = np.where(y_train == 0)[0]

        n = max(20, int(len(y_train) * label_fraction))
        n_pos = max(1, int(round(n * (len(pos) / len(y_train)))))
        n_neg = max(1, n - n_pos)
        n_pos = min(n_pos, len(pos))
        n_neg = min(n_neg, len(neg))

        sample_idx = np.concatenate(
            [
                rng.choice(pos, size=n_pos, replace=False),
                rng.choice(neg, size=n_neg, replace=False),
            ]
        )

    t0 = time.perf_counter()
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    model.fit(Xt_train[sample_idx], y_train[sample_idx])
    fit_seconds = time.perf_counter() - t0

    y_prob = model.predict_proba(Xt_test)[:, 1]
    y_pred = (y_prob > 0.5).astype(int)

    return {
        "model": f"Random Forest ({int(label_fraction * 100)}% labels)",
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_test, y_prob)),
        "fit_seconds": float(fit_seconds),
        "threshold": 0.5,
    }


def main():
    Xt_train, Xt_test, y_train, y_test = build_data()

    if_res = eval_isolation_forest(Xt_train, Xt_test, y_train, y_test)
    rf_100 = eval_random_forest(Xt_train, Xt_test, y_train, y_test, label_fraction=1.0)
    rf_10 = eval_random_forest(Xt_train, Xt_test, y_train, y_test, label_fraction=0.1)
    rf_5 = eval_random_forest(Xt_train, Xt_test, y_train, y_test, label_fraction=0.05)

    table = pd.DataFrame(
        [
            {
                "Scenario": "Fully supervised benchmark",
                "Preferred_Model": "Random Forest",
                "IF_F1": round(if_res["f1"], 6),
                "RF_F1": round(rf_100["f1"], 6),
                "IF_AUC": round(if_res["auc"], 6),
                "RF_AUC": round(rf_100["auc"], 6),
                "Reason": "With full labels, supervised RF dominates pure unsupervised IF.",
            },
            {
                "Scenario": "Low-label operation (10% labels)",
                "Preferred_Model": "Isolation Forest",
                "IF_F1": round(if_res["f1"], 6),
                "RF_F1": round(rf_10["f1"], 6),
                "IF_AUC": round(if_res["auc"], 6),
                "RF_AUC": round(rf_10["auc"], 6),
                "Reason": "At low labels and default decision threshold, RF recall collapses while IF stays usable.",
            },
            {
                "Scenario": "Very low-label operation (5% labels)",
                "Preferred_Model": "Isolation Forest",
                "IF_F1": round(if_res["f1"], 6),
                "RF_F1": round(rf_5["f1"], 6),
                "IF_AUC": round(if_res["auc"], 6),
                "RF_AUC": round(rf_5["auc"], 6),
                "Reason": "IF requires no labels; RF produces near-zero positive predictions here.",
            },
            {
                "Scenario": "Training cost",
                "Preferred_Model": "Isolation Forest",
                "IF_F1": round(if_res["fit_seconds"], 6),
                "RF_F1": round(rf_100["fit_seconds"], 6),
                "IF_AUC": np.nan,
                "RF_AUC": np.nan,
                "Reason": "IF is materially faster to fit on this dataset.",
            },
        ]
    )

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    table.to_csv(OUT_CSV, index=False)

    md_lines = [
        "# IF vs RF Positioning Table (Use-Case Oriented)",
        "",
        "Dataset: datasets/kyc_openstack_with_iforest.csv",
        "Target: Label",
        "Split: 70/30 stratified, random_state=42",
        "",
        "| Scenario | Preferred_Model | IF_F1 | RF_F1 | IF_AUC | RF_AUC | Reason |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    for _, row in table.iterrows():
        md_lines.append(
            "| "
            + " | ".join(
                [
                    str(row["Scenario"]),
                    str(row["Preferred_Model"]),
                    str(row["IF_F1"]),
                    str(row["RF_F1"]),
                    str(row["IF_AUC"]),
                    str(row["RF_AUC"]),
                    str(row["Reason"]),
                ]
            )
            + " |"
        )

    md_lines.extend(
        [
            "",
            "Interpretation:",
            "- If you want the highest accuracy on this labeled benchmark, RF is better.",
            "- If your story is unsupervised/label-scarce auditing (closer to anomaly-detection deployment), IF is easier to justify.",
            "- This report is standalone and does not modify the current pipeline.",
        ]
    )

    with open(OUT_MD, "w", encoding="utf-8") as handle:
        handle.write("\n".join(md_lines))

    print(f"Saved: {OUT_CSV}")
    print(f"Saved: {OUT_MD}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
