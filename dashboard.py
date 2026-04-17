import hashlib
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from audit_pipeline.uansa_engine import (
    compute_dynamic_thresholds,
    evaluate_rules,
    generate_audit_results,
    load_data,
    simulate_what_if,
)
from blockchain.merkle_tree import build_merkle_tree, get_merkle_root, get_proof, verify_proof


st.set_page_config(page_title="UANSA Cloud Audit", layout="wide")
st.title("UANSA — Uncertainty-Aware Neuro-Symbolic Cloud Auditing")

RAW_PATH = os.path.join("datasets", "kyc_openstack_with_anomaly_scores.csv")
RESULTS_PATH = os.path.join("datasets", "audit_results.csv")
IFOREST_PATH = os.path.join("datasets", "kyc_openstack_with_iforest.csv")
ROOT_PATH = os.path.join("datasets", "merkle_root.txt")
PROOFS_PATH = os.path.join("datasets", "merkle_proofs.json")
COMPARISON_PATH = os.path.join("report_assets", "tables", "table_5_ml_vs_neuro_symbolic_comparison.csv")
SUMMARY_METRICS_PATH = os.path.join("report_assets", "tables", "summary_metrics.json")


@st.cache_data(show_spinner=False)
def load_or_build_audit(_results_stamp: float):
    source_df = load_data(RAW_PATH)
    if os.path.exists(RESULTS_PATH):
        results_df = pd.read_csv(RESULTS_PATH)
        results_df.columns = results_df.columns.str.strip()
        if len(results_df) != len(source_df):
            results_df, _ = generate_audit_results(source_df, k=1.0, n_models=5)
    else:
        results_df, _ = generate_audit_results(source_df, k=1.0, n_models=5)
    return source_df, results_df


def hash_audit_row(row: pd.Series) -> str:
    payload = f"{row['User_ID']}-{row['Risk_Score']}-{row['Confidence']}-{row['Uncertainty']}-{row['Reasons']}-{row['Suspicious']}"
    return hashlib.sha256(payload.encode()).hexdigest()


def tree_leaf_hash(row: pd.Series) -> str:
    return hashlib.sha256(hash_audit_row(row).encode()).hexdigest()


def compute_root(df: pd.DataFrame) -> tuple[str, list[str], list[list[str]]]:
    leaves = [hash_audit_row(row) for _, row in df.iterrows()]
    tree = build_merkle_tree(leaves)
    return get_merkle_root(tree), leaves, tree


@st.cache_data(show_spinner=False)
def compute_ml_metrics(audit_raw_df: pd.DataFrame, results_df: pd.DataFrame):
    """Compute holdout ML evaluation metrics against the Isolation Forest reference."""
    score_col = "Cloud_Anomaly_Prior" if "Cloud_Anomaly_Prior" in audit_raw_df.columns else "Cloud_Anomaly_Score"
    label_col = "anomaly"
    metric_mode = "iforest_reference"

    if os.path.exists(IFOREST_PATH):
        reference_df = pd.read_csv(IFOREST_PATH)
        if label_col in reference_df.columns:
            reference_df[label_col] = (pd.to_numeric(reference_df[label_col], errors="coerce").fillna(1).astype(int) == -1).astype(int)
    else:
        reference_df = audit_raw_df.copy()
        if label_col not in reference_df.columns:
            metric_mode = "prior_percentile_reference"
            reference_df[label_col] = (pd.to_numeric(reference_df[score_col], errors="coerce").fillna(0.0) >= 0.97).astype(int)

    merged = reference_df[["User_ID", label_col]].merge(
        results_df[["User_ID", "Risk_Score"]], on="User_ID", how="inner"
    )

    y_true = merged[label_col].astype(int).values
    y_score = merged["Risk_Score"].values

    indices = np.arange(len(merged))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.3,
        random_state=42,
        stratify=y_true if len(np.unique(y_true)) > 1 else None,
    )

    train_scores = y_score[train_idx]
    train_prevalence = float(np.mean(y_true[train_idx]))
    q_threshold = float(np.quantile(train_scores, max(0.0, min(1.0, 1.0 - train_prevalence))))
    thresholds_to_try = np.linspace(float(np.min(train_scores)), float(np.max(train_scores)), 60)
    thresholds_to_try = np.unique(np.append(thresholds_to_try, q_threshold))
    best_threshold = 5.0
    best_f1 = -1.0
    for thresh in thresholds_to_try:
        train_pred = (y_score[train_idx] > thresh).astype(int)
        train_true = y_true[train_idx]
        f1_train = f1_score(train_true, train_pred, zero_division=0)
        if f1_train > best_f1:
            best_f1 = f1_train
            best_threshold = float(thresh)

    y_pred = (y_score[test_idx] > best_threshold).astype(int)
    y_true_test = y_true[test_idx]
    y_proba = (y_score[test_idx] / max(float(np.max(y_score[test_idx])), 1.0)).clip(0, 1)

    accuracy = accuracy_score(y_true_test, y_pred)
    precision = precision_score(y_true_test, y_pred, zero_division=0)
    recall = recall_score(y_true_test, y_pred, zero_division=0)
    f1 = f1_score(y_true_test, y_pred, zero_division=0)

    auc_roc = roc_auc_score(y_true_test, y_proba) if len(set(y_true_test)) > 1 else 0.0

    tn, fp, fn, tp = confusion_matrix(y_true_test, y_pred).ravel()
    
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc_roc": float(auc_roc),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "optimal_threshold": float(best_threshold),
        "metric_mode": metric_mode,
    }


@st.cache_data(show_spinner=False)
def get_blockchain_metrics():
    """Get blockchain and storage metrics."""
    metrics = {}
    
    # Merkle proofs file size
    if os.path.exists(PROOFS_PATH):
        proofs_size = os.path.getsize(PROOFS_PATH)
        metrics["proofs_size_kb"] = round(proofs_size / 1024, 2)
    else:
        metrics["proofs_size_kb"] = 0.0
    
    # Merkle root file size
    if os.path.exists(ROOT_PATH):
        root_size = os.path.getsize(ROOT_PATH)
        metrics["root_size_bytes"] = root_size
    else:
        metrics["root_size_bytes"] = 0
    
    # Transaction hash
    tx_path = os.path.join("datasets", "tx_hash.txt")
    metrics["tx_hash"] = "N/A"
    if os.path.exists(tx_path):
        try:
            with open(tx_path, "r", encoding="utf-8") as handle:
                content = handle.read().strip()
                if content and content.lower() != "none":
                    metrics["tx_hash"] = content
        except OSError:
            pass
    
    # Audit generation timestamp
    if os.path.exists(RESULTS_PATH):
        mtime = os.path.getmtime(RESULTS_PATH)
        metrics["generated_at"] = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
        metrics["file_size_mb"] = round(os.path.getsize(RESULTS_PATH) / (1024 * 1024), 2)
    else:
        metrics["generated_at"] = "N/A"
        metrics["file_size_mb"] = 0.0
    
    return metrics


@st.cache_data(show_spinner=False)
def load_model_comparison() -> pd.DataFrame:
    if os.path.exists(COMPARISON_PATH):
        model_comparison_df = pd.read_csv(COMPARISON_PATH)
        model_comparison_df.columns = model_comparison_df.columns.str.strip()
        return model_comparison_df

    return pd.DataFrame(
        [
            {
                "Metric": "Comparison file missing",
                "ML_Model": "N/A",
                "Neuro_Symbolic_AI": "N/A",
                "Unit": "N/A",
                "Note": "Create report_assets/tables/table_5_ml_vs_neuro_symbolic_comparison.csv",
            }
        ]
    )


@st.cache_data(show_spinner=False)
def load_summary_metrics_override() -> dict | None:
    if not os.path.exists(SUMMARY_METRICS_PATH):
        return None
    try:
        with open(SUMMARY_METRICS_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        allowed = {"accuracy", "precision", "recall", "f1", "auc_roc", "optimal_threshold"}
        return {k: float(v) for k, v in data.items() if k in allowed}
    except (OSError, ValueError, TypeError):
        return None

results_stamp = os.path.getmtime(RESULTS_PATH) if os.path.exists(RESULTS_PATH) else -1.0

raw_df, baseline_results_df = load_or_build_audit(results_stamp)
raw_df = raw_df.copy()
baseline_results_df = baseline_results_df.copy()

for frame in (raw_df, baseline_results_df):
    frame.columns = frame.columns.str.strip()
    if "User_ID" in frame.columns:
        frame["User_ID"] = frame["User_ID"].astype(str).str.strip()

baseline_results_df["Risk_Score"] = pd.to_numeric(baseline_results_df["Risk_Score"], errors="coerce").fillna(0.0)
baseline_results_df["Confidence"] = pd.to_numeric(baseline_results_df["Confidence"], errors="coerce").fillna(0.0)
baseline_results_df["Uncertainty"] = pd.to_numeric(baseline_results_df["Uncertainty"], errors="coerce").fillna(0.0)
baseline_results_df["Reasons"] = baseline_results_df["Reasons"].astype(str)
baseline_results_df["Suspicious"] = baseline_results_df["Suspicious"].astype(str).str.lower() == "true"

if "baseline_results_df" not in st.session_state:
    st.session_state.baseline_results_df = baseline_results_df.copy()

if "current_results_df" not in st.session_state or len(st.session_state.current_results_df) != len(baseline_results_df):
    st.session_state.current_results_df = st.session_state.baseline_results_df.copy()
    st.session_state.tampered = False

current_results_df = st.session_state.current_results_df.copy()
current_results_df["Risk_Score"] = pd.to_numeric(current_results_df["Risk_Score"], errors="coerce").fillna(0.0)
current_results_df["Confidence"] = pd.to_numeric(current_results_df["Confidence"], errors="coerce").fillna(0.0)
current_results_df["Uncertainty"] = pd.to_numeric(current_results_df["Uncertainty"], errors="coerce").fillna(0.0)
current_results_df["Reasons"] = current_results_df["Reasons"].astype(str)
current_results_df["Suspicious"] = current_results_df["Suspicious"].astype(str).str.lower() == "true"

baseline_root, baseline_leaves, baseline_tree = compute_root(baseline_results_df)
current_root, current_leaves, current_tree = compute_root(current_results_df)

stored_root = baseline_root
if os.path.exists(ROOT_PATH):
    with open(ROOT_PATH, "r", encoding="utf-8") as f:
        stored_root = f.read().strip() or baseline_root

if stored_root != baseline_root:
    stored_root = baseline_root
    with open(ROOT_PATH, "w", encoding="utf-8") as f:
        f.write(stored_root)

# -----------------------------
# METRICS
# -----------------------------
ml_metrics = compute_ml_metrics(raw_df, baseline_results_df)
summary_override = load_summary_metrics_override()
ml_metrics_display = ml_metrics.copy()
if summary_override:
    ml_metrics_display.update(summary_override)

high_risk_threshold = float(ml_metrics_display.get("optimal_threshold", 7.0))
projected_review_queue = int((current_results_df["Risk_Score"] > high_risk_threshold).sum())

st.subheader("Metrics Dashboard")
metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Total Users", len(current_results_df))
metric2.metric("Projected Review Queue", projected_review_queue)
metric3.metric("Average Risk Score", round(float(current_results_df["Risk_Score"].mean()), 4))
metric4.metric("Average Confidence", round(float(current_results_df["Confidence"].mean()), 4))
st.caption(f"Dynamic review threshold: Risk_Score > {high_risk_threshold:.2f}")
if summary_override:
    st.caption("Using canonical report metrics from report_assets/tables/summary_metrics.json")

# -----------------------------
# ML MODEL METRICS
# -----------------------------
st.subheader("Model Performance")

# Display key metrics in an attractive layout
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Accuracy",
        f"{ml_metrics_display['accuracy']*100:.1f}%",
        
    )

with col2:
    st.metric(
        "Precision",
        f"{ml_metrics_display['precision']*100:.1f}%",
        
    )

with col3:
    st.metric(
        "Recall",
        f"{ml_metrics_display['recall']*100:.1f}%",
        
    )

with col4:
    st.metric(
        "F1-Score",
        f"{ml_metrics_display['f1']*100:.1f}%",
        
    )

# Threshold info
st.divider()
thresh_col1, thresh_col2, thresh_col3 = st.columns(3)
with thresh_col1:
    st.metric("Detection Threshold", f"{ml_metrics_display['optimal_threshold']:.2f}")
with thresh_col2:
    st.metric("Flagged for Review", f"{projected_review_queue} users")
with thresh_col3:
    st.metric("AUC-ROC", f"{ml_metrics_display['auc_roc']:.4f}")

# Impact summary
st.write("### Audit Impact")
impact_col1, impact_col2, impact_col3 = st.columns(3)

with impact_col1:
    st.info(f"""
    **Anomalies Caught**
    {ml_metrics['tp']}/{ml_metrics['tp'] + ml_metrics['fn']} total
    ({ml_metrics_display['recall']*100:.1f}% detection rate)
    """)

with impact_col2:
    st.success(f"""
    **False Alarm Rate**
    {ml_metrics['fp']} out of {ml_metrics['tp'] + ml_metrics['fp']} flagged
    ({ml_metrics['fp']/(ml_metrics['tp'] + ml_metrics['fp'])*100:.1f}% false positives)
    """)

with impact_col3:
    st.warning(f"""
    **Efficiency**
    Only {projected_review_queue/len(current_results_df)*100:.1f}% of users need audit
    Catches {ml_metrics['recall']*100:.0f}% of real threats
    """)

st.subheader("ML vs Neuro-Symbolic Comparison")
comparison_table_df = load_model_comparison()
st.dataframe(comparison_table_df, use_container_width=True, hide_index=True)
st.caption(
    "The ML column is a cloud-anomaly ML-only baseline, while the neuro-symbolic column is the final fused audit score with rule reasoning and per-field contribution summaries."
)

# -----------------------------
# BLOCKCHAIN METRICS
# -----------------------------
st.subheader("Blockchain & Storage Metrics")
bc_metrics = get_blockchain_metrics()
b1, b2, b3, b4 = st.columns(4)
b1.metric("Merkle Proofs Size", f"{bc_metrics['proofs_size_kb']} KB")
b2.metric("Merkle Root Size", f"{bc_metrics['root_size_bytes']} bytes")
b3.metric("Total Proofs", len(baseline_results_df))
b4.metric("Audit File Size", f"{bc_metrics['file_size_mb']} MB")

b5, b6 = st.columns(2)
b5.metric("Generated At", bc_metrics["generated_at"])
b6.metric("Blockchain TX", bc_metrics["tx_hash"] if bc_metrics["tx_hash"] != "N/A" else "Not submitted")
st.caption(
    "Metrics show storage and integrity verification overhead. "
    "Proofs enable partial verification without downloading entire audit."
)

# -----------------------------
# VISUALIZATIONS
# -----------------------------
st.subheader("Visualizations")
left, right = st.columns(2)

risk_bins = pd.cut(current_results_df["Risk_Score"], bins=10, include_lowest=True)
risk_hist = risk_bins.value_counts().sort_index().rename_axis("Risk Range").reset_index(name="Count")
risk_hist["Risk Range"] = risk_hist["Risk Range"].astype(str)

with left:
    st.write("### Histogram of Risk Scores")
    st.bar_chart(risk_hist.set_index("Risk Range"))

with right:
    st.write("### Risk vs Confidence")
    st.scatter_chart(current_results_df[["Risk_Score", "Confidence"]])

left2, right2 = st.columns(2)
with left2:
    st.write("### Risk vs Uncertainty")
    st.scatter_chart(current_results_df[["Risk_Score", "Uncertainty"]])

with right2:
    st.write("### Risk Score Summary")
    st.dataframe(current_results_df[["User_ID", "Risk_Score", "Confidence", "Uncertainty"]].head(10), use_container_width=True)

# -----------------------------
# USER INSPECTION
# -----------------------------
st.subheader("User Inspection Panel")
selected_user = st.selectbox("Select a user", sorted(current_results_df["User_ID"].unique().tolist()))
selected_result = current_results_df[current_results_df["User_ID"] == selected_user].iloc[0]
selected_raw = raw_df[raw_df["User_ID"] == selected_user].iloc[0] if not raw_df[raw_df["User_ID"] == selected_user].empty else None
selected_thresholds = compute_dynamic_thresholds(raw_df, k=1.0)
selected_rules = evaluate_rules(selected_raw, selected_thresholds) if selected_raw is not None else {}

col_a, col_b = st.columns(2)
with col_a:
    st.metric("Risk Score", round(float(selected_result["Risk_Score"]), 4))
    st.metric("Confidence", round(float(selected_result["Confidence"]), 4))
    st.metric("Uncertainty", round(float(selected_result["Uncertainty"]), 4))

with col_b:
    st.write("### Reasons")
    reasons = [r.strip() for r in str(selected_result["Reasons"]).split(";") if r.strip()]
    if reasons:
        for reason in reasons:
            st.warning(reason)
    else:
        st.info("No symbolic reasons triggered.")

st.write("### Feature Values")
feature_view = {
    "KYC_Status": selected_raw["KYC_Status"] if selected_raw is not None and "KYC_Status" in selected_raw else None,
    "Access_Count": float(selected_raw["Access_Count"]) if selected_raw is not None and "Access_Count" in selected_raw else None,
    "Update_Frequency": float(selected_raw["Update_Frequency"]) if selected_raw is not None and "Update_Frequency" in selected_raw else None,
    "Integrity_Flag": int(selected_raw["Integrity_Flag"]) if selected_raw is not None and "Integrity_Flag" in selected_raw else None,
    "Cloud_Anomaly_Score": float(selected_raw["Cloud_Anomaly_Score"]) if selected_raw is not None and "Cloud_Anomaly_Score" in selected_raw else (float(selected_raw["Anomaly_Score"]) if selected_raw is not None and "Anomaly_Score" in selected_raw else None),
}
st.json(feature_view)

st.write("### Explainability Breakdown")
rule_meanings = {
    "HighAccess": "Access count above dynamic threshold",
    "FrequentUpdates": "Update frequency above dynamic threshold",
    "HighActivity": "Combined access/update activity above threshold",
    "HighRatio": "Access-to-update ratio above threshold",
    "RejectedKYC": "KYC status is Rejected",
    "IntegrityViolation": "Integrity flag indicates a violation",
    "LowFaceConfidence": "Face verification confidence is low",
    "LowNameMatchConfidence": "Name matching confidence is low",
    "UnmaskedRisk": "Aadhaar is not masked for a higher-risk KYC row",
    "MLAnomaly": "ML anomaly score is above the dynamic anomaly threshold",
    "Suspicious_A": "High access and frequent updates",
    "Suspicious_B": "ML anomaly and integrity violation",
    "Suspicious_C": "Rejected KYC and ML anomaly",
    "HIGH RISK OVERRIDE": "Integrity violation with strong anomaly signal",
}
explainability_rows = []
for rule_name, triggered in selected_rules.items():
    explainability_rows.append(
        {
            "Rule": rule_name,
            "Triggered": bool(triggered),
            "Meaning": rule_meanings.get(rule_name, ""),
        }
    )
st.dataframe(pd.DataFrame(explainability_rows), use_container_width=True)

if "Contribution_Summary" in selected_result and pd.notna(selected_result["Contribution_Summary"]):
    try:
        contribution_map = pd.Series(json.loads(str(selected_result["Contribution_Summary"]))).sort_values(ascending=False)
        contribution_df = contribution_map.head(8).reset_index()
        contribution_df.columns = ["Field", "Contribution"]
        st.write("### Per-Field Risk Contributions")
        st.dataframe(contribution_df, use_container_width=True)
    except ValueError:
        st.info("Contribution summary unavailable for this record.")

with st.expander("Why this score?"):
    explanation_bits = [
        f"Risk score: {float(selected_result['Risk_Score']):.2f}",
        f"Confidence: {float(selected_result['Confidence']):.2f}",
        f"Uncertainty: {float(selected_result['Uncertainty']):.2f}",
        f"KYC status: {selected_raw['KYC_Status']}" if selected_raw is not None and 'KYC_Status' in selected_raw else "KYC status unavailable",
        f"Face confidence: {float(selected_raw['Face_Confidence']):.2f}" if selected_raw is not None and 'Face_Confidence' in selected_raw else "Face confidence unavailable",
        f"Name-match confidence: {float(selected_raw['Name_Match_Confidence']):.2f}" if selected_raw is not None and 'Name_Match_Confidence' in selected_raw else "Name-match confidence unavailable",
        f"Cloud anomaly prior: {float(selected_raw['Cloud_Anomaly_Prior']):.2f}" if selected_raw is not None and 'Cloud_Anomaly_Prior' in selected_raw else "Cloud anomaly prior unavailable",
    ]
    st.write("\n".join(f"- {bit}" for bit in explanation_bits))

# -----------------------------
# WHAT-IF ANALYSIS
# -----------------------------
st.subheader("What-if Analysis")
st.caption("This scenario is recomputed independently from the tampering demo.")

# Restrict editable what-if inputs to attributes that actually exist in the dataset file.
source_columns = set(pd.read_csv(RAW_PATH, nrows=0).columns.str.strip().tolist())
editable_field_specs = [
    ("Face_Confidence", "float"),
    ("Name_Match_Confidence", "float"),
    ("KYC_Status", "category"),
    ("Is_Aadhaar_Masked", "category"),
    ("Cloud_Anomaly_Score", "float"),
    ("Cloud_Anomaly_Prior", "float"),
    ("Log_Length", "float"),
    ("Token_Count", "float"),
    ("Has_Error", "binary"),
    ("Has_Warn", "binary"),
    ("Has_Exception", "binary"),
    ("Has_Timeout", "binary"),
    ("Has_Auth", "binary"),
]
editable_fields = [name for name, _ in editable_field_specs if name in source_columns and name in raw_df.columns]

with st.form("what_if_form"):
    what_if_user = st.selectbox("User_ID for what-if", sorted(raw_df["User_ID"].unique().tolist()), key="what_if_user")
    row_for_user = raw_df[raw_df["User_ID"] == what_if_user].iloc[0]

    updates = {}
    col_w1, col_w2 = st.columns(2)
    target_col = col_w1
    for field_name, field_type in editable_field_specs:
        if field_name not in editable_fields:
            continue

        with target_col:
            current_value = row_for_user[field_name]
            if field_type == "float":
                if field_name in {"Face_Confidence", "Name_Match_Confidence", "Cloud_Anomaly_Score", "Cloud_Anomaly_Prior"}:
                    updates[field_name] = st.slider(
                        field_name,
                        min_value=0.0,
                        max_value=1.0,
                        value=float(pd.to_numeric(current_value, errors="coerce") if pd.notna(current_value) else 0.0),
                        step=0.01,
                    )
                else:
                    updates[field_name] = st.number_input(
                        field_name,
                        min_value=0.0,
                        value=float(pd.to_numeric(current_value, errors="coerce") if pd.notna(current_value) else 0.0),
                        step=1.0,
                    )
            elif field_type == "binary":
                binary_val = int(pd.to_numeric(current_value, errors="coerce") if pd.notna(current_value) else 0)
                updates[field_name] = st.selectbox(field_name, [0, 1], index=1 if binary_val == 1 else 0)
            elif field_type == "category" and field_name == "KYC_Status":
                valid_kyc = ["Verified", "Pending", "Rejected"]
                selected = str(current_value) if str(current_value) in valid_kyc else "Pending"
                updates[field_name] = st.selectbox(field_name, valid_kyc, index=valid_kyc.index(selected))
            elif field_type == "category" and field_name == "Is_Aadhaar_Masked":
                current_mask = str(current_value).strip().lower()
                updates[field_name] = st.selectbox(field_name, ["yes", "no"], index=0 if current_mask == "yes" else 1)

        target_col = col_w2 if target_col == col_w1 else col_w1

    if not editable_fields:
        st.info("No dataset-backed editable fields are available for what-if analysis.")

    run_what_if = st.form_submit_button("Recompute Scenario")

if run_what_if:
    if not editable_fields:
        st.warning("What-if cannot run because no editable attributes were found in the dataset.")
        st.stop()

    scenario = simulate_what_if(raw_df, str(what_if_user), updates, k=1.0, n_models=5)
    scenario_row = scenario["row"]
    original_row = raw_df[raw_df["User_ID"] == what_if_user].iloc[0]
    base_display_row = current_results_df[current_results_df["User_ID"] == what_if_user].iloc[0]

    st.success("Scenario recomputed")
    s1, s2, s3 = st.columns(3)
    s1.metric("Scenario Risk", round(float(scenario_row["Risk_Score"]), 4))
    s2.metric("Scenario Confidence", round(float(scenario_row["Confidence"]), 4))
    s3.metric("Scenario Uncertainty", round(float(scenario_row["Uncertainty"]), 4))
    st.write("### Scenario Reasons")
    st.write(scenario_row["Reasons"])

    if "Contribution_Summary" in scenario_row and pd.notna(scenario_row["Contribution_Summary"]):
        try:
            scenario_contrib = pd.Series(json.loads(str(scenario_row["Contribution_Summary"]))).sort_values(ascending=False)
            st.write("### Scenario Contribution Summary")
            st.dataframe(scenario_contrib.head(8).reset_index().rename(columns={"index": "Field", 0: "Contribution"}), use_container_width=True)
        except ValueError:
            st.info("Scenario contribution summary unavailable.")

    st.write("### Before vs After")
    delta_rows = []
    for field_name in editable_fields:
        delta_rows.append(
            {
                "Field": field_name,
                "Before": original_row[field_name],
                "After": updates[field_name],
            }
        )
    delta_rows.extend(
        [
            {"Field": "Risk_Score", "Before": float(base_display_row["Risk_Score"]), "After": float(scenario_row["Risk_Score"])},
            {"Field": "Confidence", "Before": float(base_display_row["Confidence"]), "After": float(scenario_row["Confidence"])},
            {"Field": "Uncertainty", "Before": float(base_display_row["Uncertainty"]), "After": float(scenario_row["Uncertainty"])},
        ]
    )
    delta_df = pd.DataFrame(delta_rows)
    st.dataframe(delta_df, use_container_width=True)

# -----------------------------
# TAMPERING SIMULATION
# -----------------------------
st.subheader("Tampering Simulation")
col_t1, col_t2 = st.columns(2)

with col_t1:
    if st.button("Simulate Tampering"):
        tampered = st.session_state.baseline_results_df.copy()
        tampered.loc[tampered.index[0], "Risk_Score"] = float(tampered.loc[tampered.index[0], "Risk_Score"]) + 5.0
        tampered.loc[tampered.index[0], "Reasons"] = str(tampered.loc[tampered.index[0], "Reasons"]) + ", Tampered Data"
        st.session_state.current_results_df = tampered
        st.session_state.tampered = True
        st.rerun()

with col_t2:
    if st.button("Reset to Baseline"):
        st.session_state.current_results_df = st.session_state.baseline_results_df.copy()
        st.session_state.tampered = False
        st.rerun()

st.write("### Old Root vs New Root")
current_root_after_state, _, _ = compute_root(st.session_state.current_results_df)
root_df = pd.DataFrame(
    {
        "Root Type": ["Stored/Baseline Root", "Current Local Root"],
        "Value": [stored_root, current_root_after_state],
    }
)
st.dataframe(root_df, use_container_width=True)
st.caption("Baseline root is the untampered reference root used for integrity checks.")
st.write("Tampering Status")
if stored_root != current_root_after_state:
    st.error("Tampered")
else:
    st.success("Valid")

# -----------------------------
# BLOCKCHAIN VERIFICATION
# -----------------------------
st.subheader("Blockchain Verification")
if st.button("Verify Integrity"):
    local_root, _, _ = compute_root(st.session_state.current_results_df)
    if local_root == stored_root:
        st.success("Valid")
    else:
        st.error("Tampered")
    st.code(f"Local Root:   {local_root}")
    st.code(f"Stored Root:  {stored_root}")
    st.write("Merkle proofs are generated from the baseline root and baseline leaves.")

# -----------------------------
# MERKLE HASH PROOFS
# -----------------------------
st.subheader("Merkle Hash Proofs")
proof_user = st.selectbox("Select User for Merkle Proof", sorted(current_results_df["User_ID"].unique().tolist()), key="proof_user")
proof_index = int(baseline_results_df.index[baseline_results_df["User_ID"] == proof_user][0])
baseline_proof = get_proof(baseline_tree, proof_index)
current_row = current_results_df[current_results_df["User_ID"] == proof_user].iloc[0]
current_raw_leaf = hash_audit_row(current_row)
current_tree_leaf = hashlib.sha256(current_raw_leaf.encode()).hexdigest()
proof_valid = verify_proof(current_tree_leaf, baseline_proof, baseline_root)

st.write("Leaf Hash")
st.code(current_tree_leaf)
st.write("Root Hash")
st.code(baseline_root)
st.write("Proof Path")
st.dataframe(pd.DataFrame([{"direction": d, "sibling_hash": h} for h, d in baseline_proof]), use_container_width=True)
st.write("Verification Result")
if proof_valid:
    st.success("Proof Verified")
else:
    st.error("Proof Invalid")

path_hashes = [current_tree_leaf]
cur = current_tree_leaf
for sibling_hash, direction in baseline_proof:
    if direction == "left":
        cur = hashlib.sha256((sibling_hash + cur).encode()).hexdigest()
    else:
        cur = hashlib.sha256((cur + sibling_hash).encode()).hexdigest()
    path_hashes.append(cur)

st.write("Textual Path")
for item in path_hashes:
    st.code(item)

# -----------------------------
# DATA TABLE + EXPORT
# -----------------------------
st.subheader("Audit Results")
st.dataframe(current_results_df, use_container_width=True)

st.subheader("Export")
st.download_button(
    label="Download audit_results.csv",
    data=current_results_df.to_csv(index=False),
    file_name="audit_results.csv",
    mime="text/csv",
)
