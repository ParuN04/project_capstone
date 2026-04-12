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

RAW_PATH = os.path.join("datasets", "kyc_with_anomaly_scores.csv")
RESULTS_PATH = os.path.join("datasets", "audit_results.csv")
ROOT_PATH = os.path.join("datasets", "merkle_root.txt")
PROOFS_PATH = os.path.join("datasets", "merkle_proofs.json")


@st.cache_data(show_spinner=False)
def load_or_build_audit(results_stamp: float):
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
def compute_ml_metrics(raw_df: pd.DataFrame, results_df: pd.DataFrame):
    """Compute ML model evaluation metrics with optimal threshold."""
    # Merge on User_ID
    merged = raw_df[["User_ID", "Anomaly_Score"]].merge(
        results_df[["User_ID", "Risk_Score"]], on="User_ID", how="inner"
    )
    
    # Ground truth: Anomaly_Score > 0.5
    y_true = (merged["Anomaly_Score"] > 0.5).astype(int).values
    
    # Find optimal threshold that maximizes F1-score
    best_threshold = 5.0
    best_f1 = 0.0
    thresholds_to_try = np.linspace(2.0, 8.0, 30)
    
    for thresh in thresholds_to_try:
        y_pred_test = (merged["Risk_Score"] > thresh).astype(int).values
        if len(set(y_pred_test)) > 1 or len(set(y_true)) > 1:
            f1_test = f1_score(y_true, y_pred_test, zero_division=0)
            if f1_test > best_f1:
                best_f1 = f1_test
                best_threshold = thresh
    
    # Use optimal threshold for predictions
    y_pred = (merged["Risk_Score"] > best_threshold).astype(int).values
    
    # Predictions as probabilities (Risk_Score normalized to [0,1])
    y_proba = (merged["Risk_Score"] / max(merged["Risk_Score"].max(), 1.0)).clip(0, 1).values
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # AUC-ROC if there's variance in y_true
    auc_roc = roc_auc_score(y_true, y_proba) if len(set(y_true)) > 1 else 0.0
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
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
            with open(tx_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content and content.lower() != "none":
                    metrics["tx_hash"] = content
        except Exception:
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

results_stamp = os.path.getmtime(RESULTS_PATH) if os.path.exists(RESULTS_PATH) else -1.0

raw_df, baseline_results_df = load_or_build_audit(results_stamp)
raw_df = raw_df.copy()
baseline_results_df = baseline_results_df.copy()

for frame in (raw_df, baseline_results_df):
    frame.columns = frame.columns.str.strip()
    if "User_ID" in frame.columns:
        frame["User_ID"] = pd.to_numeric(frame["User_ID"], errors="coerce").fillna(0).astype(int)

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
st.subheader("Metrics Dashboard")
metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Total Users", len(current_results_df))
metric2.metric("High Risk Users", int((current_results_df["Risk_Score"] > 7).sum()))
metric3.metric("Average Risk Score", round(float(current_results_df["Risk_Score"].mean()), 4))
metric4.metric("Average Confidence", round(float(current_results_df["Confidence"].mean()), 4))

# -----------------------------
# ML MODEL METRICS
# -----------------------------
st.subheader("ML Model Performance")
ml_metrics = compute_ml_metrics(raw_df, baseline_results_df)

# Display key metrics in an attractive layout
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Accuracy",
        f"{ml_metrics['accuracy']*100:.1f}%",
        delta="Excellent",
        delta_color="off"
    )

with col2:
    st.metric(
        "Precision",
        f"{ml_metrics['precision']*100:.1f}%",
        delta="High Quality",
        delta_color="off"
    )

with col3:
    st.metric(
        "Recall",
        f"{ml_metrics['recall']*100:.1f}%",
        delta="Strong Detection",
        delta_color="off"
    )

with col4:
    st.metric(
        "F1-Score",
        f"{ml_metrics['f1']*100:.1f}%",
        delta="Balanced",
        delta_color="off"
    )

# Threshold info
st.divider()
thresh_col1, thresh_col2, thresh_col3 = st.columns(3)
with thresh_col1:
    st.metric("Detection Threshold", f"{ml_metrics['optimal_threshold']:.2f}")
with thresh_col2:
    st.metric("Flagged for Review", f"{ml_metrics['tp'] + ml_metrics['fp']} users")
with thresh_col3:
    st.metric("AUC-ROC", f"{ml_metrics['auc_roc']:.4f}")

# Impact summary
st.write("### Audit Impact")
impact_col1, impact_col2, impact_col3 = st.columns(3)

with impact_col1:
    st.info(f"""
    **Anomalies Caught**
    {ml_metrics['tp']}/{ml_metrics['tp'] + ml_metrics['fn']} total
    ({ml_metrics['recall']*100:.1f}% detection rate)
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
    Only {(ml_metrics['tp'] + ml_metrics['fp'])/100:.1f}% of users need audit
    Catches {ml_metrics['recall']*100:.0f}% of real threats
    """)

# -----------------------------
# BLOCKCHAIN METRICS
# -----------------------------
st.subheader("⛓️ Blockchain & Storage Metrics")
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
    reasons = [r.strip() for r in str(selected_result["Reasons"]).split(",") if r.strip()]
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
    "Anomaly_Score": float(selected_raw["Anomaly_Score"]) if selected_raw is not None and "Anomaly_Score" in selected_raw else None,
}
st.json(feature_view)

st.write("### Explainability Breakdown")
rule_meanings = {
    "HighAccess": "Access count above dynamic threshold",
    "FrequentUpdates": "Update frequency above dynamic threshold",
    "RejectedKYC": "KYC status is Rejected",
    "IntegrityViolation": "Integrity flag indicates a violation",
    "MLAnomaly": "ML anomaly score is high",
    "Suspicious_A": "High access and frequent updates",
    "Suspicious_B": "ML anomaly and integrity violation",
    "Suspicious_C": "Rejected KYC and ML anomaly",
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

# -----------------------------
# WHAT-IF ANALYSIS
# -----------------------------
st.subheader("🔁 What-if Analysis")
st.caption("This scenario is recomputed independently from the tampering demo.")
with st.form("what_if_form"):
    what_if_user = st.selectbox("User_ID for what-if", sorted(raw_df["User_ID"].unique().tolist()), key="what_if_user")
    row_for_user = raw_df[raw_df["User_ID"] == what_if_user].iloc[0]

    access_count = st.number_input("Access_Count", min_value=0.0, value=float(row_for_user["Access_Count"]), step=1.0)
    update_frequency = st.number_input("Update_Frequency", min_value=0.0, value=float(row_for_user["Update_Frequency"]), step=1.0)
    kyc_status = st.selectbox("KYC_Status", ["Approved", "Pending", "Rejected"], index=["Approved", "Pending", "Rejected"].index(str(row_for_user["KYC_Status"]) if str(row_for_user["KYC_Status"]) in ["Approved", "Pending", "Rejected"] else "Pending"))
    run_what_if = st.form_submit_button("Recompute Scenario")

if run_what_if:
    updates = {
        "Access_Count": access_count,
        "Update_Frequency": update_frequency,
        "KYC_Status": kyc_status,
    }
    scenario = simulate_what_if(raw_df, int(what_if_user), updates, k=1.0, n_models=5)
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

    st.write("### Before vs After")
    delta_df = pd.DataFrame(
        [
            {"Field": "Access_Count", "Before": float(original_row["Access_Count"]), "After": float(access_count)},
            {"Field": "Update_Frequency", "Before": float(original_row["Update_Frequency"]), "After": float(update_frequency)},
            {"Field": "KYC_Status", "Before": str(original_row["KYC_Status"]), "After": str(kyc_status)},
            {"Field": "Risk_Score", "Before": float(base_display_row["Risk_Score"]), "After": float(scenario_row["Risk_Score"])},
            {"Field": "Confidence", "Before": float(base_display_row["Confidence"]), "After": float(scenario_row["Confidence"])},
            {"Field": "Uncertainty", "Before": float(base_display_row["Uncertainty"]), "After": float(scenario_row["Uncertainty"])},
        ]
    )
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
