from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from blockchain.merkle_tree import build_merkle_tree, get_merkle_root, get_proof

try:
    from blockchain.store_on_chain import store_root_on_chain
except (ImportError, ModuleNotFoundError):
    store_root_on_chain = None


DATA_PATH = os.path.join("datasets", "kyc_with_anomaly_scores.csv")
RESULTS_PATH = os.path.join("datasets", "audit_results.csv")
MERKLE_ROOT_PATH = os.path.join("datasets", "merkle_root.txt")
PROOFS_PATH = os.path.join("datasets", "merkle_proofs.json")
TX_HASH_PATH = os.path.join("datasets", "tx_hash.txt")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["User_ID"] = pd.to_numeric(df["User_ID"], errors="coerce").fillna(0).astype(int)
    df["Access_Count"] = pd.to_numeric(df.get("Access_Count", 0), errors="coerce").fillna(0.0)
    df["Update_Frequency"] = pd.to_numeric(df.get("Update_Frequency", 0), errors="coerce").fillna(0.0)
    df["Integrity_Flag"] = pd.to_numeric(df.get("Integrity_Flag", 0), errors="coerce").fillna(0).astype(int)
    if "Anomaly_Score" in df.columns:
        df["Anomaly_Score"] = pd.to_numeric(df["Anomaly_Score"], errors="coerce").fillna(0.0)
    else:
        df["Anomaly_Score"] = 0.0
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()
    
    # Basic ratios
    engineered["Access_to_Update_Ratio"] = engineered["Access_Count"] / (engineered["Update_Frequency"] + 1.0)
    engineered["Activity_Score"] = engineered["Access_Count"] * engineered["Update_Frequency"]
    
    # KYC risk encoding (higher risk for rejected/pending)
    kyc_map = {"Rejected": 1.0, "Pending": 0.5, "Approved": 0.0}
    engineered["KYC_Risk"] = engineered["KYC_Status"].astype(str).map(kyc_map).fillna(0.0)
    
    # Integrity and behavioral composites
    engineered["Integrity_Impact"] = engineered["Integrity_Flag"] * engineered["Anomaly_Score"]
    engineered["Behavior_Anomaly_Composite"] = (engineered["Activity_Score"] + 1.0) * (engineered["Anomaly_Score"] + 1.0)
    
    # Access intensity (captures both frequency and scale)
    engineered["Access_Intensity"] = np.log1p(engineered["Access_Count"]) * engineered["Update_Frequency"]
    
    # Deviation from mean (detectsoutliers better)
    engineered["Access_Deviation"] = np.abs(engineered["Access_Count"] - engineered["Access_Count"].mean()) / (engineered["Access_Count"].std() + 1e-6)
    engineered["Update_Deviation"] = np.abs(engineered["Update_Frequency"] - engineered["Update_Frequency"].mean()) / (engineered["Update_Frequency"].std() + 1e-6)
    
    # Normalize all numeric columns
    scaler = StandardScaler()
    numeric_cols = [
        "Access_Count",
        "Update_Frequency",
        "Integrity_Flag",
        "Anomaly_Score",
        "Access_to_Update_Ratio",
        "Activity_Score",
        "KYC_Risk",
        "Integrity_Impact",
        "Behavior_Anomaly_Composite",
        "Access_Intensity",
        "Access_Deviation",
        "Update_Deviation",
    ]
    engineered[numeric_cols] = scaler.fit_transform(engineered[numeric_cols])
    return engineered


def train_ensemble_model(df: pd.DataFrame, n_models: int = 5) -> List[IsolationForest]:
    feature_cols = [
        "Access_Count",
        "Update_Frequency",
        "Integrity_Flag",
        "Anomaly_Score",
        "Access_to_Update_Ratio",
        "Activity_Score",
        "KYC_Risk",
        "Integrity_Impact",
        "Behavior_Anomaly_Composite",
        "Access_Intensity",
        "Access_Deviation",
        "Update_Deviation",
    ]
    models: List[IsolationForest] = []
    for i in range(n_models):
        # Use different contamination rates and hyperparameters for diversity
        contamination = 0.08 + (i * 0.02)  # 8-16% anomalies
        model = IsolationForest(
            n_estimators=300,
            contamination=contamination,
            random_state=42 + i * 7,
            bootstrap=True,
        )
        model.fit(df[feature_cols])
        models.append(model)
    return models


def _normalize_series(values: np.ndarray) -> np.ndarray:
    min_v = float(np.min(values))
    max_v = float(np.max(values))
    if np.isclose(max_v, min_v):
        return np.zeros_like(values, dtype=float)
    return (values - min_v) / (max_v - min_v)


def compute_anomaly_and_uncertainty(df: pd.DataFrame, models: List[IsolationForest]) -> pd.DataFrame:
    feature_cols = [
        "Access_Count",
        "Update_Frequency",
        "Integrity_Flag",
        "Anomaly_Score",
        "Access_to_Update_Ratio",
        "Activity_Score",
        "KYC_Risk",
        "Integrity_Impact",
        "Behavior_Anomaly_Composite",
        "Access_Intensity",
        "Access_Deviation",
        "Update_Deviation",
    ]
    score_matrix = []
    for model in models:
        raw_scores = -model.score_samples(df[feature_cols])
        score_matrix.append(raw_scores)

    score_matrix_np = np.vstack(score_matrix)
    mean_scores = score_matrix_np.mean(axis=0)
    std_scores = score_matrix_np.std(axis=0)

    df = df.copy()
    
    # Combine ensemble anomaly score with original Anomaly_Score
    # Weight: 30% ensemble, 70% original anomaly score
    normalized_ensemble = _normalize_series(mean_scores)
    normalized_original = _normalize_series(df["Anomaly_Score"].values)
    
    df["Anomaly_Score_Model"] = (normalized_ensemble * 0.30 + normalized_original * 0.70)
    df["Uncertainty"] = _normalize_series(std_scores)
    
    return df


def compute_dynamic_thresholds(df: pd.DataFrame, k: float = 1.0) -> Dict[str, float]:
    # Use stricter thresholds based on percentiles rather than simple mean+std
    activity_score = pd.to_numeric(df["Access_Count"], errors="coerce").fillna(0.0) * pd.to_numeric(df["Update_Frequency"], errors="coerce").fillna(0.0)
    access_to_update_ratio = pd.to_numeric(df["Access_Count"], errors="coerce").fillna(0.0) / (pd.to_numeric(df["Update_Frequency"], errors="coerce").fillna(0.0) + 1.0)
    
    # Use percentile-based thresholds (75th percentile) for better discrimination
    percentile = 75
    return {
        "HighAccess": float(np.percentile(df["Access_Count"], percentile)),
        "FrequentUpdates": float(np.percentile(df["Update_Frequency"], percentile)),
        "HighActivity": float(np.percentile(activity_score, percentile)),
        "HighRatio": float(np.percentile(access_to_update_ratio, percentile)),
    }


def evaluate_rules(row: pd.Series, thresholds: Dict[str, float]) -> Dict[str, bool]:
    access_count = float(row["Access_Count"])
    update_frequency = float(row["Update_Frequency"])
    activity_score = float(row.get("Activity_Score", access_count * update_frequency))
    access_ratio = float(row.get("Access_to_Update_Ratio", access_count / (update_frequency + 1.0)))
    anomaly = float(row.get("Anomaly_Score_Model", row.get("Anomaly_Score", 0.0)))
    integrity = int(row["Integrity_Flag"]) == 1
    rejected = str(row["KYC_Status"]) == "Rejected"
    uncertainty = float(row.get("Uncertainty", 0.0))

    rules = {
        "HighAccess": access_count > thresholds["HighAccess"],
        "FrequentUpdates": update_frequency > thresholds["FrequentUpdates"],
        "HighActivity": activity_score > thresholds["HighActivity"],
        "HighRatio": access_ratio > thresholds["HighRatio"],
        "RejectedKYC": rejected,
        "IntegrityViolation": integrity,
        "MLAnomaly": anomaly > 0.32,
        "HighUncertainty": uncertainty > 0.6,
        "Suspicious_A": access_count > thresholds["HighAccess"] and update_frequency > thresholds["FrequentUpdates"],
        "Suspicious_B": anomaly > 0.32 and integrity,
        "Suspicious_C": rejected and anomaly > 0.32,
    }
    return rules


def compute_risk_score(row: pd.Series, weights: Dict[str, float], uncertainty: float) -> Tuple[float, List[str], bool]:
    thresholds = row["__thresholds__"]
    rules = evaluate_rules(row, thresholds)

    reasons: List[str] = []
    
    # Get ML anomaly score (most important signal)
    ml_anomaly = float(row.get("Anomaly_Score_Model", row.get("Anomaly_Score", 0.0)))
    
    # Base risk: ML anomaly score with 90% weight for good detection
    # Map [0,1] anomaly to [0,10] scale
    base_risk = ml_anomaly * 10.0  
    
    # Rule-based additional bonus (10% weight, max 1.0)
    rule_risk = 0.0
    
    if rules["RejectedKYC"]:
        rule_risk += 0.3
        reasons.append("Rejected KYC")
    
    if rules["IntegrityViolation"]:
        rule_risk += 0.3
        reasons.append("Integrity Violation")
    
    if rules["HighAccess"]:
        rule_risk += 0.15
        reasons.append("High Access")
    
    if rules["FrequentUpdates"]:
        rule_risk += 0.15
        reasons.append("Frequent Updates")
    
    if rules.get("HighActivity"):
        rule_risk += 0.07
        reasons.append("High Activity")
    
    if rules.get("HighRatio"):
        rule_risk += 0.07
        reasons.append("High Access-to-Update Ratio")
    
    # Cap rule_risk to 1.0 maximum
    rule_risk = min(rule_risk, 1.0)
    
    # Combine: ML-driven base + minimal rules boost
    final_risk = base_risk + (rule_risk * 0.1)
    
    # Adjust for uncertainty realistically
    if float(uncertainty) > 0.7:
        final_risk = final_risk * 1.06
    elif float(uncertainty) < 0.3:
        final_risk = final_risk * 0.97
    
    # Cap at 10.0
    final_risk = min(float(final_risk), 10.0)
    
    # Moderate high risk flag
    high_risk_override = rules["IntegrityViolation"] and ml_anomaly > 0.5
    if high_risk_override:
        final_risk = max(final_risk, 7.8)
        if "HIGH RISK OVERRIDE" not in reasons:
            reasons.append("HIGH RISK OVERRIDE")
    
    # Combined suspicious flags
    suspicious = rules["Suspicious_A"] or rules["Suspicious_B"] or rules["Suspicious_C"] or high_risk_override
    
    return float(final_risk), reasons, suspicious


def compute_confidence(row: pd.Series, reasons: List[str]) -> float:
    uncertainty = float(row["Uncertainty"])
    triggered = len(reasons)
    total_rules = 5.0
    rule_agreement = triggered / total_rules
    confidence = (1.0 - uncertainty) + rule_agreement
    return float(np.clip(confidence / 2.0, 0.0, 1.0))


def generate_audit_results(df: pd.DataFrame, k: float = 1.0, n_models: int = 5) -> Tuple[pd.DataFrame, Dict[str, object]]:
    df = load_data() if df is None else df.copy()
    engineered = feature_engineering(df)
    models = train_ensemble_model(engineered, n_models=n_models)
    scored = compute_anomaly_and_uncertainty(engineered, models)
    thresholds = compute_dynamic_thresholds(df, k=k)

    weights = {
        "HighAccess": 1.0,
        "FrequentUpdates": 1.0,
        "HighActivity": 0.5,
        "HighRatio": 0.5,
        "RejectedKYC": 3.0,
        "IntegrityViolation": 2.5,
        "MLAnomaly": 2.0,
        "HighUncertainty": 0.35,
        "HighRiskOverride": 9.5,
    }

    results: List[Dict[str, object]] = []
    for _, row in scored.iterrows():
        row = row.copy()
        row["__thresholds__"] = thresholds
        risk_score, reasons, suspicious = compute_risk_score(row, weights, float(row["Uncertainty"]))
        confidence = compute_confidence(row, reasons)

        if confidence < 0.5:
            reasons.append(f"Low Confidence ({confidence:.2f})")

        if not reasons:
            reasons.append("No strong rule violations detected")

        reason_details = []
        if float(row["Access_Count"]) > thresholds["HighAccess"]:
            reason_details.append(f"Access_Count {float(row['Access_Count']):.2f} > threshold {thresholds['HighAccess']:.2f}")
        if float(row["Update_Frequency"]) > thresholds["FrequentUpdates"]:
            reason_details.append(f"Update_Frequency {float(row['Update_Frequency']):.2f} > threshold {thresholds['FrequentUpdates']:.2f}")
        if float(row.get("Activity_Score", 0.0)) > thresholds["HighActivity"]:
            reason_details.append(f"Activity_Score {float(row['Activity_Score']):.2f} > threshold {thresholds['HighActivity']:.2f}")
        if float(row.get("Access_to_Update_Ratio", 0.0)) > thresholds["HighRatio"]:
            reason_details.append(f"Access_to_Update_Ratio {float(row['Access_to_Update_Ratio']):.2f} > threshold {thresholds['HighRatio']:.2f}")
        if str(row["KYC_Status"]) == "Rejected":
            reason_details.append("KYC status is Rejected")
        if int(row["Integrity_Flag"]) == 1:
            reason_details.append("Integrity flag indicates a violation")
        if float(row["Anomaly_Score_Model"]) > 0.5:
            reason_details.append(f"ML anomaly score {float(row['Anomaly_Score_Model']):.2f} > 0.50")
        if float(row["Uncertainty"]) > 0.6:
            reason_details.append(f"Model uncertainty {float(row['Uncertainty']):.2f} is high")

        if reason_details:
            reasons.extend(reason_details)

        result_row = {
            "User_ID": int(row["User_ID"]),
            "Risk_Score": round(risk_score, 4),
            "Confidence": round(confidence, 4),
            "Uncertainty": round(float(row["Uncertainty"]), 4),
            "Reasons": "; ".join(dict.fromkeys(reasons)),
            "Suspicious": bool(suspicious),
        }
        results.append(result_row)

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_PATH, index=False)

    leaves = [
        hashlib.sha256(
            f"{row['User_ID']}-{row['Risk_Score']}-{row['Confidence']}-{row['Uncertainty']}-{row['Reasons']}-{row['Suspicious']}".encode()
        ).hexdigest()
        for _, row in results_df.iterrows()
    ]
    tree = build_merkle_tree(leaves)
    merkle_root = get_merkle_root(tree)

    with open(MERKLE_ROOT_PATH, "w", encoding="utf-8") as f:
        f.write(merkle_root)

    proofs = {str(i): get_proof(tree, i) for i in range(len(leaves))}
    with open(PROOFS_PATH, "w", encoding="utf-8") as f:
        json.dump(proofs, f, indent=2)

    tx_hash = None
    if store_root_on_chain is not None:
        try:
            tx_hash = store_root_on_chain(merkle_root)
        except (OSError, ValueError, RuntimeError):
            tx_hash = None
    if tx_hash:
        with open(TX_HASH_PATH, "w", encoding="utf-8") as f:
            f.write(tx_hash)

    metadata = {
        "thresholds": thresholds,
        "merkle_root": merkle_root,
        "tx_hash": tx_hash,
        "proofs": proofs,
        "models": models,
        "engineered_df": scored,
        "leaves": leaves,
        "tree": tree,
    }
    return results_df, metadata


def simulate_what_if(df: pd.DataFrame, user_id: int, updates: Dict[str, object], k: float = 1.0, n_models: int = 5) -> Dict[str, object]:
    working = df.copy()
    mask = working["User_ID"] == int(user_id)
    if not mask.any():
        raise ValueError(f"User_ID {user_id} not found")

    for key, value in updates.items():
        if key in working.columns:
            working.loc[mask, key] = value

    simulated_results, metadata = generate_audit_results(working, k=k, n_models=n_models)
    simulated_row = simulated_results[simulated_results["User_ID"] == int(user_id)].iloc[0].to_dict()
    return {
        "results_df": simulated_results,
        "row": simulated_row,
        "metadata": metadata,
    }


def compute_record_proof(results_df: pd.DataFrame, user_id: int) -> Dict[str, object]:
    leaves = [
        hashlib.sha256(
            f"{row['User_ID']}-{row['Risk_Score']}-{row['Confidence']}-{row['Uncertainty']}-{row['Reasons']}-{row['Suspicious']}".encode()
        ).hexdigest()
        for _, row in results_df.iterrows()
    ]
    tree = build_merkle_tree(leaves)
    root = get_merkle_root(tree)
    idx = int(results_df.index[results_df["User_ID"] == user_id][0])
    proof = get_proof(tree, idx)
    return {
        "leaf": leaves[idx],
        "proof": proof,
        "root": root,
        "index": idx,
    }