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


DATA_PATH = os.path.join("datasets", "kyc_openstack_with_anomaly_scores.csv")
IFOREST_PATH = os.path.join("datasets", "kyc_openstack_with_iforest.csv")
RESULTS_PATH = os.path.join("datasets", "audit_results.csv")
MERKLE_ROOT_PATH = os.path.join("datasets", "merkle_root.txt")
PROOFS_PATH = os.path.join("datasets", "merkle_proofs.json")
TX_HASH_PATH = os.path.join("datasets", "tx_hash.txt")


def _numeric_col(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype=float)


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["User_ID"] = df["User_ID"].astype(str).str.strip()
    df["Face_Confidence"] = _numeric_col(df, "Face_Confidence", 0.0)
    df["Name_Match_Confidence"] = _numeric_col(df, "Name_Match_Confidence", 0.0)
    df["Is_Aadhaar_Masked_Binary"] = (
        df.get("Is_Aadhaar_Masked", "yes").astype(str).str.strip().str.lower().isin(["yes", "true", "1"])
    ).astype(int)

    kyc_map = {"Rejected": 1.0, "Pending": 0.5, "Verified": 0.0, "Approved": 0.0}
    df["KYC_Status_Num"] = df.get("KYC_Status", "Verified").astype(str).map(kyc_map).fillna(0.0)

    token_count = _numeric_col(df, "Token_Count", 0.0)
    has_error = _numeric_col(df, "Has_Error", 0.0)
    has_warn = _numeric_col(df, "Has_Warn", 0.0)
    has_exception = _numeric_col(df, "Has_Exception", 0.0)
    has_timeout = _numeric_col(df, "Has_Timeout", 0.0)
    has_auth = _numeric_col(df, "Has_Auth", 0.0)

    if "Access_Count" in df.columns:
        df["Access_Count"] = _numeric_col(df, "Access_Count", 0.0)
    else:
        df["Access_Count"] = (
            (token_count * 0.8)
            + (has_error * 12.0)
            + (has_exception * 15.0)
            + (has_timeout * 10.0)
            + (has_auth * 8.0)
        ).clip(lower=0.0)

    if "Update_Frequency" in df.columns:
        df["Update_Frequency"] = _numeric_col(df, "Update_Frequency", 0.0)
    else:
        df["Update_Frequency"] = (
            (has_warn * 3.0)
            + (has_error * 4.0)
            + (has_exception * 5.0)
            + (token_count / 12.0)
        ).clip(lower=0.0)

    if "Integrity_Flag" in df.columns:
        df["Integrity_Flag"] = _numeric_col(df, "Integrity_Flag", 0.0).astype(int)
    else:
        df["Integrity_Flag"] = (
            (df["KYC_Status"].astype(str).str.strip().eq("Rejected"))
            | ((df["Is_Aadhaar_Masked_Binary"] == 0) & (df["KYC_Status_Num"] >= 0.5))
        ).astype(int)
    if "Cloud_Anomaly_Score" in df.columns:
        df["Cloud_Anomaly_Score"] = pd.to_numeric(df["Cloud_Anomaly_Score"], errors="coerce").fillna(0.0)
    elif "Anomaly_Score" in df.columns:
        df["Cloud_Anomaly_Score"] = pd.to_numeric(df["Anomaly_Score"], errors="coerce").fillna(0.0)
    else:
        df["Cloud_Anomaly_Score"] = 0.0

    if "Cloud_Anomaly_Prior" in df.columns:
        df["Cloud_Anomaly_Prior"] = pd.to_numeric(df["Cloud_Anomaly_Prior"], errors="coerce").fillna(0.0)
    else:
        df["Cloud_Anomaly_Prior"] = pd.Series(df["Cloud_Anomaly_Score"]).rank(method="average", pct=True).astype(float)

    if os.path.exists(IFOREST_PATH):
        iforest_columns = pd.read_csv(IFOREST_PATH, nrows=0).columns.tolist()
        if_df = pd.read_csv(IFOREST_PATH, usecols=[c for c in ["User_ID", "IF_Anomaly_Score", "anomaly"] if c in iforest_columns])
        if_df.columns = if_df.columns.str.strip()
        if "User_ID" in if_df.columns:
            if_df["User_ID"] = if_df["User_ID"].astype(str).str.strip()
            if "IF_Anomaly_Score" in if_df.columns:
                if_df["IF_Anomaly_Score"] = pd.to_numeric(if_df["IF_Anomaly_Score"], errors="coerce").fillna(0.0)
            if "anomaly" in if_df.columns:
                if_df["IF_Anomaly_Label"] = (pd.to_numeric(if_df["anomaly"], errors="coerce").fillna(1).astype(int) == -1).astype(int)
            merge_cols = [c for c in ["User_ID", "IF_Anomaly_Score", "IF_Anomaly_Label"] if c in if_df.columns]
            df = df.merge(if_df[merge_cols], on="User_ID", how="left")

    if "IF_Anomaly_Score" not in df.columns:
        df["IF_Anomaly_Score"] = 0.0
    else:
        df["IF_Anomaly_Score"] = pd.to_numeric(df["IF_Anomaly_Score"], errors="coerce").fillna(0.0)
    if "IF_Anomaly_Label" not in df.columns:
        df["IF_Anomaly_Label"] = 0
    else:
        df["IF_Anomaly_Label"] = pd.to_numeric(df["IF_Anomaly_Label"], errors="coerce").fillna(0).astype(int)

    # Compatibility alias for legacy modules.
    df["Anomaly_Score"] = df["Cloud_Anomaly_Score"]
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()

    # Preserve raw values for dynamic-rule evaluation.
    engineered["Raw_Access_Count"] = engineered["Access_Count"]
    engineered["Raw_Update_Frequency"] = engineered["Update_Frequency"]
    engineered["Raw_Face_Confidence"] = engineered["Face_Confidence"]
    engineered["Raw_Name_Match_Confidence"] = engineered["Name_Match_Confidence"]
    engineered["Raw_Cloud_Anomaly_Prior"] = engineered["Cloud_Anomaly_Prior"]
    engineered["Raw_KYC_Status_Num"] = engineered["KYC_Status_Num"]
    
    # Basic ratios
    engineered["Access_to_Update_Ratio"] = engineered["Access_Count"] / (engineered["Update_Frequency"] + 1.0)
    engineered["Activity_Score"] = engineered["Access_Count"] * engineered["Update_Frequency"]
    
    # KYC risk encoding (higher risk for rejected/pending)
    engineered["KYC_Risk"] = engineered["KYC_Status_Num"]
    
    # Integrity and behavioral composites
    engineered["Integrity_Impact"] = engineered["Integrity_Flag"] * engineered["Cloud_Anomaly_Prior"]
    engineered["Behavior_Anomaly_Composite"] = (engineered["Activity_Score"] + 1.0) * (engineered["Cloud_Anomaly_Prior"] + 1.0)
    
    # Access intensity (captures both frequency and scale)
    engineered["Access_Intensity"] = np.log1p(engineered["Access_Count"]) * engineered["Update_Frequency"]
    
    # Deviation from mean (detectsoutliers better)
    engineered["Access_Deviation"] = np.abs(engineered["Access_Count"] - engineered["Access_Count"].mean()) / (engineered["Access_Count"].std() + 1e-6)
    engineered["Update_Deviation"] = np.abs(engineered["Update_Frequency"] - engineered["Update_Frequency"].mean()) / (engineered["Update_Frequency"].std() + 1e-6)
    engineered["Low_Confidence_Signal"] = 1.0 - ((engineered["Face_Confidence"] + engineered["Name_Match_Confidence"]) / 2.0)
    engineered["Masking_Risk"] = (1.0 - engineered["Is_Aadhaar_Masked_Binary"]) * engineered["KYC_Risk"]
    
    # Normalize all numeric columns
    scaler = StandardScaler()
    numeric_cols = [
        "Access_Count",
        "Update_Frequency",
        "Integrity_Flag",
        "Cloud_Anomaly_Prior",
        "Access_to_Update_Ratio",
        "Activity_Score",
        "KYC_Risk",
        "Integrity_Impact",
        "Behavior_Anomaly_Composite",
        "Access_Intensity",
        "Access_Deviation",
        "Update_Deviation",
        "Face_Confidence",
        "Name_Match_Confidence",
        "Is_Aadhaar_Masked_Binary",
        "KYC_Status_Num",
        "Low_Confidence_Signal",
        "Masking_Risk",
    ]
    engineered[numeric_cols] = scaler.fit_transform(engineered[numeric_cols])
    return engineered


def train_ensemble_model(df: pd.DataFrame, n_models: int = 5) -> List[IsolationForest]:
    feature_cols = [
        "Access_Count",
        "Update_Frequency",
        "Integrity_Flag",
        "Cloud_Anomaly_Prior",
        "Access_to_Update_Ratio",
        "Activity_Score",
        "KYC_Risk",
        "Integrity_Impact",
        "Behavior_Anomaly_Composite",
        "Access_Intensity",
        "Access_Deviation",
        "Update_Deviation",
        "Face_Confidence",
        "Name_Match_Confidence",
        "Is_Aadhaar_Masked_Binary",
        "KYC_Status_Num",
        "Low_Confidence_Signal",
        "Masking_Risk",
    ]

    base_contamination = float(np.clip((df["Raw_Cloud_Anomaly_Prior"] >= 0.97).mean(), 0.01, 0.08))
    models: List[IsolationForest] = []
    for i in range(n_models):
        # Dynamic contamination around calibrated anomaly prior prevalence.
        multiplier = 0.8 + (0.1 * i)
        contamination = float(np.clip(base_contamination * multiplier, 0.01, 0.10))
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
        "Cloud_Anomaly_Prior",
        "Access_to_Update_Ratio",
        "Activity_Score",
        "KYC_Risk",
        "Integrity_Impact",
        "Behavior_Anomaly_Composite",
        "Access_Intensity",
        "Access_Deviation",
        "Update_Deviation",
        "Face_Confidence",
        "Name_Match_Confidence",
        "Is_Aadhaar_Masked_Binary",
        "KYC_Status_Num",
        "Low_Confidence_Signal",
        "Masking_Risk",
    ]
    score_matrix = []
    for model in models:
        raw_scores = -model.score_samples(df[feature_cols])
        score_matrix.append(raw_scores)

    score_matrix_np = np.vstack(score_matrix)
    mean_scores = score_matrix_np.mean(axis=0)
    std_scores = score_matrix_np.std(axis=0)

    df = df.copy()
    
    # Combine ensemble anomaly score with cloud autoencoder prior.
    # Blend learned ensemble score with calibrated cloud prior.
    normalized_ensemble = _normalize_series(mean_scores)
    if "IF_Anomaly_Score" in df.columns and float(pd.Series(df["IF_Anomaly_Score"]).abs().sum()) > 0:
        normalized_original = _normalize_series(df["IF_Anomaly_Score"].values)
        ensemble_weight = 0.20
        original_weight = 0.80
    else:
        normalized_original = _normalize_series(df["Cloud_Anomaly_Prior"].values)
        ensemble_weight = 0.55
        original_weight = 0.45
    
    df["Anomaly_Score_Model"] = (normalized_ensemble * ensemble_weight + normalized_original * original_weight)
    df["Uncertainty"] = _normalize_series(std_scores)
    
    return df


def compute_dynamic_thresholds(df: pd.DataFrame, k: float = 1.0) -> Dict[str, float]:
    # Use stricter thresholds based on percentiles rather than simple mean+std
    activity_score = pd.to_numeric(df["Access_Count"], errors="coerce").fillna(0.0) * pd.to_numeric(df["Update_Frequency"], errors="coerce").fillna(0.0)
    access_to_update_ratio = pd.to_numeric(df["Access_Count"], errors="coerce").fillna(0.0) / (pd.to_numeric(df["Update_Frequency"], errors="coerce").fillna(0.0) + 1.0)
    
    # Use percentile-based thresholds (75th percentile) for better discrimination
    percentile = int(np.clip(70 + (10 * k), 70, 90))
    return {
        "HighAccess": float(np.percentile(df["Access_Count"], percentile)),
        "FrequentUpdates": float(np.percentile(df["Update_Frequency"], percentile)),
        "HighActivity": float(np.percentile(activity_score, percentile)),
        "HighRatio": float(np.percentile(access_to_update_ratio, percentile)),
        "HighAnomalyPrior": float(np.percentile(df["Cloud_Anomaly_Prior"], 97)),
        "LowFaceConfidence": float(np.percentile(df["Face_Confidence"], 15)),
        "LowNameMatchConfidence": float(np.percentile(df["Name_Match_Confidence"], 15)),
    }


def evaluate_rules(row: pd.Series, thresholds: Dict[str, float]) -> Dict[str, bool]:
    access_count = float(row.get("Raw_Access_Count", row["Access_Count"]))
    update_frequency = float(row.get("Raw_Update_Frequency", row["Update_Frequency"]))
    activity_score = float(row.get("Activity_Score", access_count * update_frequency))
    access_ratio = float(row.get("Access_to_Update_Ratio", access_count / (update_frequency + 1.0)))
    anomaly = float(
        row.get(
            "Anomaly_Score_Model",
            row.get(
                "IF_Anomaly_Score",
                row.get(
                    "Raw_Cloud_Anomaly_Prior",
                    row.get("Cloud_Anomaly_Prior", row.get("Cloud_Anomaly_Score", row.get("Anomaly_Score", 0.0))),
                ),
            ),
        )
    )
    integrity = int(row["Integrity_Flag"]) == 1
    rejected = str(row["KYC_Status"]) == "Rejected"
    uncertainty = float(row.get("Uncertainty", 0.0))
    face_conf = float(row.get("Raw_Face_Confidence", row.get("Face_Confidence", 0.0)))
    name_conf = float(row.get("Raw_Name_Match_Confidence", row.get("Name_Match_Confidence", 0.0)))
    is_masked = int(row.get("Is_Aadhaar_Masked_Binary", 1)) == 1
    kyc_risk = float(row.get("Raw_KYC_Status_Num", row.get("KYC_Status_Num", 0.0)))

    rules = {
        "HighAccess": access_count > thresholds["HighAccess"],
        "FrequentUpdates": update_frequency > thresholds["FrequentUpdates"],
        "HighActivity": activity_score > thresholds["HighActivity"],
        "HighRatio": access_ratio > thresholds["HighRatio"],
        "RejectedKYC": rejected,
        "IntegrityViolation": integrity,
        "MLAnomaly": anomaly > thresholds["HighAnomalyPrior"],
        "HighUncertainty": uncertainty > 0.6,
        "LowFaceConfidence": face_conf < thresholds["LowFaceConfidence"],
        "LowNameMatchConfidence": name_conf < thresholds["LowNameMatchConfidence"],
        "UnmaskedRisk": (not is_masked) and kyc_risk >= 0.5,
        "Suspicious_A": access_count > thresholds["HighAccess"] and update_frequency > thresholds["FrequentUpdates"],
        "Suspicious_B": anomaly > thresholds["HighAnomalyPrior"] and integrity,
        "Suspicious_C": rejected and anomaly > thresholds["HighAnomalyPrior"],
    }
    return rules


def compute_risk_score(row: pd.Series, weights: Dict[str, float], uncertainty: float) -> Tuple[float, List[str], bool]:
    thresholds = row["__thresholds__"]
    rules = evaluate_rules(row, thresholds)

    reasons: List[str] = []
    
    # Get ML anomaly score (most important signal)
    ml_anomaly = float(
        row.get(
            "Anomaly_Score_Model",
            row.get("IF_Anomaly_Score", row.get("Cloud_Anomaly_Prior", row.get("Cloud_Anomaly_Score", row.get("Anomaly_Score", 0.0)))),
        )
    )
    
    # Base risk: emphasize the upper tail of anomaly scores to reduce false positives.
    anomaly_floor = max(0.20, float(thresholds.get("HighAnomalyPrior", 0.9)) * 0.35)
    base_risk = float(np.clip((ml_anomaly - anomaly_floor) / max(1.0 - anomaly_floor, 1e-6), 0.0, 1.0) * 9.2)

    rule_weight_map = {
        "RejectedKYC": (weights.get("RejectedKYC", 2.2), "Rejected KYC"),
        "IntegrityViolation": (weights.get("IntegrityViolation", 2.0), "Integrity Violation"),
        "HighAccess": (weights.get("HighAccess", 1.1), "High Access"),
        "FrequentUpdates": (weights.get("FrequentUpdates", 1.1), "Frequent Updates"),
        "HighActivity": (weights.get("HighActivity", 0.8), "High Activity"),
        "HighRatio": (weights.get("HighRatio", 0.8), "High Access-to-Update Ratio"),
        "LowFaceConfidence": (weights.get("LowFaceConfidence", 1.2), "Low Face Confidence"),
        "LowNameMatchConfidence": (weights.get("LowNameMatchConfidence", 1.2), "Low Name-Match Confidence"),
        "UnmaskedRisk": (weights.get("UnmaskedRisk", 0.9), "Unmasked Aadhaar with elevated KYC risk"),
        "MLAnomaly": (weights.get("MLAnomaly", 1.5), "Elevated ML anomaly prior"),
    }

    rule_score = 0.0
    max_rule_score = 0.0
    for rule_name, (weight, reason) in rule_weight_map.items():
        max_rule_score += weight
        if rules.get(rule_name, False):
            rule_score += weight
            reasons.append(reason)

    # Keep rules influential for explanations, but prevent overwhelming the learned score.
    normalized_rule_risk = (rule_score / max(max_rule_score, 1e-6)) * 0.7
    final_risk = base_risk + normalized_rule_risk
    
    # Adjust for uncertainty realistically
    if float(uncertainty) > 0.7:
        final_risk = final_risk * 1.03
    elif float(uncertainty) < 0.3:
        final_risk = final_risk * 0.99
    
    # Cap at 10.0
    final_risk = min(float(final_risk), 10.0)
    
    # Moderate high risk flag
    high_risk_override = rules["IntegrityViolation"] and (ml_anomaly > float(thresholds.get("HighAnomalyPrior", 0.9)))
    if high_risk_override:
        final_risk = max(final_risk, 7.2)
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


def compute_field_contributions(row: pd.Series, thresholds: Dict[str, float]) -> Dict[str, float]:
    """Create a readable per-field risk contribution summary."""
    contributions: Dict[str, float] = {}

    anomaly_prior = float(row.get("Anomaly_Score_Model", row.get("IF_Anomaly_Score", row.get("Cloud_Anomaly_Prior", 0.0))))
    contributions["IF_Anomaly_Score"] = round(anomaly_prior * 5.0, 4)
    contributions["Cloud_Anomaly_Prior"] = round(float(row.get("Cloud_Anomaly_Prior", 0.0)) * 2.0, 4)
    contributions["Access_Count"] = round(max(0.0, float(row.get("Raw_Access_Count", row.get("Access_Count", 0.0))) - thresholds["HighAccess"]) / max(thresholds["HighAccess"], 1.0) * 1.6, 4)
    contributions["Update_Frequency"] = round(max(0.0, float(row.get("Raw_Update_Frequency", row.get("Update_Frequency", 0.0))) - thresholds["FrequentUpdates"]) / max(thresholds["FrequentUpdates"], 1.0) * 1.3, 4)
    contributions["Integrity_Flag"] = round(float(row.get("Integrity_Flag", 0)) * 1.5, 4)
    contributions["Face_Confidence"] = round(max(0.0, thresholds["LowFaceConfidence"] - float(row.get("Raw_Face_Confidence", row.get("Face_Confidence", 1.0)))) * 2.5, 4)
    contributions["Name_Match_Confidence"] = round(max(0.0, thresholds["LowNameMatchConfidence"] - float(row.get("Raw_Name_Match_Confidence", row.get("Name_Match_Confidence", 1.0)))) * 2.5, 4)
    contributions["Is_Aadhaar_Masked"] = round(0.8 if str(row.get("Is_Aadhaar_Masked", "yes")).strip().lower() in {"no", "false", "0"} else 0.0, 4)
    contributions["KYC_Status"] = round(float(row.get("Raw_KYC_Status_Num", row.get("KYC_Status_Num", 0.0))) * 2.2, 4)

    return dict(sorted(contributions.items(), key=lambda item: item[1], reverse=True))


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
        "LowFaceConfidence": 1.2,
        "LowNameMatchConfidence": 1.2,
        "UnmaskedRisk": 1.0,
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
        raw_access = float(row.get("Raw_Access_Count", row["Access_Count"]))
        raw_update = float(row.get("Raw_Update_Frequency", row["Update_Frequency"]))
        raw_face = float(row.get("Raw_Face_Confidence", row.get("Face_Confidence", 0.0)))
        raw_name = float(row.get("Raw_Name_Match_Confidence", row.get("Name_Match_Confidence", 0.0)))

        if raw_access > thresholds["HighAccess"]:
            reason_details.append(f"Access_Count {raw_access:.2f} > threshold {thresholds['HighAccess']:.2f}")
        if raw_update > thresholds["FrequentUpdates"]:
            reason_details.append(f"Update_Frequency {raw_update:.2f} > threshold {thresholds['FrequentUpdates']:.2f}")
        if float(row.get("Activity_Score", 0.0)) > thresholds["HighActivity"]:
            reason_details.append(f"Activity_Score {float(row['Activity_Score']):.2f} > threshold {thresholds['HighActivity']:.2f}")
        if float(row.get("Access_to_Update_Ratio", 0.0)) > thresholds["HighRatio"]:
            reason_details.append(f"Access_to_Update_Ratio {float(row['Access_to_Update_Ratio']):.2f} > threshold {thresholds['HighRatio']:.2f}")
        if raw_face < thresholds["LowFaceConfidence"]:
            reason_details.append(f"Face_Confidence {raw_face:.2f} < threshold {thresholds['LowFaceConfidence']:.2f}")
        if raw_name < thresholds["LowNameMatchConfidence"]:
            reason_details.append(f"Name_Match_Confidence {raw_name:.2f} < threshold {thresholds['LowNameMatchConfidence']:.2f}")
        if str(row["KYC_Status"]) == "Rejected":
            reason_details.append("KYC status is Rejected")
        if int(row["Integrity_Flag"]) == 1:
            reason_details.append("Integrity flag indicates a violation")
        if float(row["Anomaly_Score_Model"]) > thresholds["HighAnomalyPrior"]:
            reason_details.append(f"ML anomaly score {float(row['Anomaly_Score_Model']):.2f} > dynamic threshold {thresholds['HighAnomalyPrior']:.2f}")
        if float(row["Uncertainty"]) > 0.6:
            reason_details.append(f"Model uncertainty {float(row['Uncertainty']):.2f} is high")

        if reason_details:
            reasons.extend(reason_details)

        result_row = {
            "User_ID": str(row["User_ID"]),
            "Risk_Score": round(risk_score, 4),
            "Confidence": round(confidence, 4),
            "Uncertainty": round(float(row["Uncertainty"]), 4),
            "Reasons": "; ".join(dict.fromkeys(reasons)),
            "Suspicious": bool(suspicious),
            "Contribution_Summary": json.dumps(compute_field_contributions(row, thresholds), ensure_ascii=True),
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


def simulate_what_if(df: pd.DataFrame, user_id: str, updates: Dict[str, object], k: float = 1.0, n_models: int = 5) -> Dict[str, object]:
    working = df.copy()
    user_id = str(user_id)
    working["User_ID"] = working["User_ID"].astype(str).str.strip()
    mask = working["User_ID"].astype(str) == user_id
    if not mask.any():
        raise ValueError(f"User_ID {user_id} not found")

    for key, value in updates.items():
        if key in working.columns:
            working.loc[mask, key] = value

    # Keep derived KYC fields aligned with what-if inputs.
    if "Is_Aadhaar_Masked" in working.columns:
        working["Is_Aadhaar_Masked_Binary"] = (
            working["Is_Aadhaar_Masked"].astype(str).str.strip().str.lower().isin(["yes", "true", "1"])
        ).astype(int)

    if "KYC_Status" in working.columns:
        kyc_map = {"Rejected": 1.0, "Pending": 0.5, "Verified": 0.0, "Approved": 0.0}
        working["KYC_Status_Num"] = working["KYC_Status"].astype(str).map(kyc_map).fillna(0.0)

    simulated_results, metadata = generate_audit_results(working, k=k, n_models=n_models)
    simulated_row = simulated_results[simulated_results["User_ID"].astype(str) == user_id].iloc[0].to_dict()
    return {
        "results_df": simulated_results,
        "row": simulated_row,
        "metadata": metadata,
    }


def compute_record_proof(results_df: pd.DataFrame, user_id: str) -> Dict[str, object]:
    leaves = [
        hashlib.sha256(
            f"{row['User_ID']}-{row['Risk_Score']}-{row['Confidence']}-{row['Uncertainty']}-{row['Reasons']}-{row['Suspicious']}".encode()
        ).hexdigest()
        for _, row in results_df.iterrows()
    ]
    tree = build_merkle_tree(leaves)
    root = get_merkle_root(tree)
    user_id = str(user_id)
    idx = int(results_df.index[results_df["User_ID"].astype(str) == user_id][0])
    proof = get_proof(tree, idx)
    return {
        "leaf": leaves[idx],
        "proof": proof,
        "root": root,
        "index": idx,
    }