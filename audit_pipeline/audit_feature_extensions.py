import copy
import hashlib
from typing import Dict, List, Tuple

import pandas as pd

from audit_pipeline import neuro_symbolic_reasoner as nsr


def analyze_temporal_patterns(df: pd.DataFrame, spike_threshold: float = 3.0) -> pd.DataFrame:
    temporal_df = df.copy()

    if "Timestamp" not in temporal_df.columns:
        temporal_df["Timestamp"] = pd.date_range(start="2026-01-01", periods=len(temporal_df), freq="h")
    else:
        parsed = pd.to_datetime(temporal_df["Timestamp"], errors="coerce")
        missing_mask = parsed.isna()
        if missing_mask.any():
            fallback = pd.date_range(start="2026-01-01", periods=len(temporal_df), freq="h")
            parsed = parsed.where(~missing_mask, fallback)
        temporal_df["Timestamp"] = parsed

    if "Risk_Score" not in temporal_df.columns:
        temporal_df["Risk_Score"] = 0.0

    temporal_df["Risk_Score"] = pd.to_numeric(temporal_df["Risk_Score"], errors="coerce").fillna(0.0)
    temporal_df["Temporal_Flag"] = "Normal"
    temporal_df["Risk_Trend"] = "Stable"

    for _, group in temporal_df.groupby("User_ID"):
        ordered_group = group.sort_values("Timestamp")
        history = ordered_group["Risk_Score"].tolist()

        sudden_spike = any((history[i] - history[i - 1]) > spike_threshold for i in range(1, len(history)))
        increasing_trend = len(history) > 1 and pd.Series(history).is_monotonic_increasing
        repeated_high_risk = sum(score > 7 for score in history) > 1

        if sudden_spike:
            flag = "Spike"
        elif increasing_trend:
            flag = "Increasing"
        elif repeated_high_risk:
            flag = "Repeated"
        else:
            flag = "Normal"

        trend_summary = (
            f"{history[0]:.2f} → {history[-1]:.2f} "
            f"(min={min(history):.2f}, max={max(history):.2f}, points={len(history)})"
        )

        temporal_df.loc[ordered_group.index, "Temporal_Flag"] = flag
        temporal_df.loc[ordered_group.index, "Risk_Trend"] = trend_summary

    return temporal_df


def generate_merkle_proof(tree: List[List[str]], index: int) -> List[Tuple[str, str]]:
    proof: List[Tuple[str, str]] = []
    current_index = index

    for level in tree[:-1]:
        if current_index % 2 == 0:
            sibling_index = current_index + 1
            direction = "right"
        else:
            sibling_index = current_index - 1
            direction = "left"

        if sibling_index < len(level):
            sibling_hash = level[sibling_index]
        else:
            sibling_hash = level[current_index]

        proof.append((direction, sibling_hash))
        current_index //= 2

    return proof


def verify_merkle_proof(leaf_hash: str, proof: List[Tuple[str, str]], root: str) -> bool:
    current = leaf_hash

    for direction, sibling_hash in proof:
        if direction == "left":
            current = hashlib.sha256((sibling_hash + current).encode()).hexdigest()
        else:
            current = hashlib.sha256((current + sibling_hash).encode()).hexdigest()

    return current == root


def _normalize_reasoner_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    aliases = {
        "anomaly_score": "Anomaly_Score",
        "anomalyScore": "Anomaly_Score",
        "time_delta_minutes": "Time_Delta_Minutes",
        "txn_hour": "Txn_Hour",
        "txn_dayofweek": "Txn_DayOfWeek",
    }
    for src, dst in aliases.items():
        if dst not in out.columns and src in out.columns:
            out[dst] = out[src]

    defaults = {
        "Anomaly_Score": 0.0,
        "Time_Delta_Minutes": 0.0,
        "Txn_Hour": 0,
        "Txn_DayOfWeek": 0,
    }
    for c, v in defaults.items():
        if c not in out.columns:
            out[c] = v

    return out


def _compute_risk_with_existing_logic(row_data: Dict) -> float:
    snapshot = {
        "high_access_users": copy.deepcopy(nsr.high_access_users),
        "frequent_update_users": copy.deepcopy(nsr.frequent_update_users),
        "integrity_users": copy.deepcopy(nsr.integrity_users),
        "rejected_users": copy.deepcopy(nsr.rejected_users),
        "ml_anomaly_users": copy.deepcopy(nsr.ml_anomaly_users),
        "user_reasons": copy.deepcopy(nsr.user_reasons),
        "user_explanations": copy.deepcopy(nsr.user_explanations),
    }

    try:
        nsr.high_access_users.clear()
        nsr.frequent_update_users.clear()
        nsr.integrity_users.clear()
        nsr.rejected_users.clear()
        nsr.ml_anomaly_users.clear()
        nsr.user_reasons.clear()
        nsr.user_explanations.clear()

        scenario_df = pd.DataFrame([row_data])
        scenario_df = _normalize_reasoner_columns(scenario_df)
        nsr.load_facts(scenario_df)
        scenario_scores = nsr.compute_risk_scores()
        user_id = int(row_data["User_ID"])
        return float(scenario_scores.get(user_id, 0.0))
    finally:
        nsr.high_access_users.clear()
        nsr.high_access_users.update(snapshot["high_access_users"])
        nsr.frequent_update_users.clear()
        nsr.frequent_update_users.update(snapshot["frequent_update_users"])
        nsr.integrity_users.clear()
        nsr.integrity_users.update(snapshot["integrity_users"])
        nsr.rejected_users.clear()
        nsr.rejected_users.update(snapshot["rejected_users"])
        nsr.ml_anomaly_users.clear()
        nsr.ml_anomaly_users.update(snapshot["ml_anomaly_users"])
        nsr.user_reasons.clear()
        nsr.user_reasons.update(snapshot["user_reasons"])
        nsr.user_explanations.clear()
        nsr.user_explanations.update(snapshot["user_explanations"])


def generate_counterfactuals(row: pd.Series, risk_threshold: float = 7.0) -> Dict:
    base_row = row.to_dict()
    original_score = _compute_risk_with_existing_logic(base_row)

    candidate_changes = [
        ("KYC_Status", "Approved", "KYC_Status = Approved"),
        ("Anomaly_Score", max(0.0, float(base_row.get("Anomaly_Score", 0.0)) * 0.2), "Reduce Anomaly_Score"),
        ("Access_Count", max(0, min(40, int(base_row.get("Access_Count", 0)) - 20)), "Reduce Access_Count"),
        ("Integrity_Flag", 0, "Integrity_Flag = 0"),
    ]

    scenarios = []

    for feature, updated_value, label in candidate_changes:
        scenario_row = dict(base_row)
        scenario_row[feature] = updated_value
        new_score = _compute_risk_with_existing_logic(scenario_row)
        explanation = (
            f"If {label}, Risk_Score drops from {original_score:.2f} → {new_score:.2f}"
            if new_score < original_score
            else f"If {label}, Risk_Score remains {new_score:.2f}"
        )
        scenarios.append(
            {
                "feature": feature,
                "value": updated_value,
                "change": label,
                "new_risk": float(new_score),
                "explanation": explanation,
            }
        )

    reducing = [s for s in scenarios if s["new_risk"] < risk_threshold]
    if reducing:
        best = sorted(reducing, key=lambda item: item["new_risk"], reverse=True)[0]
        best_explanation = best["explanation"]
    else:
        best = None
        best_explanation = "No single-feature change reduced Risk_Score below threshold"

    return {
        "original_risk": float(original_score),
        "scenarios": scenarios,
        "best_change": best,
        "counterfactual_explanation": best_explanation,
    }