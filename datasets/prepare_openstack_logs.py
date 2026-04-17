import io
import os
import re
import tarfile
import time

import numpy as np
import pandas as pd
import requests


OPENSTACK_TAR_URL = "https://zenodo.org/records/3227177/files/OpenStack.tar.gz?download=1"
RAW_TXT_PATH = os.path.join("datasets", "openstack_raw.log")
OUTPUT_PATH = os.path.join("datasets", "openstack_logs_10k.csv")
TARGET_ROWS = 10_000
RANDOM_STATE = 42
MAX_LOGS_PER_ENTITY = 120
MIN_UNIQUE_ENTITY_TARGET = 100

REQ_META_PATTERN = re.compile(
    r"\[(?:req-[^\s\]]+)\s+([0-9a-fA-F\-]{8,})\s+([0-9a-fA-F\-]{8,})"
)
INSTANCE_PATTERN = re.compile(r"\[instance:\s*([0-9a-fA-F\-]{8,})\]")
REQUEST_ID_PATTERN = re.compile(r"\[(req-[0-9a-fA-F\-]+)")


def _download_openstack_archive(max_retries: int = 3) -> bytes:
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(
                OPENSTACK_TAR_URL,
                headers={"User-Agent": "cloud-audit-kyc2/1.0"},
                timeout=180,
            )
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(2 * attempt)
            else:
                raise RuntimeError("Failed to download OpenStack archive after retries") from last_error

    raise RuntimeError("Unexpected download failure")


def _extract_openstack_lines(archive_bytes: bytes) -> pd.DataFrame:
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.lower().endswith(".log")]
        if not members:
            raise RuntimeError("No .log file found inside OpenStack archive")

        records = []
        for member in members:
            file_obj = tar.extractfile(member)
            if file_obj is None:
                continue
            content = file_obj.read().decode("utf-8", errors="replace")
            label = 1 if "abnormal" in member.name.lower() else 0
            source_name = os.path.basename(member.name)

            for raw_line in content.splitlines():
                line = raw_line.strip()
                if not line:
                    continue

                meta_match = REQ_META_PATTERN.search(line)
                primary_id = meta_match.group(1) if meta_match else ""
                secondary_id = meta_match.group(2) if meta_match else ""

                instance_match = INSTANCE_PATTERN.search(line)
                instance_id = instance_match.group(1) if instance_match else ""

                req_match = REQUEST_ID_PATTERN.search(line)
                request_id = req_match.group(1) if req_match else ""

                records.append(
                    {
                        "Log_Line": line,
                        "Label": int(label),
                        "Source_File": source_name,
                        "Primary_ID": primary_id,
                        "Secondary_ID": secondary_id,
                        "Instance_ID": instance_id,
                        "Request_ID": request_id,
                    }
                )

    if not records:
        raise RuntimeError("No non-empty log lines extracted from OpenStack archive")
    return pd.DataFrame(records)


def _pick_entity_id(df: pd.DataFrame) -> tuple[pd.Series, str]:
    secondary = df["Secondary_ID"].fillna("").astype(str)
    instance = df["Instance_ID"].fillna("").astype(str)
    request = df["Request_ID"].fillna("").astype(str)

    if secondary[secondary != ""].nunique() >= MIN_UNIQUE_ENTITY_TARGET:
        return secondary.replace("", np.nan), "Secondary_ID"
    if instance[instance != ""].nunique() >= MIN_UNIQUE_ENTITY_TARGET:
        return instance.replace("", np.nan), "Instance_ID"
    if request[request != ""].nunique() > 0:
        return request.replace("", np.nan), "Request_ID"

    raise RuntimeError("Unable to derive a usable entity identifier from OpenStack logs")


def _cap_per_entity(df: pd.DataFrame, max_per_entity: int) -> pd.DataFrame:
    if df.empty:
        return df
    sampled_parts = []
    for _, grp in df.groupby("Entity_ID", sort=False):
        sampled_parts.append(grp.sample(n=min(len(grp), max_per_entity), random_state=RANDOM_STATE))
    return pd.concat(sampled_parts, ignore_index=True)


def _balanced_sample(df: pd.DataFrame, target_rows: int, max_per_entity: int) -> pd.DataFrame:
    normal_df = df[df["Label"] == 0].copy()
    abnormal_df = df[df["Label"] == 1].copy()

    normal_balanced = _cap_per_entity(normal_df, max_per_entity)
    abnormal_balanced = _cap_per_entity(abnormal_df, max_per_entity)

    if normal_balanced.empty or abnormal_balanced.empty:
        combined = pd.concat([normal_balanced, abnormal_balanced], ignore_index=True)
        return combined.sample(frac=1.0, random_state=RANDOM_STATE).head(target_rows).reset_index(drop=True)

    half = target_rows // 2
    take_normal = min(len(normal_balanced), half)
    take_abnormal = min(len(abnormal_balanced), half)

    normal_take = normal_balanced.sample(n=take_normal, random_state=RANDOM_STATE)
    abnormal_take = abnormal_balanced.sample(n=take_abnormal, random_state=RANDOM_STATE)

    remaining = target_rows - (take_normal + take_abnormal)
    if remaining > 0:
        normal_rest = normal_balanced.drop(normal_take.index)
        abnormal_rest = abnormal_balanced.drop(abnormal_take.index)
        filler_pool = pd.concat([normal_rest, abnormal_rest], ignore_index=True)
        if not filler_pool.empty:
            filler = filler_pool.sample(n=min(remaining, len(filler_pool)), random_state=RANDOM_STATE)
            combined = pd.concat([normal_take, abnormal_take, filler], ignore_index=True)
        else:
            combined = pd.concat([normal_take, abnormal_take], ignore_index=True)
    else:
        combined = pd.concat([normal_take, abnormal_take], ignore_index=True)

    return combined.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)


def _to_features(line: str) -> dict:
    lower = line.lower()
    letters = sum(ch.isalpha() for ch in line)
    digits = sum(ch.isdigit() for ch in line)
    upper = sum(ch.isupper() for ch in line)
    punct = sum((not ch.isalnum()) and (not ch.isspace()) for ch in line)
    tokens = line.split()

    hour_match = re.search(r"\b(\d{2}):(\d{2}):(\d{2})\b", line)
    hour = int(hour_match.group(1)) if hour_match else 0

    return {
        "Log_Line": line,
        "Log_Length": len(line),
        "Token_Count": len(tokens),
        "Digit_Ratio": digits / max(len(line), 1),
        "Upper_Ratio": upper / max(letters, 1),
        "Punctuation_Ratio": punct / max(len(line), 1),
        "Hour": hour,
        "Has_Error": int(any(k in lower for k in ["error", "failed", "fatal", "traceback"])),
        "Has_Warn": int("warn" in lower),
        "Has_Exception": int("exception" in lower),
        "Has_Timeout": int("timeout" in lower),
        "Has_Auth": int(any(k in lower for k in ["auth", "token", "unauthorized", "forbidden"])),
    }


def build_openstack_10k_dataset(target_rows: int = TARGET_ROWS, use_existing: bool = True) -> pd.DataFrame:
    if use_existing and os.path.exists(OUTPUT_PATH):
        existing = pd.read_csv(OUTPUT_PATH)
        required_cols = {"Label", "Source_File", "Entity_ID"}
        if len(existing) >= target_rows and required_cols.issubset(set(existing.columns)):
            return existing.head(target_rows).copy()

    archive_bytes = _download_openstack_archive()
    logs_df = _extract_openstack_lines(archive_bytes)
    entity_series, entity_source = _pick_entity_id(logs_df)
    logs_df["Entity_ID"] = entity_series
    logs_df = logs_df.dropna(subset=["Entity_ID"]).copy()

    balanced_df = _balanced_sample(logs_df, target_rows=target_rows, max_per_entity=MAX_LOGS_PER_ENTITY)
    if balanced_df.empty:
        raise RuntimeError("Balanced OpenStack dataset is empty after per-entity sampling")

    rows = [_to_features(line) for line in balanced_df["Log_Line"].tolist()]
    df = pd.DataFrame(rows)
    df.insert(0, "User_ID", np.arange(len(df), dtype=int))
    df["Entity_ID"] = balanced_df["Entity_ID"].astype(str).values
    df["Entity_ID_Source"] = entity_source
    df["Label"] = balanced_df["Label"].astype(int).values
    df["Source_File"] = balanced_df["Source_File"].astype(str).values
    df["Log_Source"] = "LogHub_OpenStack"
    df["Dataset_DOI"] = "10.5281/zenodo.3227177"

    os.makedirs(os.path.dirname(RAW_TXT_PATH), exist_ok=True)
    with open(RAW_TXT_PATH, "w", encoding="utf-8") as handle:
        handle.write("\n".join(balanced_df["Log_Line"].astype(str).tolist()))

    df.to_csv(OUTPUT_PATH, index=False)
    return df


if __name__ == "__main__":
    out_df = build_openstack_10k_dataset()
    print("Created:", OUTPUT_PATH)
    print("Rows:", len(out_df))
    if "Entity_ID" in out_df.columns:
        print("Unique Entity_ID:", out_df["Entity_ID"].nunique())
    if "Label" in out_df.columns:
        print("Label counts:", out_df["Label"].value_counts().to_dict())
