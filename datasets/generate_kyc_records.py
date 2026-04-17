from faker import Faker
import os
import pandas as pd
import random

fake = Faker("en_IN")

OPENSTACK_SCORED_PATH = os.path.join("datasets", "openstack_logs_10k_scored.csv")
KYC_OUTPUT_PATH = os.path.join("datasets", "kyc_records.csv")


def _entity_summary_from_logs() -> pd.DataFrame:
    logs_df = pd.read_csv(OPENSTACK_SCORED_PATH)
    logs_df.columns = logs_df.columns.str.strip()
    if "Entity_ID" not in logs_df.columns:
        raise RuntimeError("Entity_ID missing in openstack_logs_10k_scored.csv")

    logs_df["Entity_ID"] = logs_df["Entity_ID"].astype(str).str.strip()
    logs_df = logs_df[logs_df["Entity_ID"] != ""].copy()
    if logs_df.empty:
        raise RuntimeError("No valid Entity_ID rows found in openstack_logs_10k_scored.csv")

    score_col = "Cloud_Anomaly_Score" if "Cloud_Anomaly_Score" in logs_df.columns else "Anomaly_Score"
    logs_df[score_col] = pd.to_numeric(logs_df.get(score_col, 0.0), errors="coerce").fillna(0.0)

    summary = (
        logs_df.groupby("Entity_ID", as_index=False)
        .agg(
            avg_anomaly_score=(score_col, "mean"),
            max_anomaly_score=(score_col, "max"),
            log_count=("Entity_ID", "size"),
        )
        .sort_values("Entity_ID")
        .reset_index(drop=True)
    )
    summary["anomaly_percentile"] = summary["avg_anomaly_score"].rank(method="average", pct=True)
    return summary


def _pick_doc_number(doc_type: str) -> str:
    if doc_type.startswith("aadhaar"):
        return str(fake.random_number(digits=12, fix_len=True))
    if doc_type == "pan":
        return fake.bothify("?????####?")
    if doc_type.startswith("passport"):
        return fake.bothify("?#######")
    return fake.bothify("???######")


def _risk_profile(percentile: float) -> tuple[str, float, float, float, str]:
    if percentile >= 0.70:
        kyc_status = random.choices(["Verified", "Pending", "Rejected"], weights=[0.20, 0.35, 0.45], k=1)[0]
        ocr_conf = round(random.uniform(0.60, 0.90), 4)
        face_conf = round(random.uniform(0.45, 0.88), 4)
        name_conf = round(random.uniform(0.45, 0.88), 4)
        masked = random.choices(["yes", "no"], weights=[0.25, 0.75], k=1)[0]
    elif percentile >= 0.40:
        kyc_status = random.choices(["Verified", "Pending", "Rejected"], weights=[0.55, 0.30, 0.15], k=1)[0]
        ocr_conf = round(random.uniform(0.72, 0.96), 4)
        face_conf = round(random.uniform(0.62, 0.95), 4)
        name_conf = round(random.uniform(0.62, 0.95), 4)
        masked = random.choices(["yes", "no"], weights=[0.60, 0.40], k=1)[0]
    else:
        kyc_status = random.choices(["Verified", "Pending", "Rejected"], weights=[0.90, 0.08, 0.02], k=1)[0]
        ocr_conf = round(random.uniform(0.86, 0.995), 4)
        face_conf = round(random.uniform(0.82, 0.995), 4)
        name_conf = round(random.uniform(0.83, 0.995), 4)
        masked = random.choices(["yes", "no"], weights=[0.80, 0.20], k=1)[0]
    return kyc_status, ocr_conf, face_conf, name_conf, masked


def generate_kyc_records(n_rows: int | None = None) -> pd.DataFrame:
    entity_df = _entity_summary_from_logs()
    if n_rows is not None and n_rows > 0 and n_rows < len(entity_df):
        entity_df = entity_df.sample(n=n_rows, random_state=42).sort_values("Entity_ID").reset_index(drop=True)

    records = []

    for _, entity_row in entity_df.iterrows():
        doc_type = random.choice([
            "aadhaar_front_top",
            "aadhaar_front_bottom",
            "aadhaar_back",
            "pan",
            "passport_front",
            "voterid_front",
        ])

        document_number = _pick_doc_number(doc_type)

        dob = fake.date_of_birth(minimum_age=18, maximum_age=70)

        kyc_status, ocr_conf, face_conf, name_conf, masked = _risk_profile(float(entity_row["anomaly_percentile"]))

        records.append({
            "User_ID": str(entity_row["Entity_ID"]),
            "Document_Type": doc_type,
            "Document_Number": document_number,
            "Name": fake.name(),
            "DOB": dob,
            "Gender": random.choice(["Male", "Female", "Other"]),
            "Phone": fake.msisdn()[-10:],
            "Email": fake.email(),
            "Address": fake.address(),
            "PIN_Code": fake.postcode(),
            "State": fake.state(),
            "OCR_Confidence": ocr_conf,
            "Face_Confidence": face_conf,
            "Name_Match_Confidence": name_conf,
            "Is_Aadhaar_Masked": masked,
            "KYC_Status": kyc_status,
        })

    df = pd.DataFrame(records)
    df.to_csv(KYC_OUTPUT_PATH, index=False)
    return df


if __name__ == "__main__":
    generate_kyc_records(n_rows=10000)
    print("HyperVerge-style synthetic KYC records generated")