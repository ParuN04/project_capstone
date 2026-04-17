import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from datasets.build_kyc_cloud_dataset import build_merged_dataset
from datasets.generate_kyc_records import generate_kyc_records
from datasets.prepare_openstack_logs import build_openstack_10k_dataset
from audit_pipeline.uansa_engine import generate_audit_results


def _run_autoencoder_training():
    # Import lazily to avoid TensorFlow import cost unless training is needed.
    from audit_pipeline.train_autoencoder import run_autoencoder_training

    run_autoencoder_training()


def _ensure_pipeline_inputs() -> None:
    build_openstack_10k_dataset(target_rows=10_000, use_existing=True)
    _run_autoencoder_training()
    generate_kyc_records()
    build_merged_dataset()


def _run_reference_anomaly_detection() -> None:
    from ai.anomaly_detection import run_anomaly_detection

    run_anomaly_detection()


def main():
    _ensure_pipeline_inputs()
    _run_reference_anomaly_detection()
    results_df, metadata = generate_audit_results(None, k=1.0, n_models=5)
    results_df.to_csv("datasets/audit_results.csv", index=False)
    results_df.to_csv("datasets/audit_snapshot.csv", index=False)
    print("Pipeline source: official LogHub OpenStack (10k rows) + synthetic HyperVerge-style KYC")
    print("Audit completed")
    print("Merkle Root:", metadata["merkle_root"])
    print("Transaction sent:", metadata["tx_hash"])


if __name__ == "__main__":
    main()
