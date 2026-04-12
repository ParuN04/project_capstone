import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from audit_pipeline.uansa_engine import generate_audit_results


def main():
    results_df, metadata = generate_audit_results(None, k=1.0, n_models=5)
    results_df.to_csv("datasets/audit_results.csv", index=False)
    results_df.to_csv("datasets/audit_snapshot.csv", index=False)
    print("Audit completed")
    print("Merkle Root:", metadata["merkle_root"])
    print("Transaction sent:", metadata["tx_hash"])


if __name__ == "__main__":
    main()
