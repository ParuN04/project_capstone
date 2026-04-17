from audit_pipeline.prepare_data import load_and_prepare
from audit_pipeline.autoencoder_model import build_autoencoder
import numpy as np
import pandas as pd

def run_autoencoder_training() -> float:
    X, df, _ = load_and_prepare()

    model = build_autoencoder(X.shape[1])

    model.fit(
        X,
        X,
        epochs=25,
        batch_size=64,
        validation_split=0.2,
    )

    reconstructed = model.predict(X)
    errors = np.mean((X - reconstructed) ** 2, axis=1)

    min_err = float(np.min(errors))
    max_err = float(np.max(errors))
    if np.isclose(max_err, min_err):
        normalized = np.zeros_like(errors)
    else:
        normalized = (errors - min_err) / (max_err - min_err)

    df["Cloud_Reconstruction_Error"] = errors
    df["Cloud_Anomaly_Score"] = normalized
    # Calibrated prior: percentile rank avoids sparse tails from min-max scaling.
    df["Cloud_Anomaly_Prior"] = pd.Series(df["Cloud_Anomaly_Score"]).rank(method="average", pct=True).astype(float)
    df["Anomaly_Score"] = df["Cloud_Anomaly_Score"]
    df.to_csv("datasets/openstack_logs_10k_scored.csv", index=False)

    threshold = float(errors.mean() + 2 * errors.std())
    return threshold


if __name__ == "__main__":
    threshold = run_autoencoder_training()
    print("OpenStack autoencoder training complete")
    print("Cloud anomaly threshold:", threshold)