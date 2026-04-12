from prepare_data import load_and_prepare
from autoencoder_model import build_autoencoder
import numpy as np

X, df, scaler = load_and_prepare()

model = build_autoencoder(X.shape[1])

model.fit(
    X,
    X,
    epochs=25,
    batch_size=64,
    validation_split=0.2
)

reconstructed = model.predict(X)

errors = np.mean((X - reconstructed)**2, axis=1)

df["Anomaly_Score"] = errors

df.to_csv("datasets/kyc_with_anomaly_scores.csv", index=False)

print("Autoencoder training complete")

threshold = errors.mean() + 2 * errors.std()

print("Anomaly threshold:", threshold)