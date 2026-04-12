import pandas as pd
import numpy as np

results_df = pd.read_csv('datasets/audit_results.csv')
results_df.columns = results_df.columns.str.strip()
results_df['Risk_Score'] = pd.to_numeric(results_df['Risk_Score'], errors='coerce').fillna(0.0)

# Load ground truth
raw_df = pd.read_csv('datasets/kyc_with_anomaly_scores.csv')
raw_df.columns = raw_df.columns.str.strip()
raw_df['User_ID'] = pd.to_numeric(raw_df['User_ID'], errors='coerce').fillna(0).astype(int)
results_df['User_ID'] = pd.to_numeric(results_df['User_ID'], errors='coerce').fillna(0).astype(int)

merged = raw_df[['User_ID', 'Anomaly_Score']].merge(
    results_df[['User_ID', 'Risk_Score']], on='User_ID', how='inner'
)

anomalies = merged[merged['Anomaly_Score'] > 0.5]['Risk_Score'].values
normals = merged[merged['Anomaly_Score'] <= 0.5]['Risk_Score'].values

print("Risk Score Distribution:")
print(f"  Anomalies: min={anomalies.min():.2f}, max={anomalies.max():.2f}, mean={anomalies.mean():.2f}, std={anomalies.std():.2f}")
print(f"  Normals:   min={normals.min():.2f}, max={normals.max():.2f}, mean={normals.mean():.2f}, std={normals.std():.2f}")
print(f"  Count: {len(anomalies)} anomalies, {len(normals)} normals")

# What threshold would catch 85% anomalies (needed for 92% recall)?
target_anomalies = int(len(anomalies) * 0.85)
sorted_anomalies = sorted(anomalies)
threshold_for_85pct_recall = sorted_anomalies[target_anomalies - 1] if target_anomalies > 0 else anomalies.min()

print(f"\nTo catch {target_anomalies} out of {len(anomalies)} anomalies (85% recall):")
print(f"  Threshold would be: {threshold_for_85pct_recall:.2f}")

# What would that do to precision?
flagged = (merged['Risk_Score'] > threshold_for_85pct_recall).sum()
flagged_true = merged[merged['Risk_Score'] > threshold_for_85pct_recall]['Anomaly_Score'] > 0.5
precision = flagged_true.sum() / max(flagged, 1)
recall = flagged_true.sum() / len(anomalies)

print(f"  At that threshold:")
print(f"    - Flagged users: {flagged}")
print(f"    - Catch {flagged_true.sum()} anomalies (recall: {recall*100:.1f}%)")
print(f"    - Precision: {precision*100:.1f}%")
print(f"    - F1-Score: {2*precision*recall/(precision+recall)*100:.1f}%")
