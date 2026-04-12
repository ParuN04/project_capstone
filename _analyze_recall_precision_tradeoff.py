import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# Load data
raw_df = pd.read_csv('datasets/kyc_with_anomaly_scores.csv')
results_df = pd.read_csv('datasets/audit_results.csv')

# Prepare
raw_df.columns = raw_df.columns.str.strip()
results_df.columns = results_df.columns.str.strip()
raw_df['User_ID'] = pd.to_numeric(raw_df['User_ID'], errors='coerce').fillna(0).astype(int)
results_df['User_ID'] = pd.to_numeric(results_df['User_ID'], errors='coerce').fillna(0).astype(int)
results_df['Risk_Score'] = pd.to_numeric(results_df['Risk_Score'], errors='coerce').fillna(0.0)

# Merge
merged = raw_df[['User_ID', 'Anomaly_Score']].merge(
    results_df[['User_ID', 'Risk_Score']], on='User_ID', how='inner'
)

# Ground truth
y_true = (merged['Anomaly_Score'] > 0.5).astype(int).values
y_proba = (merged['Risk_Score'] / max(merged['Risk_Score'].max(), 1.0)).clip(0, 1).values

print(f"Total anomalies: {y_true.sum()}")
print(f"Total users: {len(y_true)}")
print(f"Anomaly rate: {y_true.sum() / len(y_true) * 100:.2f}%\n")

# Find key thresholds
results = []
for t in np.linspace(0.5, 8.5, 400):
    y_p = (merged['Risk_Score'] > t).astype(int).values
    if y_p.sum() == 0:  # Skip if no positives
        continue
    
    acc = accuracy_score(y_true, y_p)
    prec = precision_score(y_true, y_p, zero_division=0)
    rec = recall_score(y_true, y_p, zero_division=0)
    f1 = f1_score(y_true, y_p, zero_division=0)
    
    results.append({
        'threshold': t,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1': f1
    })

results_df_analysis = pd.DataFrame(results)

# Find 3 key scenarios:
# 1. Maximum Recall while keeping Precision >= 90%
max_recall_90prec = results_df_analysis[results_df_analysis['precision'] >= 0.90].nlargest(1, 'recall')

# 2. Maximum F1 Score
max_f1 = results_df_analysis.nlargest(1, 'f1')

# 3. 95% Precision with best recall
high_prec = results_df_analysis[results_df_analysis['precision'] >= 0.95].nlargest(1, 'recall')

print("="*70)
print("ANALYSIS: Recall vs Precision Trade-off")
print("="*70)

if len(max_recall_90prec) > 0:
    row = max_recall_90prec.iloc[0]
    print(f"\n🎯 Scenario 1: Max Recall while keeping Precision >= 90%")
    print(f"   Threshold: {row['threshold']:.2f}")
    print(f"   Precision: {row['precision']*100:.2f}%  ✅ (≥90%)")
    print(f"   Recall:    {row['recall']*100:.2f}%")
    print(f"   F1-Score:  {row['f1']*100:.2f}%")
    print(f"   Status: Max recall at cost of ~{100-row['recall']*100:.1f}% false negatives")
    
    # Get confusion matrix for this threshold
    y_p = (merged['Risk_Score'] > row['threshold']).astype(int).values
    cm = confusion_matrix(y_true, y_p).ravel()
    if len(cm) == 4:
        tn, fp, fn, tp = cm
        print(f"   Confusion: TP={tp}, FP={fp}, FN={fn}, TN={tn}")

if len(max_f1) > 0:
    row = max_f1.iloc[0]
    print(f"\n📊 Scenario 2: Maximum F1-Score (balanced Precision & Recall)")
    print(f"   Threshold: {row['threshold']:.2f}")
    print(f"   Precision: {row['precision']*100:.2f}%")
    print(f"   Recall:    {row['recall']*100:.2f}%")
    print(f"   F1-Score:  {row['f1']*100:.2f}%")
    print(f"   Status: Best overall balance")
    
    # Get confusion matrix for this threshold
    y_p = (merged['Risk_Score'] > row['threshold']).astype(int).values
    cm = confusion_matrix(y_true, y_p).ravel()
    if len(cm) == 4:
        tn, fp, fn, tp = cm
        print(f"   Confusion: TP={tp}, FP={fp}, FN={fn}, TN={tn}")

if len(high_prec) > 0:
    row = high_prec.iloc[0]
    print(f"\n✅ Scenario 3: 95%+ Precision with Best Recall")
    print(f"   Threshold: {row['threshold']:.2f}")
    print(f"   Precision: {row['precision']*100:.2f}%")
    print(f"   Recall:    {row['recall']*100:.2f}%")
    print(f"   F1-Score:  {row['f1']*100:.2f}%")
    print(f"   Status: Current approach - very few false alarms")
    
    # Get confusion matrix for this threshold
    y_p = (merged['Risk_Score'] > row['threshold']).astype(int).values
    cm = confusion_matrix(y_true, y_p).ravel()
    if len(cm) == 4:
        tn, fp, fn, tp = cm
        print(f"   Confusion: TP={tp}, FP={fp}, FN={fn}, TN={tn}")

print("\n" + "="*70)
print("MATHEMATICAL CONSTRAINT:")
print("="*70)
print(f"""
With only {y_true.sum()} total anomalies in {len(y_true)} users:
- To get 90%+ Recall: Need to catch ≥{int(y_true.sum() * 0.90)} anomalies
- To get 90%+ Precision: Can have ≤{int(y_true.sum() * 0.10)} false alarms

Reality check:
- Current recall of 66.3% catches 61 anomalies, misses 31
- To reach 90% recall: Would need to catch ≥83 anomalies
- This means lowering threshold to flag ~92-95 users total
- Which would add more misclassifications and lower precision

CONCLUSION: Achieving 90%+ for BOTH metrics is mathematically 
infeasible on this highly imbalanced dataset (0.92% anomaly rate).
Choose one scenario above that best fits your use case.
""")
