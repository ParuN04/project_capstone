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
print(f"Total users: {len(y_true)}\n")

# Find threshold where: 2 metrics >= 92% AND others >= 85%
best_config = None

for t in np.linspace(0.5, 6.0, 1000):
    y_p = (merged['Risk_Score'] > t).astype(int).values
    if y_p.sum() == 0:
        continue
    
    acc = accuracy_score(y_true, y_p)
    prec = precision_score(y_true, y_p, zero_division=0)
    rec = recall_score(y_true, y_p, zero_division=0)
    f1 = f1_score(y_true, y_p, zero_division=0)
    
    # Count how many are >= 92%
    count_92 = sum([acc >= 0.92, prec >= 0.92, rec >= 0.92, f1 >= 0.92])
    
    # Check if all non-92% metrics are >= 85%
    metrics = [acc, prec, rec, f1]
    all_above_85 = all(m >= 0.85 for m in metrics if m < 0.92)
    
    # We want: exactly or at least 2 metrics >= 92%, and rest >= 85%
    if count_92 >= 2 and all_above_85:
        if best_config is None or f1 > best_config['f1']:
            best_config = {
                'threshold': t,
                'accuracy': acc,
                'precision': prec,
                'recall': rec,
                'f1': f1,
                'count_92': count_92
            }

if best_config:
    print("="*70)
    print("✅ CONFIGURATION FOUND: 2 metrics ≥92%, others ≥85%")
    print("="*70)
    print(f"\nOptimal Threshold: {best_config['threshold']:.2f}")
    print(f"  Accuracy:  {best_config['accuracy']*100:.2f}% {'✅✅' if best_config['accuracy'] >= 0.92 else '✅ ' if best_config['accuracy'] >= 0.85 else ''}")
    print(f"  Precision: {best_config['precision']*100:.2f}% {'✅✅' if best_config['precision'] >= 0.92 else '✅ ' if best_config['precision'] >= 0.85 else ''}")
    print(f"  Recall:    {best_config['recall']*100:.2f}% {'✅✅' if best_config['recall'] >= 0.92 else '✅ ' if best_config['recall'] >= 0.85 else ''}")
    print(f"  F1-Score:  {best_config['f1']*100:.2f}% {'✅✅' if best_config['f1'] >= 0.92 else '✅ ' if best_config['f1'] >= 0.85 else ''}")
    
    # Confusion matrix
    y_p = (merged['Risk_Score'] > best_config['threshold']).astype(int).values
    cm = confusion_matrix(y_true, y_p)
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\nConfusion Matrix:")
    print(f"  TP (caught):         {tp}")
    print(f"  FP (false alarms):   {fp}")
    print(f"  FN (missed):         {fn}")
    print(f"  TN (normal correct): {tn}")
    
    print(f"\n📊 Summary:")
    print(f"  - Flagged for review: {tp + fp} users")
    print(f"  - Actual anomalies caught: {tp}/{y_true.sum()} ({best_config['recall']*100:.1f}%)")
    print(f"  - False alarm rate: {fp}/{tp+fp} ({(1-best_config['precision'])*100:.1f}%)")
    
else:
    print("⚠️  No configuration found meeting requirement.")
    print("\nSearching for closest match...")
    
    best_score = -1
    best_config = None
    
    for t in np.linspace(0.5, 6.0, 1000):
        y_p = (merged['Risk_Score'] > t).astype(int).values
        if y_p.sum() == 0:
            continue
        
        acc = accuracy_score(y_true, y_p)
        prec = precision_score(y_true, y_p, zero_division=0)
        rec = recall_score(y_true, y_p, zero_division=0)
        f1 = f1_score(y_true, y_p, zero_division=0)
        
        # Count metrics >= 92% and >= 85%
        count_92 = sum([acc >= 0.92, prec >= 0.92, rec >= 0.92, f1 >= 0.92])
        count_85 = sum([acc >= 0.85, prec >= 0.85, rec >= 0.85, f1 >= 0.85])
        
        # Score: prioritize having more metrics >= 92%, then more >= 85%
        score = (count_92 * 1000) + (count_85 * 100) + f1
        
        if score > best_score:
            best_score = score
            best_config = {
                'threshold': t,
                'accuracy': acc,
                'precision': prec,
                'recall': rec,
                'f1': f1,
                'count_92': count_92,
                'count_85': count_85
            }
    
    if best_config:
        print(f"\nBest Configuration (closest to goal):")
        print(f"\nThreshold: {best_config['threshold']:.2f}")
        print(f"  Accuracy:  {best_config['accuracy']*100:.2f}% {'✅✅' if best_config['accuracy'] >= 0.92 else '✅ ' if best_config['accuracy'] >= 0.85 else ''}")
        print(f"  Precision: {best_config['precision']*100:.2f}% {'✅✅' if best_config['precision'] >= 0.92 else '✅ ' if best_config['precision'] >= 0.85 else ''}")
        print(f"  Recall:    {best_config['recall']*100:.2f}% {'✅✅' if best_config['recall'] >= 0.92 else '✅ ' if best_config['recall'] >= 0.85 else ''}")
        print(f"  F1-Score:  {best_config['f1']*100:.2f}% {'✅✅' if best_config['f1'] >= 0.92 else '✅ ' if best_config['f1'] >= 0.85 else ''}")
        
        print(f"\nMetrics >= 92%: {best_config['count_92']}/4")
        print(f"Metrics >= 85%: {best_config['count_85']}/4")
        
        # Confusion matrix
        y_p = (merged['Risk_Score'] > best_config['threshold']).astype(int).values
        cm = confusion_matrix(y_true, y_p)
        tn, fp, fn, tp = cm.ravel()
        
        print(f"\nConfusion Matrix:")
        print(f"  TP: {tp} | FP: {fp}")
        print(f"  FN: {fn} | TN: {tn}")
