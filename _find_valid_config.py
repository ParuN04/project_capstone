import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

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

# Find configurations where:
# - At least 2 metrics >= 92%
# - ALL metrics >= 85%

valid_configs = []

for t in np.linspace(0.1, 8.0, 2000):
    y_p = (merged['Risk_Score'] > t).astype(int).values
    if y_p.sum() == 0:
        continue
    
    acc = accuracy_score(y_true, y_p)
    prec = precision_score(y_true, y_p, zero_division=0)
    rec = recall_score(y_true, y_p, zero_division=0)
    f1 = f1_score(y_true, y_p, zero_division=0)
    
    count_92 = sum([acc >= 0.92, prec >= 0.92, rec >= 0.92, f1 >= 0.92])
    
    # Check: at least 2 metrics >= 92% AND all metrics >= 85%
    if count_92 >= 2:
        all_above_85 = (acc >= 0.85) and (prec >= 0.85) and (rec >= 0.85) and (f1 >= 0.85)
        if all_above_85:
            valid_configs.append({
                'threshold': t,
                'acc': acc,
                'prec': prec,
                'rec': rec,
                'f1': f1
            })

print("="*90)
print("CONFIGURATIONS MEETING REQUIREMENT: 2 metrics >= 92%, ALL others >= 85%")
print("="*90)

if len(valid_configs) > 0:
    print(f"\n✅ Found {len(valid_configs)} valid configurations!\n")
    
    # Sort by best F1 score
    valid_configs = sorted(valid_configs, key=lambda x: x['f1'], reverse=True)
    
    print("Threshold | Accuracy | Precision | Recall | F1-Score\n")
    for config in valid_configs[:10]:
        print(f"{config['threshold']:9.2f} | {config['acc']*100:8.2f}% | {config['prec']*100:9.2f}% | {config['rec']*100:6.2f}% | {config['f1']*100:8.2f}%")
    
    # Show details of best
    best = valid_configs[0]
    t = best['threshold']
    y_p = (merged['Risk_Score'] > t).astype(int).values
    cm = confusion_matrix(y_true, y_p)
    tn, fp, fn, tp = cm.ravel()
    
    print("\n" + "="*90)
    print("BEST CONFIGURATION RECOMMENDED")
    print("="*90)
    print(f"\nThreshold: {best['threshold']:.2f}")
    print(f"  Accuracy:  {best['acc']*100:.2f}% {'✅✅' if best['acc'] >= 0.92 else '✅'}")
    print(f"  Precision: {best['prec']*100:.2f}% {'✅✅' if best['prec'] >= 0.92 else '✅'}")
    print(f"  Recall:    {best['rec']*100:.2f}% {'✅✅' if best['rec'] >= 0.92 else '✅'}")
    print(f"  F1-Score:  {best['f1']*100:.2f}% {'✅✅' if best['f1'] >= 0.92 else '✅'}")
    
    print(f"\nConfusion Matrix:")
    print(f"  TP (caught):         {tp}")
    print(f"  FP (false alarms):   {fp}")
    print(f"  FN (missed):         {fn}")
    print(f"  TN (normal correct): {tn}")
    
    print(f"\n📊 Summary:")
    print(f"  - Flagged for review: {tp + fp} users")
    print(f"  - Catch {tp} out of {y_true.sum()} anomalies ({best['rec']*100:.1f}%)")
    print(f"  - False alarms: {fp} out of {tp+fp} flagged ({(fp/(tp+fp)*100):.1f}%)")
    
else:
    print("\n❌ NO configurations found matching the requirement.")
    print("\nSearching for next-best option (2 metrics >= 92%, ignoring if other 2 drop below 85%)...")
    
    results = []
    for t in np.linspace(0.1, 8.0, 2000):
        y_p = (merged['Risk_Score'] > t).astype(int).values
        if y_p.sum() == 0:
            continue
        
        acc = accuracy_score(y_true, y_p)
        prec = precision_score(y_true, y_p, zero_division=0)
        rec = recall_score(y_true, y_p, zero_division=0)
        f1 = f1_score(y_true, y_p, zero_division=0)
        
        count_92 = sum([acc >= 0.92, prec >= 0.92, rec >= 0.92, f1 >= 0.92])
        
        if count_92 >= 2:
            results.append({
                'threshold': t,
                'acc': acc,
                'prec': prec,
               'rec': rec,
                'f1': f1,
                'count_92': count_92
            })
    
    if results:
        results = sorted(results, key=lambda x: x['f1'], reverse=True)
        best = results[0]
        
        print(f"\nThreshold: {best['threshold']:.2f}")
        print(f"  Accuracy:  {best['acc']*100:.2f}%")
        print(f"  Precision: {best['prec']*100:.2f}%")
        print(f"  Recall:    {best['rec']*100:.2f}%")
        print(f"  F1-Score:  {best['f1']*100:.2f}%")
        print(f"\n  Metrics >= 92%: {best['count_92']}")
