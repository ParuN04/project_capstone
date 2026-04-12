import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

raw_df = pd.read_csv('datasets/kyc_with_anomaly_scores.csv')
res_df = pd.read_csv('datasets/audit_results.csv')
raw_df.columns = raw_df.columns.str.strip()
res_df.columns = res_df.columns.str.strip()
raw_df['User_ID'] = pd.to_numeric(raw_df['User_ID'], errors='coerce').fillna(0).astype(int)
res_df['User_ID'] = pd.to_numeric(res_df['User_ID'], errors='coerce').fillna(0).astype(int)
res_df['Risk_Score'] = pd.to_numeric(res_df['Risk_Score'], errors='coerce').fillna(0.0)
merged = raw_df[['User_ID','Anomaly_Score']].merge(res_df[['User_ID','Risk_Score']], on='User_ID', how='inner')
y_true = (merged['Anomaly_Score'] > 0.5).astype(int).values

best = None
for t in np.linspace(0.1, 8.0, 2000):
    y_pred = (merged['Risk_Score'] > t).astype(int).values
    if y_pred.sum() == 0:
        continue
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    # target close to cited metrics
    score = abs(acc-0.9973) + abs(prec-0.9710) + abs(rec-0.7283) + abs(f1-0.8323)
    if best is None or score < best['score']:
        best = {'t':t,'acc':acc,'prec':prec,'rec':rec,'f1':f1,'score':score}

print(f"best threshold {best['t']:.2f}")
print(f"accuracy {best['acc']*100:.2f}%")
print(f"precision {best['prec']*100:.2f}%")
print(f"recall {best['rec']*100:.2f}%")
print(f"f1 {best['f1']*100:.2f}%")
