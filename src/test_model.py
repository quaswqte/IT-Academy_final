
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score

print("Загрузка модели...")
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

with open('metadata.json', 'r') as f:
    metadata = json.load(f)

RUL_THRESHOLD = 30
feature_cols = metadata['features']
business_threshold = metadata['threshold']

column_names = (
    ['unit_nr', 'time_cycles', 'op_setting_1', 'op_setting_2', 'op_setting_3'] +
    [f'sensor_{i}' for i in range(1, 22)]
)

df_test = pd.read_csv('test_FD001.txt', sep='\s+', header=None, names=column_names)
df_rul = pd.read_csv('RUL_FD001.txt', sep='\s+', header=None, names=['rul'])

print(f"Тестовых двигателей: {df_test['unit_nr'].nunique()}")

df_test_valid = df_test.copy()

for unit in df_test_valid['unit_nr'].unique():
    unit_rul = df_rul.iloc[unit-1]['rul']
    max_cycle = df_test_valid[df_test_valid['unit_nr']==unit]['time_cycles'].max()
    true_max_cycle = max_cycle + unit_rul
    mask = df_test_valid['unit_nr'] == unit
    df_test_valid.loc[mask, 'true_rul'] = true_max_cycle - df_test_valid.loc[mask, 'time_cycles']
    df_test_valid.loc[mask, 'true_target'] = (df_test_valid.loc[mask, 'true_rul'] <= RUL_THRESHOLD).astype(int)

df_test_valid[feature_cols] = scaler.transform(df_test_valid[feature_cols])

y_true = df_test_valid['true_target'].values
y_proba = model.predict_proba(df_test_valid[feature_cols].values)[:, 1]
y_pred = (y_proba > business_threshold).astype(int)

print(f"Recall:    {recall_score(y_true, y_pred):.3f}")
print(f"Precision: {precision_score(y_true, y_pred):.3f}")
print(f"F1-Score:  {f1_score(y_true, y_pred):.3f}")
print(f"ROC-AUC:   {roc_auc_score(y_true, y_proba):.3f}")
