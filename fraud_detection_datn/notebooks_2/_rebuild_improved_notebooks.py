"""Regenerate notebooks 02-05 with the improved Zindi pipeline."""
import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parent


def cell_md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n") + "\n"}


def cell_code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.strip("\n") + "\n",
    }


def notebook(cells: list) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }


def save(name: str, cells: list) -> None:
    path = NB_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(notebook(cells), f, ensure_ascii=False, indent=1)
    print("wrote", path)


# ── 02 preprocessing ──────────────────────────────────────────
save("02_preprocessing_zindi.ipynb", [
    cell_md("""# 2. Tiền Xử Lý Dữ Liệu — Zindi Dataset (cải thiện)

- **training.csv** (có nhãn) → **split theo thời gian** (80% sớm / 20% muộn)
- **test.csv** (không nhãn) → predict + submit
- **Không clip Amount** (fraud Xente thường là giao dịch rất lớn)
- Feature hành vi chỉ dùng **quá khứ** (không leak tương lai)
- Tree models train trên data gốc + `scale_pos_weight` (SMOTE chỉ lưu để so sánh LR/MLP)
"""),
    cell_code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import json
import warnings
warnings.filterwarnings('ignore')
from collections import Counter

from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTEENN, SMOTETomek

df_train = pd.read_csv('../data/training.csv')
df_test  = pd.read_csv('../data/test.csv')

print(f'Training: {df_train.shape} | Fraud: {df_train["FraudResult"].sum()} ({df_train["FraudResult"].mean()*100:.4f}%)')
print(f'Test    : {df_test.shape}  | Không có nhãn')
print(f'Time train: {df_train["TransactionStartTime"].min()} → {df_train["TransactionStartTime"].max()}')
print(f'Time test : {df_test["TransactionStartTime"].min()} → {df_test["TransactionStartTime"].max()}')
"""),
    cell_md("""## Bước 1: Feature thời gian + Amount (không cap Amount)"""),
    cell_code("""def basic_features(df):
    d = df.copy()
    d['TransactionStartTime'] = pd.to_datetime(d['TransactionStartTime'])
    d['Hour']        = d['TransactionStartTime'].dt.hour
    d['day_of_week'] = d['TransactionStartTime'].dt.dayofweek
    d['is_weekend']  = (d['day_of_week'] >= 5).astype(int)
    d['is_night']    = ((d['Hour'] <= 5) | (d['Hour'] >= 22)).astype(int)
    d['hour_sin']    = np.sin(2 * np.pi * d['Hour'] / 24)
    d['hour_cos']    = np.cos(2 * np.pi * d['Hour'] / 24)
    d['dow_sin']     = np.sin(2 * np.pi * d['day_of_week'] / 7)
    d['dow_cos']     = np.cos(2 * np.pi * d['day_of_week'] / 7)
    d['is_refund']         = (d['Amount'] < 0).astype(int)
    d['amount_abs']        = d['Amount'].abs()
    d['amount_log']        = np.log1p(d['amount_abs'])
    d['value_log']         = np.log1p(d['Value'])
    d['amount_value_diff'] = d['Value'] - d['amount_abs']
    return d

df_train_fe = basic_features(df_train)
df_test_fe  = basic_features(df_test)
print('Basic features xong.')
"""),
    cell_md("""## Bước 2: Feature hành vi (chỉ dùng giao dịch trong quá khứ)

Gộp train+test, sort theo thời gian, tính:
- số giao dịch trước đó của account/customer
- log(số giây từ giao dịch trước)
- số GD / tổng tiền trong 1h và 24h
- amount so với trung bình lịch sử account (expanding, shift 1)
"""),
    cell_code("""def add_history_features(df):
    d = df.copy()
    d['ts'] = pd.to_datetime(d['TransactionStartTime'], utc=True)
    d = d.sort_values(['ts']).reset_index(drop=True)

    d['account_tx_so_far']  = d.groupby('AccountId').cumcount()
    d['customer_tx_so_far'] = d.groupby('CustomerId').cumcount()

    d['seconds_since_last'] = d.groupby('AccountId')['ts'].diff().dt.total_seconds()
    d['seconds_since_last'] = d['seconds_since_last'].fillna(7 * 24 * 3600).clip(lower=0)
    d['seconds_since_last_log'] = np.log1p(d['seconds_since_last'])

    d['_amt_shift'] = d.groupby('AccountId')['amount_abs'].shift(1)
    d['account_amount_mean_so_far'] = (
        d.groupby('AccountId')['_amt_shift'].transform(lambda s: s.expanding().mean())
    ).fillna(0)
    d['amount_vs_account_mean'] = d['amount_abs'] / (d['account_amount_mean_so_far'] + 1.0)

    def time_roll(g):
        g = g.sort_values('ts')
        s = g.set_index('ts')['amount_abs']
        out = g.copy()
        out['tx_count_1h'] = (s.rolling('1h').count() - 1).to_numpy()
        out['tx_count_24h'] = (s.rolling('24h').count() - 1).to_numpy()
        out['amount_sum_24h'] = (s.rolling('24h').sum() - s).to_numpy()
        return out

    d = d.groupby('AccountId', group_keys=False).apply(time_roll)
    d['amount_sum_24h'] = d['amount_sum_24h'].clip(lower=0)
    d['amount_sum_24h_log'] = np.log1p(d['amount_sum_24h'])
    d = d.drop(columns=['_amt_shift'], errors='ignore')
    return d

df_train_fe['_origin'] = 'train'
df_test_fe['_origin']  = 'test'
df_test_fe['FraudResult'] = np.nan

df_all = pd.concat([df_train_fe, df_test_fe], ignore_index=True)
df_all = add_history_features(df_all)

df_train_fe = df_all[df_all['_origin'] == 'train'].copy()
df_test_fe  = df_all[df_all['_origin'] == 'test'].copy()
print('History features xong.')
print(df_train_fe[['account_tx_so_far','seconds_since_last_log','tx_count_1h','tx_count_24h','amount_vs_account_mean']].describe().round(3))
"""),
    cell_md("""## Bước 3: Split theo thời gian (tránh leak) + encode categorical (fit trên train)"""),
    cell_code("""df_train_fe = df_train_fe.sort_values('ts')
n = len(df_train_fe)
cut = int(n * 0.80)
train_part = df_train_fe.iloc[:cut].copy()
val_part   = df_train_fe.iloc[cut:].copy()

print(f'Train (early 80%): {len(train_part):,} | Fraud: {int(train_part["FraudResult"].sum())} ({train_part["FraudResult"].mean()*100:.4f}%)')
print(f'Val   (late  20%): {len(val_part):,} | Fraud: {int(val_part["FraudResult"].sum())} ({val_part["FraudResult"].mean()*100:.4f}%)')
print(f'Train time: {train_part["ts"].min()} → {train_part["ts"].max()}')
print(f'Val   time: {val_part["ts"].min()} → {val_part["ts"].max()}')

cat_cols = ['ProductCategory', 'ProviderId', 'ChannelId', 'ProductId']
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    le.fit(train_part[col].astype(str))
    mapping = {v: i for i, v in enumerate(le.classes_)}
    for frame in (train_part, val_part, df_test_fe):
        frame[col + '_enc'] = frame[col].astype(str).map(mapping).fillna(-1).astype(int)
    encoders[col] = le
    print(f'{col}: {len(le.classes_)} classes')

pickle.dump(encoders, open('../models/zindi_encoders.pkl', 'wb'))
print('Encoders saved.')
"""),
    cell_code("""FEATURE_COLS = [
    'amount_log', 'amount_abs', 'value_log', 'is_refund', 'amount_value_diff',
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'is_weekend', 'is_night',
    'ProductCategory_enc', 'ProviderId_enc', 'ChannelId_enc', 'ProductId_enc',
    'PricingStrategy',
    'account_tx_so_far', 'customer_tx_so_far',
    'seconds_since_last_log',
    'tx_count_1h', 'tx_count_24h', 'amount_sum_24h_log',
    'amount_vs_account_mean',
]
LABEL_COL = 'FraudResult'

X_train = train_part[FEATURE_COLS].copy()
y_train = train_part[LABEL_COL].astype(int).copy()
X_val   = val_part[FEATURE_COLS].copy()
y_val   = val_part[LABEL_COL].astype(int).copy()
X_submit = df_test_fe[FEATURE_COLS].copy()

print(f'Features: {len(FEATURE_COLS)}')
print(f'Missing train/val/test: {X_train.isnull().sum().sum()} / {X_val.isnull().sum().sum()} / {X_submit.isnull().sum().sum()}')
pickle.dump(FEATURE_COLS, open('../models/zindi_feature_names.pkl', 'wb'))
"""),
    cell_md("""## Bước 4: Cap nhẹ các feature đếm (KHÔNG cap Amount) + RobustScaler (fit train)"""),
    cell_code("""# Chỉ cap biến đếm dễ lệch, giữ nguyên Amount/Value để không cắt tín hiệu fraud
count_cap_cols = [
    'account_tx_so_far', 'customer_tx_so_far',
    'tx_count_1h', 'tx_count_24h', 'amount_vs_account_mean',
]

cap_bounds = {}
for col in count_cap_cols:
    lo = float(X_train[col].quantile(0.001))
    hi = float(X_train[col].quantile(0.999))
    cap_bounds[col] = (lo, hi)
    X_train[col]  = X_train[col].clip(lo, hi)
    X_val[col]    = X_val[col].clip(lo, hi)
    X_submit[col] = X_submit[col].clip(lo, hi)
    print(f'{col:28s}: [{lo:.3f}, {hi:.3f}]')

pickle.dump(cap_bounds, open('../models/zindi_cap_bounds.pkl', 'wb'))

scaler = RobustScaler()
X_train_scaled  = scaler.fit_transform(X_train)
X_val_scaled    = scaler.transform(X_val)
X_submit_scaled = scaler.transform(X_submit)
pickle.dump(scaler, open('../models/zindi_scaler.pkl', 'wb'))
print('RobustScaler saved (fit on time-based train only).')
"""),
    cell_md("""## Bước 5: Resampling (chỉ để so sánh LR/MLP — tree models dùng data gốc)"""),
    cell_code("""resamplers = {
    'smote'      : SMOTE(random_state=42),
    'smoteenn'   : SMOTEENN(random_state=42),
    'smotetomek' : SMOTETomek(random_state=42),
    'adasyn'     : ADASYN(random_state=42),
}

print(f'Trước resampling: {dict(y_train.value_counts())}\\n')
for name, sampler in resamplers.items():
    X_res, y_res = sampler.fit_resample(X_train_scaled, y_train)
    np.save(f'../models/zindi_X_train_{name}.npy', X_res)
    np.save(f'../models/zindi_y_train_{name}.npy', y_res)
    print(f'{name:12s}: {Counter(y_res.astype(int))}')
"""),
    cell_code("""np.save('../models/zindi_X_train_raw.npy', X_train_scaled)
np.save('../models/zindi_y_train_raw.npy', y_train.values)
np.save('../models/zindi_X_val.npy',       X_val_scaled)
np.save('../models/zindi_y_val.npy',       y_val.values)
np.save('../models/zindi_X_submit.npy',    X_submit_scaled)
df_test['TransactionId'].to_csv('../models/zindi_submit_ids.csv', index=False)

cw = compute_class_weight('balanced', classes=np.array([0, 1]), y=y_train.values)
class_weight = {0: float(cw[0]), 1: float(cw[1])}
pickle.dump(class_weight, open('../models/zindi_class_weight.pkl', 'wb'))
print(f'Class weights: {class_weight}')

# freq maps: fallback cho Django khi chưa có lịch sử trong DB
freq_maps = {
    'account_freq': df_train.groupby('AccountId').size().to_dict(),
    'customer_freq': df_train.groupby('CustomerId').size().to_dict(),
}
pickle.dump(freq_maps, open('../models/zindi_freq_maps.pkl', 'wb'))

metadata = {
    'feature_cols'       : FEATURE_COLS,
    'label_col'          : LABEL_COL,
    'fraud_rate_train'   : float(y_train.mean()),
    'n_train'            : int(len(y_train)),
    'n_fraud_train'      : int(y_train.sum()),
    'n_val'              : int(len(y_val)),
    'n_fraud_val'        : int(y_val.sum()),
    'split'              : 'time_based_80_20',
    'amount_capped'      : False,
    'product_categories' : sorted(df_train['ProductCategory'].unique().tolist()),
    'provider_ids'       : sorted(df_train['ProviderId'].unique().tolist()),
    'channel_ids'        : sorted(df_train['ChannelId'].unique().tolist()),
    'product_ids'        : sorted(df_train['ProductId'].unique().tolist()),
}
with open('../models/zindi_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)
print('Metadata saved.')
"""),
    cell_code("""fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, name in zip(axes, ['smote', 'smoteenn', 'smotetomek', 'adasyn']):
    y_res = np.load(f'../models/zindi_y_train_{name}.npy')
    counts = pd.Series(y_res.astype(int)).value_counts().sort_index()
    counts.plot(kind='bar', ax=ax, color=['steelblue', 'tomato'])
    ax.set_title(name.upper())
    ax.set_xticklabels(['Hợp lệ', 'Gian lận'], rotation=0)
plt.suptitle('Phân phối nhãn sau resampling — Zindi (chỉ dùng cho LR/MLP)', y=1.02)
plt.tight_layout()
plt.savefig('../reports/zindi_resampling_comparison.png', dpi=150)
plt.show()
"""),
    cell_code("""print('=' * 60)
print('TÓM TẮT PIPELINE — ZINDI (IMPROVED)')
print('=' * 60)
print(f'Split                : time-based 80/20')
print(f'Train / Val fraud    : {int(y_train.sum())} / {int(y_val.sum())}')
print(f'Features             : {len(FEATURE_COLS)}')
print(f'Amount capping       : KHÔNG')
print(f'History features     : past-only (no future leak)')
print(f'Scaler               : RobustScaler (train only)')
print(f'Tree training data   : RAW + class weight (không SMOTE)')
print('=' * 60)
"""),
])


# ── 03 models ─────────────────────────────────────────────────
save("03_models_zindi.ipynb", [
    cell_md("""# 3. Machine Learning Models — Zindi (cải thiện)

Train **Logistic / RF / XGBoost trên data gốc** + class weight / `scale_pos_weight`.
Không SMOTE cho tree (tránh học mẫu giả + double-balancing).
Isolation Forest: unsupervised trên data gốc.
Metric chính: **AUC-PR**. Threshold F1 tune trên val — F1 hơi lạc quan, AUC-PR thì không.
"""),
    cell_code("""import os
os.environ['LOKY_MAX_CPU_COUNT'] = '4'

import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve, average_precision_score,
    precision_score, recall_score, f1_score, precision_recall_curve
)

X_train = np.load('../models/zindi_X_train_raw.npy')
y_train = np.load('../models/zindi_y_train_raw.npy')
X_val   = np.load('../models/zindi_X_val.npy')
y_val   = np.load('../models/zindi_y_val.npy')
class_weight  = pickle.load(open('../models/zindi_class_weight.pkl', 'rb'))
feature_names = pickle.load(open('../models/zindi_feature_names.pkl', 'rb'))

print(f'Train (RAW): {X_train.shape} | Fraud: {int(y_train.sum())} | pos_weight≈{ (y_train==0).sum()/max((y_train==1).sum(),1):.1f}')
print(f'Val         : {X_val.shape}   | Fraud: {int(y_val.sum())}')
print(f'Features: {feature_names}')
"""),
    cell_code("""def find_best_threshold(prob, y, grid=np.arange(0.05, 0.95, 0.01)):
    best_t, best_f1 = 0.5, 0.0
    for t in grid:
        f1 = f1_score(y, (prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, round(float(t), 2)
    print(f'  Best threshold: {best_t} (F1={best_f1:.4f} on val — slightly optimistic)')
    return best_t

def evaluate(name, prob, y, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    print(f'\\n=== {name} (threshold={threshold}) ===')
    print(classification_report(y, pred, target_names=['Hợp lệ', 'Gian lận']))
    print(f'AUC-ROC: {roc_auc_score(y, prob):.4f}')
    print(f'AUC-PR : {average_precision_score(y, prob):.4f}')
    disp = ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=['Hợp lệ', 'Gian lận'])
    disp.plot(cmap='Blues')
    plt.title(f'Confusion Matrix — {name} (Zindi val, time-split)')
    plt.savefig(f'../reports/zindi_cm_{name.replace(" ", "_")}.png', dpi=150)
    plt.show()

results = []
"""),
    cell_md("""## Logistic Regression (baseline, class_weight, data gốc)"""),
    cell_code("""lr = LogisticRegression(max_iter=2000, random_state=42, class_weight=class_weight)
lr.fit(X_train, y_train)
prob_lr = lr.predict_proba(X_val)[:, 1]
t_lr = find_best_threshold(prob_lr, y_val)
evaluate('Logistic Regression', prob_lr, y_val, t_lr)
pickle.dump(lr, open('../models/zindi_logistic_regression.pkl', 'wb'))
results.append({
    'Model': 'Logistic Regression', 'Threshold': t_lr,
    'AUC-PR': round(average_precision_score(y_val, prob_lr), 4),
    'AUC-ROC': round(roc_auc_score(y_val, prob_lr), 4),
    'F1': round(f1_score(y_val, (prob_lr >= t_lr).astype(int), zero_division=0), 4),
    'Recall': round(recall_score(y_val, (prob_lr >= t_lr).astype(int), zero_division=0), 4),
    'Precision': round(precision_score(y_val, (prob_lr >= t_lr).astype(int), zero_division=0), 4),
})
"""),
    cell_md("""## Random Forest (balanced, data gốc)"""),
    cell_code("""rf = RandomForestClassifier(
    n_estimators=300, max_depth=12, min_samples_leaf=5,
    class_weight='balanced', n_jobs=-1, random_state=42,
)
rf.fit(X_train, y_train)
prob_rf = rf.predict_proba(X_val)[:, 1]
t_rf = find_best_threshold(prob_rf, y_val)
evaluate('Random Forest', prob_rf, y_val, t_rf)
pickle.dump(rf, open('../models/zindi_random_forest.pkl', 'wb'))
results.append({
    'Model': 'Random Forest', 'Threshold': t_rf,
    'AUC-PR': round(average_precision_score(y_val, prob_rf), 4),
    'AUC-ROC': round(roc_auc_score(y_val, prob_rf), 4),
    'F1': round(f1_score(y_val, (prob_rf >= t_rf).astype(int), zero_division=0), 4),
    'Recall': round(recall_score(y_val, (prob_rf >= t_rf).astype(int), zero_division=0), 4),
    'Precision': round(precision_score(y_val, (prob_rf >= t_rf).astype(int), zero_division=0), 4),
})
"""),
    cell_md("""## XGBoost (model chính — data gốc + scale_pos_weight, early stopping)"""),
    cell_code("""neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
xgb = XGBClassifier(
    n_estimators=600, max_depth=4, learning_rate=0.05,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=neg / pos,
    eval_metric='aucpr',
    early_stopping_rounds=40,
    random_state=42, verbosity=0,
)
xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
print(f'Best iteration: {getattr(xgb, "best_iteration", None)}')
prob_xgb = xgb.predict_proba(X_val)[:, 1]
t_xgb = find_best_threshold(prob_xgb, y_val)
evaluate('XGBoost', prob_xgb, y_val, t_xgb)
xgb.save_model('../models/zindi_xgboost.json')
pickle.dump({'threshold': t_xgb}, open('../models/zindi_xgb_config.pkl', 'wb'))
results.append({
    'Model': 'XGBoost', 'Threshold': t_xgb,
    'AUC-PR': round(average_precision_score(y_val, prob_xgb), 4),
    'AUC-ROC': round(roc_auc_score(y_val, prob_xgb), 4),
    'F1': round(f1_score(y_val, (prob_xgb >= t_xgb).astype(int), zero_division=0), 4),
    'Recall': round(recall_score(y_val, (prob_xgb >= t_xgb).astype(int), zero_division=0), 4),
    'Precision': round(precision_score(y_val, (prob_xgb >= t_xgb).astype(int), zero_division=0), 4),
})
"""),
    cell_md("""## Isolation Forest (unsupervised)"""),
    cell_code("""iso = IsolationForest(contamination=float(y_train.mean()), n_estimators=200, random_state=42)
iso.fit(X_train)
iso_pred = (iso.predict(X_val) == -1).astype(int)
iso_scores = -iso.score_samples(X_val)
print('=== Isolation Forest (val set) ===')
print(classification_report(y_val, iso_pred, target_names=['Hợp lệ', 'Gian lận']))
print(f'AUC-PR : {average_precision_score(y_val, iso_scores):.4f}')
pickle.dump(iso, open('../models/zindi_isolation_forest.pkl', 'wb'))
results.append({
    'Model': 'Isolation Forest', 'Threshold': 'auto',
    'AUC-PR': round(average_precision_score(y_val, iso_scores), 4),
    'AUC-ROC': round(roc_auc_score(y_val, iso_scores), 4),
    'F1': round(f1_score(y_val, iso_pred, zero_division=0), 4),
    'Recall': round(recall_score(y_val, iso_pred, zero_division=0), 4),
    'Precision': round(precision_score(y_val, iso_pred, zero_division=0), 4),
})
"""),
    cell_code("""df_results = pd.DataFrame(results).set_index('Model').sort_values('AUC-PR', ascending=False)
print('\\n=== KẾT QUẢ ML — ZINDI (time-based val) ===')
print(df_results)
df_results.to_csv('../reports/zindi_ml_comparison.csv')
"""),
    cell_code("""probs_map = {
    'Logistic Regression': prob_lr,
    'Random Forest': prob_rf,
    'XGBoost': prob_xgb,
    'Isolation Forest': iso_scores,
}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, prob in probs_map.items():
    fpr, tpr, _ = roc_curve(y_val, prob)
    axes[0].plot(fpr, tpr, label=f'{name} ({roc_auc_score(y_val, prob):.3f})')
    prec, rec, _ = precision_recall_curve(y_val, prob)
    axes[1].plot(rec, prec, label=f'{name} ({average_precision_score(y_val, prob):.3f})')
axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.4)
axes[0].set_title('ROC Curve — Zindi ML (time-split)')
axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR'); axes[0].legend(fontsize=8)
axes[1].axhline(y_val.mean(), color='gray', linestyle='--', alpha=0.5)
axes[1].set_title('PR Curve — Zindi ML (time-split)')
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision'); axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig('../reports/zindi_roc_pr_ml.png', dpi=150)
plt.show()
"""),
    cell_code("""import shap
explainer = shap.Explainer(xgb)
shap_values = explainer(X_val[:2000])
shap.summary_plot(shap_values, X_val[:2000], feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig('../reports/zindi_shap_summary.png', dpi=150, bbox_inches='tight')
plt.show()

fi = pd.Series(xgb.feature_importances_, index=feature_names).sort_values(ascending=False)
fi.plot(kind='bar', figsize=(10, 4), color='steelblue')
plt.title('XGBoost Feature Importance — Zindi (improved)')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('../reports/zindi_feature_importance.png', dpi=150)
plt.show()
print(fi)
"""),
])


# ── 04 DL ─────────────────────────────────────────────────────
save("04_dl_models_zindi.ipynb", [
    cell_md("""# 4. Deep Learning Models — Zindi (cải thiện)

- Autoencoder: train trên giao dịch hợp lệ (data gốc)
- MLP: **data gốc + class_weight**, metric AUC-PR (không SMOTE)
"""),
    cell_code("""import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, f1_score
import pickle
import warnings
warnings.filterwarnings('ignore')

X_train = np.load('../models/zindi_X_train_raw.npy')
y_train = np.load('../models/zindi_y_train_raw.npy')
X_val   = np.load('../models/zindi_X_val.npy')
y_val   = np.load('../models/zindi_y_val.npy')
class_weight = pickle.load(open('../models/zindi_class_weight.pkl', 'rb'))

input_dim = X_train.shape[1]
print(f'Input dim: {input_dim}')
print(f'Train RAW: {X_train.shape} | Fraud: {int(y_train.sum())}')
print(f'Val      : {X_val.shape}   | Fraud: {int(y_val.sum())}')
"""),
    cell_md("""## Autoencoder (unsupervised, chỉ giao dịch hợp lệ)"""),
    cell_code("""X_normal = X_train[y_train == 0]
print(f'Train AE trên {len(X_normal):,} giao dịch hợp lệ')

inp = layers.Input(shape=(input_dim,))
x = layers.Dense(32, activation='relu')(inp)
x = layers.Dropout(0.2)(x)
x = layers.Dense(16, activation='relu')(x)
encoded = layers.Dense(8, activation='relu')(x)
x = layers.Dense(16, activation='relu')(encoded)
x = layers.Dense(32, activation='relu')(x)
decoded = layers.Dense(input_dim, activation='linear')(x)

ae = Model(inp, decoded)
ae.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss='mse')
ae.summary()
"""),
    cell_code("""es = callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor='val_loss')
history_ae = ae.fit(
    X_normal, X_normal,
    epochs=50, batch_size=256,
    validation_split=0.1,
    callbacks=[es], verbose=1,
)
ae.save('../models/zindi_autoencoder.keras')
"""),
    cell_code("""recon_val = ae.predict(X_val, verbose=0)
mse_val = np.mean(np.power(X_val - recon_val, 2), axis=1)

best_t_ae, best_f1_ae = 0, 0
for t in np.linspace(np.percentile(mse_val, 50), np.percentile(mse_val, 99.9), 300):
    pred = (mse_val >= t).astype(int)
    f1 = f1_score(y_val, pred, zero_division=0)
    if f1 > best_f1_ae:
        best_f1_ae, best_t_ae = f1, t

print(f'Autoencoder threshold: {best_t_ae:.6f} (F1={best_f1_ae:.4f} trên val)')
pickle.dump({'ae_threshold': float(best_t_ae)}, open('../models/zindi_ae_config.pkl', 'wb'))
ae_pred = (mse_val >= best_t_ae).astype(int)
print('\\n=== Autoencoder (val set) ===')
print(classification_report(y_val, ae_pred, target_names=['Hợp lệ', 'Gian lận']))
print(f'AUC-ROC: {roc_auc_score(y_val, mse_val):.4f}')
print(f'AUC-PR : {average_precision_score(y_val, mse_val):.4f}')
"""),
    cell_code("""plt.figure(figsize=(10, 4))
plt.hist(mse_val[y_val == 0], bins=100, alpha=0.6, color='steelblue', label='Hợp lệ', density=True)
plt.hist(mse_val[y_val == 1], bins=50, alpha=0.7, color='tomato', label='Gian lận', density=True)
plt.axvline(best_t_ae, color='black', linestyle='--', label=f'Threshold={best_t_ae:.4f}')
plt.xlabel('Reconstruction Error (MSE)')
plt.title('Phân bố Reconstruction Error — Autoencoder (Zindi)')
plt.legend(); plt.tight_layout()
plt.savefig('../reports/zindi_ae_reconstruction_error.png', dpi=150)
plt.show()
"""),
    cell_md("""## MLP (supervised, data gốc + class_weight)"""),
    cell_code("""mlp = tf.keras.Sequential([
    layers.Input(shape=(input_dim,)),
    layers.Dense(64, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid'),
])
mlp.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss='binary_crossentropy',
    metrics=[tf.keras.metrics.AUC(name='auc_pr', curve='PR')],
)
mlp.summary()
"""),
    cell_code("""es2 = callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor='val_auc_pr', mode='max')
history_mlp = mlp.fit(
    X_train, y_train,
    epochs=50, batch_size=256,
    validation_data=(X_val, y_val),
    class_weight=class_weight,
    callbacks=[es2], verbose=1,
)
mlp.save('../models/zindi_mlp.keras')
"""),
    cell_code("""mlp_prob_val = mlp.predict(X_val, verbose=0).flatten()
best_t_mlp, best_f1_mlp = 0.5, 0
for t in np.arange(0.05, 0.95, 0.01):
    f1 = f1_score(y_val, (mlp_prob_val >= t).astype(int), zero_division=0)
    if f1 > best_f1_mlp:
        best_f1_mlp, best_t_mlp = f1, round(float(t), 2)

mlp_pred = (mlp_prob_val >= best_t_mlp).astype(int)
print(f'\\n=== MLP (threshold={best_t_mlp}) ===')
print(classification_report(y_val, mlp_pred, target_names=['Hợp lệ', 'Gian lận']))
print(f'AUC-ROC: {roc_auc_score(y_val, mlp_prob_val):.4f}')
print(f'AUC-PR : {average_precision_score(y_val, mlp_prob_val):.4f}')
pickle.dump({'threshold': best_t_mlp}, open('../models/zindi_mlp_config.pkl', 'wb'))
"""),
    cell_code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history_mlp.history['loss'], label='Train')
axes[0].plot(history_mlp.history['val_loss'], label='Val')
axes[0].set_title('MLP — Loss (Zindi)'); axes[0].legend()
axes[1].plot(history_mlp.history['auc_pr'], label='Train AUC-PR')
axes[1].plot(history_mlp.history['val_auc_pr'], label='Val AUC-PR')
axes[1].set_title('MLP — AUC-PR (Zindi)'); axes[1].legend()
plt.tight_layout()
plt.savefig('../reports/zindi_mlp_training_history.png', dpi=150)
plt.show()
"""),
])


# ── 05 evaluation ─────────────────────────────────────────────
save("05_evaluation_zindi.ipynb", [
    cell_md("""# 5. Đánh Giá, So Sánh & SHAP — Zindi (time-based val)

Metric chính: **AUC-PR**. Submission dùng model có AUC-PR cao nhất trên val.
"""),
    cell_code("""import numpy as np
import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt
import tensorflow as tf
import warnings
warnings.filterwarnings('ignore')
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay
)

X_val    = np.load('../models/zindi_X_val.npy')
y_val    = np.load('../models/zindi_y_val.npy')
X_submit = np.load('../models/zindi_X_submit.npy')
feature_names = pickle.load(open('../models/zindi_feature_names.pkl', 'rb'))
print(f'Val   : {X_val.shape}    | Fraud: {int(y_val.sum())}')
print(f'Submit: {X_submit.shape}')
print(f'Features: {feature_names}')
"""),
    cell_code("""lr  = pickle.load(open('../models/zindi_logistic_regression.pkl', 'rb'))
rf  = pickle.load(open('../models/zindi_random_forest.pkl', 'rb'))
iso = pickle.load(open('../models/zindi_isolation_forest.pkl', 'rb'))
xgb = XGBClassifier(); xgb.load_model('../models/zindi_xgboost.json')
mlp = tf.keras.models.load_model('../models/zindi_mlp.keras')
ae  = tf.keras.models.load_model('../models/zindi_autoencoder.keras')
xgb_cfg = pickle.load(open('../models/zindi_xgb_config.pkl', 'rb'))
mlp_cfg = pickle.load(open('../models/zindi_mlp_config.pkl', 'rb'))
ae_cfg  = pickle.load(open('../models/zindi_ae_config.pkl', 'rb'))
print('Loaded all models.')
"""),
    cell_code("""def best_threshold(prob, y):
    best_t, best_f1 = 0.5, 0
    for t in np.arange(0.01, 0.99, 0.01):
        f1 = f1_score(y, (prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, round(float(t), 2)
    return best_t

results = []
for name, m in [('Logistic Regression', lr), ('Random Forest', rf), ('XGBoost', xgb)]:
    prob = m.predict_proba(X_val)[:, 1]
    t = best_threshold(prob, y_val)
    pred = (prob >= t).astype(int)
    results.append({
        'Model': name, 'Threshold': t,
        'Precision': round(precision_score(y_val, pred, zero_division=0), 4),
        'Recall': round(recall_score(y_val, pred, zero_division=0), 4),
        'F1': round(f1_score(y_val, pred, zero_division=0), 4),
        'AUC-ROC': round(roc_auc_score(y_val, prob), 4),
        'AUC-PR': round(average_precision_score(y_val, prob), 4),
    })

mlp_prob = mlp.predict(X_val, verbose=0).flatten()
t_mlp = mlp_cfg['threshold']
mlp_pred = (mlp_prob >= t_mlp).astype(int)
results.append({
    'Model': 'MLP', 'Threshold': t_mlp,
    'Precision': round(precision_score(y_val, mlp_pred, zero_division=0), 4),
    'Recall': round(recall_score(y_val, mlp_pred, zero_division=0), 4),
    'F1': round(f1_score(y_val, mlp_pred, zero_division=0), 4),
    'AUC-ROC': round(roc_auc_score(y_val, mlp_prob), 4),
    'AUC-PR': round(average_precision_score(y_val, mlp_prob), 4),
})

recon = ae.predict(X_val, verbose=0)
mse = np.mean(np.power(X_val - recon, 2), axis=1)
t_ae = ae_cfg['ae_threshold']
ae_pred = (mse >= t_ae).astype(int)
results.append({
    'Model': 'Autoencoder', 'Threshold': round(float(t_ae), 6),
    'Precision': round(precision_score(y_val, ae_pred, zero_division=0), 4),
    'Recall': round(recall_score(y_val, ae_pred, zero_division=0), 4),
    'F1': round(f1_score(y_val, ae_pred, zero_division=0), 4),
    'AUC-ROC': round(roc_auc_score(y_val, mse), 4),
    'AUC-PR': round(average_precision_score(y_val, mse), 4),
})

iso_scores = -iso.score_samples(X_val)
iso_pred = (iso.predict(X_val) == -1).astype(int)
results.append({
    'Model': 'Isolation Forest', 'Threshold': 'auto',
    'Precision': round(precision_score(y_val, iso_pred, zero_division=0), 4),
    'Recall': round(recall_score(y_val, iso_pred, zero_division=0), 4),
    'F1': round(f1_score(y_val, iso_pred, zero_division=0), 4),
    'AUC-ROC': round(roc_auc_score(y_val, iso_scores), 4),
    'AUC-PR': round(average_precision_score(y_val, iso_scores), 4),
})

df_results = pd.DataFrame(results).set_index('Model').sort_values('AUC-PR', ascending=False)
print('\\n=== KẾT QUẢ SO SÁNH — ZINDI (time-based val) ===')
print(df_results)
df_results.to_csv('../reports/zindi_model_comparison.csv')
"""),
    cell_code("""probs_map = {
    'Logistic Regression': lr.predict_proba(X_val)[:, 1],
    'Random Forest': rf.predict_proba(X_val)[:, 1],
    'XGBoost': xgb.predict_proba(X_val)[:, 1],
    'MLP': mlp_prob,
    'Autoencoder': mse,
    'Isolation Forest': iso_scores,
}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, prob in probs_map.items():
    fpr, tpr, _ = roc_curve(y_val, prob)
    axes[0].plot(fpr, tpr, label=f'{name} ({roc_auc_score(y_val, prob):.3f})')
    prec, rec, _ = precision_recall_curve(y_val, prob)
    axes[1].plot(rec, prec, label=f'{name} ({average_precision_score(y_val, prob):.3f})')
axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.4)
axes[0].set_title('ROC Curve — Zindi'); axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR'); axes[0].legend(fontsize=8)
axes[1].axhline(y_val.mean(), color='gray', linestyle='--', alpha=0.5, label=f'Random ({y_val.mean():.4f})')
axes[1].set_title('Precision-Recall Curve — Zindi')
axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision'); axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig('../reports/zindi_roc_pr_curves.png', dpi=150)
plt.show()
"""),
    cell_code("""df_results['F1'].astype(float).sort_values().plot(kind='barh', figsize=(8, 5), color='steelblue')
plt.title('So sánh F1-Score — Zindi (time-split)')
plt.xlabel('F1 Score')
plt.tight_layout()
plt.savefig('../reports/zindi_f1_comparison.png', dpi=150)
plt.show()
"""),
    cell_code("""explainer = shap.Explainer(xgb)
shap_values = explainer(X_val[:2000])
shap.summary_plot(shap_values, X_val[:2000], feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig('../reports/zindi_shap_summary.png', dpi=150, bbox_inches='tight')
plt.show()
shap.plots.bar(shap_values, max_display=20, show=False)
plt.tight_layout()
plt.savefig('../reports/zindi_shap_bar.png', dpi=150, bbox_inches='tight')
plt.show()
"""),
    cell_code("""# Submission: model có AUC-PR cao nhất
best_name = df_results.index[0]
print(f'Best by AUC-PR: {best_name}')
submit_ids = pd.read_csv('../models/zindi_submit_ids.csv')

if best_name == 'Random Forest':
    submit_prob = rf.predict_proba(X_submit)[:, 1]
    t_best = float(df_results.loc[best_name, 'Threshold'])
elif best_name == 'XGBoost':
    submit_prob = xgb.predict_proba(X_submit)[:, 1]
    t_best = float(xgb_cfg['threshold'])
elif best_name == 'MLP':
    submit_prob = mlp.predict(X_submit, verbose=0).flatten()
    t_best = float(mlp_cfg['threshold'])
else:
    submit_prob = xgb.predict_proba(X_submit)[:, 1]
    t_best = float(xgb_cfg['threshold'])

# Django vẫn dùng XGBoost — lưu thêm xác suất XGB
xgb_prob = xgb.predict_proba(X_submit)[:, 1]
submit_pred = (submit_prob >= t_best).astype(int)
submission = pd.DataFrame({
    'TransactionId': submit_ids['TransactionId'],
    'FraudResult': submit_pred,
    'FraudProbability': submit_prob.round(6),
})
submission.to_csv('../reports/zindi_submission.csv', index=False)
print(submission['FraudResult'].value_counts())
print(f'Fraud dự đoán: {submit_pred.sum()} / {len(submit_pred)} ({submit_pred.mean()*100:.3f}%)')
print('Submission saved: reports/zindi_submission.csv')
print(f'XGB threshold (Django): {xgb_cfg["threshold"]}')
"""),
])

print("done")
