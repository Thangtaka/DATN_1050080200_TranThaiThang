"""
Feature engineering dùng chung — sao chép nguyên văn từ notebook
notebooks_2/02_preprocessing_zindi.ipynb (basic_features, add_history_features).

Được dùng bởi:
  - scripts/holdout_evaluation.py  (đánh giá lại trên tập test độc lập)
  - web/ml_engine/tests.py          (kiểm tra web tính đặc trưng giống lúc train)
Nếu sửa cách tính đặc trưng ở notebook, phải sửa cả file này và web/ml_engine/predictor.py.
"""
import numpy as np
import pandas as pd

FEATURE_COLS = [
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
CAT_COLS = ['ProductCategory', 'ProviderId', 'ChannelId', 'ProductId']
# Chỉ cap biến đếm dễ lệch, giữ nguyên Amount/Value để không cắt tín hiệu fraud
COUNT_CAP_COLS = [
    'account_tx_so_far', 'customer_tx_so_far',
    'tx_count_1h', 'tx_count_24h', 'amount_vs_account_mean',
]


def basic_features(df):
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


def add_history_features(df):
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
