"""
ML Engine — load models đã train và predict giao dịch mới.

Mô hình triển khai: Random Forest (zindi_random_forest.pkl) + scaler, encoder,
cap_bounds và ngưỡng trong zindi_rf_config.pkl.
Feature hành vi lấy từ lịch sử Transaction trong DB (chỉ quá khứ) và phải tính
ĐÚNG như add_history_features() trong notebook 02_preprocessing_zindi:
  - amount_sum_24h          = tổng |amount| các giao dịch trước đó trong 24h
  - amount_vs_account_mean  = |amount| / (trung bình |amount| các giao dịch trước + 1)
"""
import math
import pickle
import json

import numpy as np
import pandas as pd
from django.conf import settings
from django.db.models import Avg, Sum
from django.db.models.functions import Abs

ML_DIR = settings.ML_MODELS_DIR


def _safe_encode(encoder, value) -> int:
    mapping = {cls: i for i, cls in enumerate(encoder.classes_)}
    return int(mapping.get(str(value), -1))


class FraudPredictor:
    _instance = None  # Singleton để tránh load lại model mỗi request

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self):
        if self._loaded:
            return
        # Random Forest tốt hơn XGBoost trên AUC-PR (time-based val)
        self.model = pickle.load(open(ML_DIR / 'zindi_random_forest.pkl', 'rb'))

        self.scaler = pickle.load(open(ML_DIR / 'zindi_scaler.pkl', 'rb'))
        self.encoders = pickle.load(open(ML_DIR / 'zindi_encoders.pkl', 'rb'))
        self.cap_bounds = pickle.load(open(ML_DIR / 'zindi_cap_bounds.pkl', 'rb'))
        self.freq_maps = pickle.load(open(ML_DIR / 'zindi_freq_maps.pkl', 'rb'))
        self.feature_names = pickle.load(open(ML_DIR / 'zindi_feature_names.pkl', 'rb'))

        try:
            with open(ML_DIR / 'zindi_rf_config.pkl', 'rb') as f:
                cfg = pickle.load(f)
        except FileNotFoundError:
            with open(ML_DIR / 'zindi_xgb_config.pkl', 'rb') as f:
                cfg = pickle.load(f)
        self.threshold = cfg['threshold']

        with open(ML_DIR / 'zindi_metadata.json') as f:
            self.metadata = json.load(f)

        self._loaded = True
        print(f'[FraudPredictor] Loaded Random Forest | threshold={self.threshold}')

    def _history_features(self, row: dict, dt, amount_abs: float) -> dict:
        """Past-only velocity features from DB; zeros if no history."""
        from datetime import timezone as dt_tz
        # Truy vấn DB bằng datetime CÓ múi giờ UTC. Với USE_TZ=True, Django hiểu
        # datetime "naive" theo TIME_ZONE (Asia/Ho_Chi_Minh, UTC+7) nên cửa sổ
        # lịch sử sẽ bị lệch 7 giờ. Thời gian naive được coi là UTC như dữ liệu gốc.
        if hasattr(dt, 'to_pydatetime'):
            dt = dt.to_pydatetime()
        if dt.tzinfo is None:
            dt_utc = dt.replace(tzinfo=dt_tz.utc)
        else:
            dt_utc = dt.astimezone(dt_tz.utc)
        empty = {
            'account_tx_so_far': 0,
            'customer_tx_so_far': 0,
            'seconds_since_last_log': math.log1p(7 * 24 * 3600),
            'tx_count_1h': 0,
            'tx_count_24h': 0,
            'amount_sum_24h_log': 0.0,
            'amount_vs_account_mean': amount_abs,
        }
        try:
            from dashboard.models import Transaction
        except Exception:
            return empty

        acc_qs = Transaction.objects.filter(
            account__account_id=row.get('account_id'),
            transaction_start_time__lt=dt_utc,
        )
        cust_qs = Transaction.objects.filter(
            customer__customer_id=row.get('customer_id'),
            transaction_start_time__lt=dt_utc,
        )

        account_tx_so_far = acc_qs.count()
        customer_tx_so_far = cust_qs.count()

        last = acc_qs.order_by('-transaction_start_time').first()
        if last is not None:
            last_dt = last.transaction_start_time
            if last_dt.tzinfo is None:
                last_dt = last_dt.replace(tzinfo=dt_tz.utc)
            seconds = max((dt_utc - last_dt).total_seconds(), 0)
        else:
            seconds = 7 * 24 * 3600

        from datetime import timedelta
        since_1h  = dt_utc - timedelta(hours=1)
        since_24h = dt_utc - timedelta(hours=24)
        tx_count_1h  = acc_qs.filter(transaction_start_time__gte=since_1h).count()
        last_24h     = acc_qs.filter(transaction_start_time__gte=since_24h)
        tx_count_24h = last_24h.count()
        # Tổng/trung bình của |amount| (không phải |tổng|): giao dịch hoàn tiền
        # có amount âm, lấy trị tuyệt đối sau khi cộng làm các giá trị triệt tiêu
        # nhau và lệch với cách tính lúc huấn luyện.
        sum_24h_abs = last_24h.aggregate(s=Sum(Abs('amount')))['s']
        sum_24h_abs = float(sum_24h_abs) if sum_24h_abs is not None else 0.0

        mean_abs = acc_qs.aggregate(m=Avg(Abs('amount')))['m']
        mean_abs = float(mean_abs) if mean_abs is not None else 0.0

        return {
            'account_tx_so_far': account_tx_so_far,
            'customer_tx_so_far': customer_tx_so_far,
            'seconds_since_last_log': math.log1p(seconds),
            'tx_count_1h': tx_count_1h,
            'tx_count_24h': tx_count_24h,
            'amount_sum_24h_log': math.log1p(sum_24h_abs),
            'amount_vs_account_mean': amount_abs / (mean_abs + 1.0),
        }

    def _feature_engineering(self, row: dict) -> pd.DataFrame:
        """Áp dụng đúng pipeline FE như notebook 02 (cải thiện)."""
        dt = pd.to_datetime(row['transaction_start_time'])
        if dt.tzinfo is not None:
            dt = dt.tz_convert('UTC').tz_localize(None)

        hour = dt.hour
        dow = dt.dayofweek
        amount = float(row['amount'])
        value = float(row['value'])
        amount_abs = abs(amount)

        feat = {
            'amount_log': math.log1p(amount_abs),
            'amount_abs': amount_abs,
            'value_log': math.log1p(value),
            'is_refund': int(amount < 0),
            'amount_value_diff': value - amount_abs,
            'hour_sin': math.sin(2 * math.pi * hour / 24),
            'hour_cos': math.cos(2 * math.pi * hour / 24),
            'dow_sin': math.sin(2 * math.pi * dow / 7),
            'dow_cos': math.cos(2 * math.pi * dow / 7),
            'is_weekend': int(dow >= 5),
            'is_night': int(hour <= 5 or hour >= 22),
            'ProductCategory_enc': _safe_encode(self.encoders['ProductCategory'], row['product_category']),
            'ProviderId_enc': _safe_encode(self.encoders['ProviderId'], row['provider_id']),
            'ChannelId_enc': _safe_encode(self.encoders['ChannelId'], row['channel_id']),
            'ProductId_enc': _safe_encode(self.encoders['ProductId'], row['product_id']),
            'PricingStrategy': int(row.get('pricing_strategy', 2)),
        }
        feat.update(self._history_features(row, dt, amount_abs))

        df = pd.DataFrame([feat])[self.feature_names]

        for col, (q1, q3) in self.cap_bounds.items():
            if col in df.columns:
                df[col] = df[col].clip(lower=q1, upper=q3)

        return df

    def predict(self, row: dict) -> dict:
        self.load()

        df_feat  = self._feature_engineering(row)
        X_scaled = self.scaler.transform(df_feat)
        prob     = float(self.model.predict_proba(X_scaled)[0][1])
        is_fraud = prob >= self.threshold

        if prob < 0.3:   risk = 'low'
        elif prob < 0.6: risk = 'medium'
        elif prob < 0.85:risk = 'high'
        else:            risk = 'critical'

        # ── SHAP explanation ──────────────────────────────────
        shap_features = self._shap_explain(X_scaled, df_feat)

        return {
            'fraud_probability': round(prob, 6),
            'is_fraud'         : bool(is_fraud),
            'risk_level'       : risk,
            'threshold_used'   : self.threshold,
            'shap_features'    : shap_features,   # top features với SHAP value
        }

    def _shap_explain(self, X_scaled: np.ndarray, df_feat: pd.DataFrame,
                      top_n: int = 8) -> list:
        """Tính SHAP values cho 1 giao dịch, trả về top_n features."""
        try:
            import shap
            if not hasattr(self, '_shap_explainer'):
                self._shap_explainer = shap.TreeExplainer(self.model)
            sv = self._shap_explainer.shap_values(X_scaled)

            # sklearn RF (new): shape (n_samples, n_features, n_classes)
            if isinstance(sv, np.ndarray) and sv.ndim == 3:
                vals = sv[0, :, 1]          # sample 0, class 1 (fraud)
            # sklearn RF (old): list of arrays [class0, class1]
            elif isinstance(sv, list) and len(sv) == 2:
                vals = np.array(sv[1])[0]   # class 1
            # single array (1, n_features)
            else:
                vals = np.array(sv).flatten()

            feat_vals = df_feat.iloc[0].values
            pairs = sorted(
                zip(self.feature_names, feat_vals, vals),
                key=lambda x: abs(x[2]), reverse=True
            )
            return [
                {'feature': f, 'value': round(float(v), 4), 'shap': round(float(s), 4)}
                for f, v, s in pairs[:top_n]
            ]
        except Exception as e:
            print(f'[SHAP] Error: {e}')
            return []


predictor = FraudPredictor()
