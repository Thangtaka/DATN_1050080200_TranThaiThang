"""
Kiểm tra đặc trưng hành vi tính trên web (từ DB) khớp với cách tính lúc huấn luyện
(fraud_detection_datn/src/features.py = notebook 02). Chạy: python manage.py test
"""
import sys
from datetime import datetime, timedelta, timezone as dt_tz

import numpy as np
import pandas as pd
from django.conf import settings
from django.test import TestCase, override_settings

from dashboard.models import Account, Customer, Transaction
from ml_engine.predictor import predictor

sys.path.insert(0, str(settings.BASE_DIR.parent / 'fraud_detection_datn'))
from src.features import add_history_features, basic_features  # noqa: E402

HISTORY_COLS = ['account_tx_so_far', 'customer_tx_so_far', 'seconds_since_last_log',
                'tx_count_1h', 'tx_count_24h', 'amount_sum_24h_log', 'amount_vs_account_mean']

T0 = datetime(2019, 1, 10, 12, 0, 0, tzinfo=dt_tz.utc)
# (phút trước giao dịch mới, amount) — có hoàn tiền (amount âm) để bắt lỗi |tổng| vs tổng |.|
HISTORY = [(60 * 30, 5000), (60 * 20, -2000), (60 * 5, 1000), (45, 20000), (10, -500)]
NEW_AMOUNT = 150000


@override_settings(REQUIRE_LOGIN=False)
class HistoryFeatureParityTest(TestCase):
    def setUp(self):
        cust = Customer.objects.create(customer_id='CustomerId_T')
        acc = Account.objects.create(account_id='AccountId_T', customer=cust)
        rows = []
        for i, (minutes_before, amount) in enumerate(HISTORY):
            ts = T0 - timedelta(minutes=minutes_before)
            Transaction.objects.create(
                transaction_id=f'TransactionId_T{i}', account=acc, customer=cust,
                amount=amount, value=abs(amount), transaction_start_time=ts)
            rows.append(dict(AccountId='AccountId_T', CustomerId='CustomerId_T',
                             Amount=amount, Value=abs(amount), TransactionStartTime=ts))
        rows.append(dict(AccountId='AccountId_T', CustomerId='CustomerId_T',
                         Amount=NEW_AMOUNT, Value=NEW_AMOUNT, TransactionStartTime=T0))
        ref = add_history_features(basic_features(pd.DataFrame(rows)))
        self.expected = ref.sort_values('ts').iloc[-1]

    def test_web_history_features_match_training(self):
        got = predictor._history_features(
            {'account_id': 'AccountId_T', 'customer_id': 'CustomerId_T'}, T0, float(NEW_AMOUNT))
        for col in HISTORY_COLS:
            self.assertTrue(np.isclose(got[col], float(self.expected[col]), rtol=1e-6),
                            f'{col}: web={got[col]} train={self.expected[col]}')

    def test_predict_output_shape(self):
        result = predictor.predict({
            'transaction_start_time': T0.isoformat(), 'account_id': 'AccountId_T',
            'customer_id': 'CustomerId_T', 'product_category': 'financial_services',
            'provider_id': 'ProviderId_1', 'channel_id': 'ChannelId_3',
            'product_id': 'ProductId_15', 'amount': NEW_AMOUNT, 'value': NEW_AMOUNT,
            'pricing_strategy': 2,
        })
        self.assertTrue(0.0 <= result['fraud_probability'] <= 1.0)
        self.assertEqual(result['is_fraud'], result['fraud_probability'] >= result['threshold_used'])
        self.assertIn(result['risk_level'], {'low', 'medium', 'high', 'critical'})
        self.assertTrue(len(result['shap_features']) > 0)
