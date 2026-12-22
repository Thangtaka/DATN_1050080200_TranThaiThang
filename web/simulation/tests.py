from unittest.mock import patch

from django.contrib.messages import get_messages
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings

from dashboard.models import Account, Customer, ModelPredictionLog, Transaction

FORM = {
    'account_id': 'AccountId_T', 'product_category': 'airtime', 'provider_id': 'ProviderId_6',
    'channel_id': 'ChannelId_3', 'product_id': 'ProductId_10',
    'amount': '1000', 'value': '1000', 'pricing_strategy': '2',
}
FAKE_RESULT = {'fraud_probability': 0.1, 'is_fraud': False, 'risk_level': 'low',
               'threshold_used': 0.37, 'shap_features': []}


@override_settings(REQUIRE_LOGIN=False)
class SimulationFormTest(TestCase):
    def setUp(self):
        cust = Customer.objects.create(customer_id='CustomerId_T')
        Account.objects.create(account_id='AccountId_T', customer=cust)

    def test_invalid_amount_shows_error_instead_of_crash(self):
        r = self.client.post('/simulation/predict/', {**FORM, 'amount': 'abc'})
        self.assertEqual(r.status_code, 302)
        msgs = [str(m) for m in get_messages(r.wsgi_request)]
        self.assertTrue(any('Amount' in m for m in msgs), msgs)
        self.assertEqual(Transaction.objects.count(), 0)

    def test_valid_form_saves_transaction_and_log(self):
        r = self.client.post('/simulation/predict/', FORM)
        self.assertEqual(r.status_code, 200)
        txn = Transaction.objects.get()
        self.assertTrue(txn.transaction_id.startswith('SIM_'))
        self.assertTrue(ModelPredictionLog.objects.filter(transaction=txn).exists())


@override_settings(REQUIRE_LOGIN=False)
class UploadCsvOrderTest(TestCase):
    def setUp(self):
        cust = Customer.objects.create(customer_id='CustomerId_T')
        Account.objects.create(account_id='AccountId_T', customer=cust)

    def test_rows_are_predicted_in_time_order(self):
        header = 'TransactionId,AccountId,ProductCategory,ProviderId,ChannelId,ProductId,Amount,Value,TransactionStartTime'
        rows = [  # cố tình xếp ngược thời gian
            'T3,AccountId_T,airtime,ProviderId_6,ChannelId_3,ProductId_10,300,300,2019-01-10T12:00:00Z',
            'T1,AccountId_T,airtime,ProviderId_6,ChannelId_3,ProductId_10,100,100,2019-01-10T10:00:00Z',
            'T2,AccountId_T,airtime,ProviderId_6,ChannelId_3,ProductId_10,200,200,2019-01-10T11:00:00Z',
        ]
        upload = SimpleUploadedFile('tx.csv', '\n'.join([header, *rows]).encode(), content_type='text/csv')
        seen = []

        def fake_predict(row):
            seen.append(row['transaction_start_time'])
            return FAKE_RESULT

        with patch('ml_engine.predictor.predictor.predict', side_effect=fake_predict):
            self.client.post('/simulation/upload/', {'csv_file': upload})

        self.assertEqual(len(seen), 3)
        self.assertEqual(seen, sorted(seen))


@override_settings(REQUIRE_LOGIN=False)
class ModelsPageTest(TestCase):
    def test_shows_holdout_results(self):
        r = self.client.get('/models/')
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, 'Kiểm tra trên tập test độc lập')
        self.assertContains(r, 'Random Forest')
