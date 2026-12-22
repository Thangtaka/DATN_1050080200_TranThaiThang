import json

from django.test import TestCase, override_settings

VALID = {
    'account_id': 'AccountId_1', 'customer_id': 'CustomerId_1',
    'product_category': 'airtime', 'provider_id': 'ProviderId_6',
    'channel_id': 'ChannelId_3', 'product_id': 'ProductId_10',
    'amount': 1000, 'value': 1000, 'pricing_strategy': 2,
}


@override_settings(REQUIRE_LOGIN=False)
class PredictApiTest(TestCase):
    def post(self, body, raw=False):
        data = body if raw else json.dumps(body)
        return self.client.post('/api/predict/', data, content_type='application/json')

    def test_valid_request(self):
        r = self.post(VALID)
        self.assertEqual(r.status_code, 200)
        body = r.json()
        for key in ('fraud_probability', 'is_fraud', 'risk_level', 'threshold_used', 'latency_ms'):
            self.assertIn(key, body)

    def test_invalid_json(self):
        self.assertEqual(self.post('{not json', raw=True).status_code, 400)

    def test_missing_fields(self):
        r = self.post({'amount': 10})
        self.assertEqual(r.status_code, 400)
        self.assertIn('account_id', r.json()['details'])
        self.assertIn('value', r.json()['details'])

    def test_bad_numbers(self):
        for bad in ({'amount': 'abc'}, {'amount': 'nan'}, {'value': -5}, {'pricing_strategy': 'x'}):
            r = self.post({**VALID, **bad})
            self.assertEqual(r.status_code, 400, bad)

    def test_recent_bad_limit(self):
        self.assertEqual(self.client.get('/api/recent/?limit=abc').status_code, 400)
        self.assertEqual(self.client.get('/api/recent/?limit=5').status_code, 200)

    @override_settings(REQUIRE_LOGIN=True)
    def test_login_required_when_enabled(self):
        self.assertEqual(self.client.get('/api/stats/').status_code, 401)
        self.assertEqual(self.client.get('/').status_code, 302)
