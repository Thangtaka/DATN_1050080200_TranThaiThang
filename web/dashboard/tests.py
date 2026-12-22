from datetime import datetime, timedelta, timezone as dt_tz

from django.test import TestCase, override_settings

from .models import Account, Customer, FraudAlert, Transaction

T0 = datetime(2019, 1, 10, 12, 0, tzinfo=dt_tz.utc)


def make_transactions(n, **extra):
    cust, _ = Customer.objects.get_or_create(customer_id='CustomerId_T')
    acc, _ = Account.objects.get_or_create(account_id='AccountId_T', customer=cust)
    start = Transaction.objects.count()
    return [Transaction.objects.create(
        transaction_id=f'T{start + i}', account=acc, customer=cust, amount=100, value=100,
        transaction_start_time=T0 + timedelta(minutes=start + i), **extra) for i in range(n)]


@override_settings(REQUIRE_LOGIN=False)
class PaginationTest(TestCase):
    def test_page_links_do_not_repeat_old_page(self):
        make_transactions(120, fraud_result=0)
        r = self.client.get('/transactions/?page=2&fraud=0')
        self.assertEqual(r.context['page_obj'].number, 2)
        self.assertEqual(r.context['querystring'], 'fraud=0')
        self.assertContains(r, 'href="?page=3&fraud=0"')
        self.assertNotContains(r, 'page=2&page')


@override_settings(REQUIRE_LOGIN=False)
class AlertsPageTest(TestCase):
    def test_status_filter_and_counts(self):
        txns = make_transactions(3)
        for txn, status in zip(txns, ['open', 'open', 'resolved']):
            FraudAlert.objects.create(transaction=txn, severity='high', status=status, fraud_probability=0.9)
        r = self.client.get('/alerts/?status=open')
        self.assertEqual(len(r.context['alerts']), 2)
        self.assertEqual(r.context['status_counts'], {'all': 3, 'open': 2, 'resolved': 1, 'false_alarm': 0})


@override_settings(REQUIRE_LOGIN=False)
class DashboardMetricsTest(TestCase):
    def test_live_metrics_from_labelled_predictions(self):
        make_transactions(2, fraud_result=1, fraud_probability=0.9, is_flagged=True)   # TP
        make_transactions(1, fraud_result=0, fraud_probability=0.8, is_flagged=True)   # FP
        make_transactions(1, fraud_result=1, fraud_probability=0.1, is_flagged=False)  # FN
        make_transactions(5, fraud_result=0, fraud_probability=0.05, is_flagged=False) # TN
        make_transactions(3, fraud_result=0)                                           # chưa dự đoán
        r = self.client.get('/')
        live = r.context['live_metrics']
        self.assertEqual((live['n'], live['tp'], live['fp'], live['fn']), (9, 2, 1, 1))
        self.assertAlmostEqual(live['precision'], 0.6667)
        self.assertAlmostEqual(live['recall'], 0.6667)
        self.assertEqual(r.context['rf_metrics']['threshold'], 0.37)

    def test_category_fraud_table(self):
        from .models import ProductCategory
        fin = ProductCategory.objects.create(name='financial_services')
        air = ProductCategory.objects.create(name='airtime')
        make_transactions(3, product_category=fin, fraud_result=0)
        make_transactions(1, product_category=fin, fraud_result=1, is_flagged=True)
        make_transactions(4, product_category=air, fraud_result=0)
        table = self.client.get('/').context['category_table']
        self.assertEqual([r['name'] for r in table], ['financial_services', 'airtime'])
        self.assertEqual((table[0]['total'], table[0]['fraud'], table[0]['flagged'], table[0]['rate']), (4, 1, 1, 25.0))
        self.assertEqual(table[0]['bar'], 100)
