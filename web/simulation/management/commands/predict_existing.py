"""
Predict lại các giao dịch đã có trong DB nhưng chưa có ML prediction.
Usage: python manage.py predict_existing [--fraud-only]
"""
import time
import warnings
warnings.filterwarnings('ignore')

from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = 'Predict lai cac giao dich trong DB chua co ML prediction'

    def add_arguments(self, parser):
        parser.add_argument('--fraud-only', action='store_true',
                            help='Chi predict giao dich fraud thuc te')
        parser.add_argument('--limit', type=int, default=500)

    def handle(self, *args, **options):
        from dashboard.models import (
            Transaction, FraudAlert, ModelPredictionLog
        )
        from ml_engine.predictor import predictor
        predictor.load()

        qs = Transaction.objects.filter(fraud_probability__isnull=True)
        if options['fraud_only']:
            qs = qs.filter(fraud_result=1)

        qs = qs.select_related('account', 'customer', 'product_category',
                               'provider', 'channel', 'product')[:options['limit']]
        total = qs.count()
        self.stdout.write(f'Predicting {total} transactions...')

        done = flagged = 0
        for txn in qs:
            try:
                row = {
                    'transaction_start_time': txn.transaction_start_time.isoformat(),
                    'account_id'            : txn.account.account_id if txn.account else '',
                    'customer_id'           : txn.customer.customer_id if txn.customer else '',
                    'product_category'      : str(txn.product_category) if txn.product_category else 'airtime',
                    'provider_id'           : txn.provider.provider_id if txn.provider else 'ProviderId_6',
                    'channel_id'            : txn.channel.channel_id if txn.channel else 'ChannelId_3',
                    'product_id'            : txn.product.product_id if txn.product else 'ProductId_1',
                    'amount'                : float(txn.amount),
                    'value'                 : float(txn.value),
                    'pricing_strategy'      : txn.pricing_strategy.code if txn.pricing_strategy else 2,
                }
                t0     = time.time()
                result = predictor.predict(row)
                latency= int((time.time() - t0) * 1000)

                txn.fraud_probability = result['fraud_probability']
                txn.is_flagged        = result['is_fraud']
                txn.save(update_fields=['fraud_probability', 'is_flagged'])

                ModelPredictionLog.objects.create(
                    transaction       = txn,
                    model_name        = 'RandomForest_v1',
                    model_version     = '1.0',
                    fraud_probability = result['fraud_probability'],
                    prediction_label  = 1 if result['is_fraud'] else 0,
                    threshold_used    = result['threshold_used'],
                    latency_ms        = latency,
                    top_shap_features = result.get('shap_features', []),
                )

                if result['is_fraud'] and not hasattr(txn, 'fraud_alert'):
                    try:
                        FraudAlert.objects.create(
                            transaction       = txn,
                            severity          = result['risk_level'],
                            status            = 'open',
                            fraud_probability = result['fraud_probability'],
                            alert_reason      = (
                                f"RF p={result['fraud_probability']:.4f} "
                                f"(t={result['threshold_used']}). "
                                f"Real={'FRAUD' if txn.fraud_result==1 else 'LEGIT'}"
                            ),
                        )
                        flagged += 1
                    except Exception:
                        pass

                done += 1
                if done % 100 == 0:
                    self.stdout.write(f'  {done}/{total}...')

            except Exception as e:
                self.stderr.write(f'  Error {txn.transaction_id}: {e}')

        self.stdout.write(self.style.SUCCESS(
            f'Done: {done} predicted | Flagged: {flagged}'
        ))
