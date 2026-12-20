"""
Tính lại SHAP cho các logs cũ chưa có top_shap_features.
Usage: python manage.py fix_shap [--limit 500]
"""
import time
import warnings
warnings.filterwarnings('ignore')

from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = 'Tinh lai SHAP cho logs cu chua co top_shap_features'

    def add_arguments(self, parser):
        parser.add_argument('--limit', type=int, default=1000)

    def handle(self, *args, **options):
        from dashboard.models import ModelPredictionLog, Transaction
        from ml_engine.predictor import predictor
        predictor.load()

        # Lấy logs chưa có SHAP (null hoặc [])
        from django.db.models import Q
        logs = ModelPredictionLog.objects.filter(
            Q(top_shap_features__isnull=True) | Q(top_shap_features=[])
        ).select_related(
            'transaction__account', 'transaction__customer',
            'transaction__product_category', 'transaction__provider',
            'transaction__channel', 'transaction__product',
            'transaction__pricing_strategy'
        )[:options['limit']]

        total = logs.count()
        self.stdout.write(f'Re-computing SHAP for {total} logs...')

        done = errors = 0
        for log in logs:
            try:
                txn = log.transaction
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
                result = predictor.predict(row)
                shap   = result.get('shap_features', [])

                log.top_shap_features = shap
                log.model_name        = 'RandomForest_v1'
                log.save(update_fields=['top_shap_features', 'model_name'])

                done += 1
                if done % 200 == 0:
                    self.stdout.write(f'  {done}/{total}...')

            except Exception as e:
                errors += 1
                if errors <= 3:
                    self.stderr.write(f'  Error log#{log.pk}: {e}')

        self.stdout.write(self.style.SUCCESS(
            f'Done: {done} updated | Errors: {errors}'
        ))
