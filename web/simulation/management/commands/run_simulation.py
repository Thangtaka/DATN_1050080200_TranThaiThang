"""
Management command: giả lập replay training.csv theo timestamp
Usage:
  python manage.py run_simulation              # chạy 100 giao dịch tiếp theo
  python manage.py run_simulation --batch 50   # chạy 50 giao dịch
  python manage.py run_simulation --reset      # reset về đầu
"""
import time
import warnings
import pytz

import pandas as pd
import numpy as np

warnings.filterwarnings('ignore', category=RuntimeWarning)

from django.core.management.base import BaseCommand
from django.conf import settings
from django.utils import timezone
from django.db import transaction as db_transaction


class Command(BaseCommand):
    help = 'Gia lap replay giao dich tu training.csv theo thu tu thoi gian'

    def add_arguments(self, parser):
        parser.add_argument('--batch', type=int, default=100,
                            help='So giao dich moi lan chay (default: 100)')
        parser.add_argument('--reset', action='store_true',
                            help='Reset simulation ve dau')
        parser.add_argument('--all', action='store_true',
                            help='Chay het toan bo dataset')

    def handle(self, *args, **options):
        from dashboard.models import (
            Account, Customer, Batch, Transaction,
            ProductCategory, Provider, Channel, Product,
            PricingStrategy, Subscription, Currency, Country,
            FraudAlert, ModelPredictionLog
        )
        from simulation.models import SimulationState

        # ── Reset ──────────────────────────────────────────────
        if options['reset']:
            SimulationState.objects.all().delete()
            Transaction.objects.filter(transaction_id__startswith='SIM_').delete()
            self.stdout.write(self.style.WARNING('Simulation da reset.'))
            return

        # ── Load dataset ───────────────────────────────────────
        csv_path = settings.TRAINING_DATA
        if not csv_path.exists():
            self.stderr.write(f'Khong tim thay: {csv_path}')
            return

        df = pd.read_csv(csv_path)
        df['TransactionStartTime'] = pd.to_datetime(df['TransactionStartTime'], utc=True)
        df = df.sort_values('TransactionStartTime').reset_index(drop=True)
        total = len(df)

        # ── Offset ─────────────────────────────────────────────
        state, _ = SimulationState.objects.get_or_create(
            name='main', defaults={'offset': 0, 'total': total})

        if state.offset >= total:
            self.stdout.write(self.style.SUCCESS('Simulation da hoan thanh!'))
            return

        batch_size = total if options['all'] else options['batch']
        start = state.offset
        end   = min(start + batch_size, total)
        batch_df = df.iloc[start:end]

        self.stdout.write(f'Xu ly giao dich [{start+1} - {end}] / {total}')

        # ── Load ML model ──────────────────────────────────────
        from ml_engine.predictor import predictor
        predictor.load()

        currency = Currency.objects.filter(code='UGX').first()
        country  = Country.objects.filter(code='256').first()

        created = 0
        fraud_detected = 0
        errors = 0

        for _, row in batch_df.iterrows():
            try:
                with db_transaction.atomic():
                    txn_id = row['TransactionId']
                    if Transaction.objects.filter(transaction_id=txn_id).exists():
                        continue

                    acc  = Account.objects.filter(account_id=row['AccountId']).first()
                    cust = Customer.objects.filter(customer_id=row['CustomerId']).first()
                    if not acc or not cust:
                        continue

                    batch_obj, _ = Batch.objects.get_or_create(batch_id=row['BatchId'])
                    provider = Provider.objects.filter(provider_id=row['ProviderId']).first()
                    product  = Product.objects.filter(product_id=row['ProductId']).first()
                    cat      = ProductCategory.objects.filter(name=row['ProductCategory']).first()
                    channel  = Channel.objects.filter(channel_id=row['ChannelId']).first()
                    ps       = PricingStrategy.objects.filter(code=int(row['PricingStrategy'])).first()
                    sub      = Subscription.objects.filter(account=acc).first()

                    # Timestamp luôn UTC-aware
                    txn_time = row['TransactionStartTime']
                    if txn_time.tzinfo is None:
                        txn_time = pytz.utc.localize(txn_time)

                    txn = Transaction.objects.create(
                        transaction_id         = txn_id,
                        batch                  = batch_obj,
                        account                = acc,
                        subscription           = sub,
                        customer               = cust,
                        currency               = currency,
                        country                = country,
                        provider               = provider,
                        product                = product,
                        product_category       = cat,
                        channel                = channel,
                        pricing_strategy       = ps,
                        amount                 = float(row['Amount']),
                        value                  = float(row['Value']),
                        transaction_start_time = txn_time,
                        fraud_result           = int(row['FraudResult']),
                    )

                    # Predict
                    t0 = time.time()
                    ml_row = {
                        'transaction_start_time': txn_time.isoformat(),
                        'account_id'            : row['AccountId'],
                        'customer_id'           : row['CustomerId'],
                        'product_category'      : row['ProductCategory'],
                        'provider_id'           : row['ProviderId'],
                        'channel_id'            : row['ChannelId'],
                        'product_id'            : row['ProductId'],
                        'amount'                : float(row['Amount']),
                        'value'                 : float(row['Value']),
                        'pricing_strategy'      : int(row['PricingStrategy']),
                    }
                    result  = predictor.predict(ml_row)
                    latency = int((time.time() - t0) * 1000)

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

                    if result['is_fraud']:
                        FraudAlert.objects.create(
                            transaction       = txn,
                            severity          = result['risk_level'],
                            status            = 'open',
                            fraud_probability = result['fraud_probability'],
                            alert_reason      = (
                                f"RF p={result['fraud_probability']:.4f} "
                                f"(t={result['threshold_used']}). "
                                f"Real={'FRAUD' if row['FraudResult']==1 else 'LEGIT'} | "
                                f"Cat={row['ProductCategory']}, Amt={row['Amount']:.0f}"
                            ),
                        )
                        fraud_detected += 1

                    created += 1

            except Exception as e:
                errors += 1
                if errors <= 3:
                    self.stderr.write(f'  Error {row["TransactionId"]}: {e}')

        # Cập nhật offset
        state.offset = end
        state.save()

        self.stdout.write(self.style.SUCCESS(
            f'Done: {created} processed | Fraud: {fraud_detected} | '
            f'Errors: {errors} | Progress: {end}/{total} ({end/total*100:.1f}%)'
        ))
