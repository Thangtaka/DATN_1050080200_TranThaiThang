"""
Management command: seed dữ liệu từ training.csv vào SQLite
Usage: python manage.py seed_data [--limit 1000]
"""
import os
import sys
import pandas as pd
from django.core.management.base import BaseCommand
from django.conf import settings
from django.utils import timezone
from datetime import datetime


class Command(BaseCommand):
    help = 'Seed dữ liệu từ training.csv vào database'

    def add_arguments(self, parser):
        parser.add_argument('--limit', type=int, default=5000,
                            help='Số giao dịch tối đa cần import (default: 5000)')
        parser.add_argument('--clear', action='store_true',
                            help='Xóa toàn bộ dữ liệu cũ trước khi import')

    def handle(self, *args, **options):
        from dashboard.models import (
            Currency, Country, Provider, ProductCategory, Product,
            Channel, PricingStrategy, Customer, Account, Subscription,
            Batch, Transaction
        )

        limit = options['limit']
        self.stdout.write(f'Đang đọc training.csv (limit={limit})...')

        csv_path = settings.TRAINING_DATA
        if not csv_path.exists():
            self.stderr.write(f'Không tìm thấy file: {csv_path}')
            return

        df = pd.read_csv(csv_path, nrows=limit)
        df['TransactionStartTime'] = pd.to_datetime(df['TransactionStartTime'])
        self.stdout.write(f'Đọc xong: {len(df)} giao dịch')

        # ── Xóa dữ liệu cũ nếu cần ──
        if options['clear']:
            self.stdout.write('Xóa dữ liệu cũ...')
            Transaction.objects.all().delete()
            Subscription.objects.all().delete()
            Account.objects.all().delete()
            Customer.objects.all().delete()
            Batch.objects.all().delete()
            self.stdout.write(self.style.WARNING('Đã xóa xong.'))

        # ── Seed lookup tables ──
        self.stdout.write('Seed lookup tables...')

        currency, _ = Currency.objects.get_or_create(
            code='UGX', defaults={'name': 'Ugandan Shilling', 'symbol': 'USh'})

        country, _ = Country.objects.get_or_create(
            code='256', defaults={'name': 'Uganda'})

        for pid in df['ProviderId'].unique():
            Provider.objects.get_or_create(
                provider_id=pid,
                defaults={'name': pid.replace('_', ' '), 'is_active': True})

        for cat in df['ProductCategory'].unique():
            ProductCategory.objects.get_or_create(
                name=cat, defaults={'description': cat.replace('_', ' ').title()})

        for prod_id in df['ProductId'].unique():
            # Lấy category phổ biến nhất cho product này
            cat_name = df[df['ProductId'] == prod_id]['ProductCategory'].mode()[0]
            cat_obj  = ProductCategory.objects.get(name=cat_name)
            Product.objects.get_or_create(
                product_id=prod_id,
                defaults={'name': prod_id.replace('_', ' '), 'category': cat_obj})

        channel_names = {
            'ChannelId_1': 'Web',
            'ChannelId_2': 'Android',
            'ChannelId_3': 'iOS',
            'ChannelId_5': 'USSD',
        }
        for ch in df['ChannelId'].unique():
            Channel.objects.get_or_create(
                channel_id=ch,
                defaults={'name': channel_names.get(ch, ch)})

        pricing_names = {0: 'Free', 1: 'Standard', 2: 'Premium', 4: 'Enterprise'}
        for ps in df['PricingStrategy'].unique():
            PricingStrategy.objects.get_or_create(
                code=int(ps),
                defaults={'name': pricing_names.get(int(ps), f'Strategy {ps}')})

        self.stdout.write(self.style.SUCCESS('Lookup tables OK'))

        # ── Seed Customers & Accounts ──
        self.stdout.write('Seed customers & accounts...')
        customer_ids = df['CustomerId'].unique()
        for cid in customer_ids:
            Customer.objects.get_or_create(
                customer_id=cid,
                defaults={'full_name': cid.replace('_', ' '), 'country': country})

        account_ids = df.drop_duplicates('AccountId')[['AccountId', 'CustomerId']]
        for _, row in account_ids.iterrows():
            cust = Customer.objects.get(customer_id=row['CustomerId'])
            Account.objects.get_or_create(
                account_id=row['AccountId'],
                defaults={'customer': cust, 'currency': currency,
                          'balance': 100000, 'status': 'active'})

        self.stdout.write(self.style.SUCCESS(f'Customers: {Customer.objects.count()} | Accounts: {Account.objects.count()}'))

        # ── Seed Subscriptions ──
        self.stdout.write('Seed subscriptions...')
        subs_data = df.drop_duplicates('SubscriptionId')[
            ['SubscriptionId', 'AccountId', 'ProductId', 'PricingStrategy']]
        for _, row in subs_data.iterrows():
            acc  = Account.objects.get(account_id=row['AccountId'])
            prod = Product.objects.get(product_id=row['ProductId'])
            ps   = PricingStrategy.objects.get(code=int(row['PricingStrategy']))
            Subscription.objects.get_or_create(
                subscription_id=row['SubscriptionId'],
                defaults={'account': acc, 'product': prod,
                          'pricing_strategy': ps, 'status': 'active'})

        self.stdout.write(self.style.SUCCESS(f'Subscriptions: {Subscription.objects.count()}'))

        # ── Seed Batches ──
        self.stdout.write('Seed batches...')
        for bid in df['BatchId'].unique():
            Batch.objects.get_or_create(batch_id=bid)

        # ── Seed Transactions ──
        self.stdout.write('Seed transactions...')
        created = 0
        skipped = 0

        for _, row in df.iterrows():
            if Transaction.objects.filter(transaction_id=row['TransactionId']).exists():
                skipped += 1
                continue

            acc      = Account.objects.get(account_id=row['AccountId'])
            cust     = Customer.objects.get(customer_id=row['CustomerId'])
            batch    = Batch.objects.get(batch_id=row['BatchId'])
            provider = Provider.objects.get(provider_id=row['ProviderId'])
            product  = Product.objects.get(product_id=row['ProductId'])
            cat      = ProductCategory.objects.get(name=row['ProductCategory'])
            channel  = Channel.objects.get(channel_id=row['ChannelId'])
            ps       = PricingStrategy.objects.get(code=int(row['PricingStrategy']))
            sub      = Subscription.objects.filter(
                account=acc, product=product).first()

            txn_time = row['TransactionStartTime']
            if txn_time.tzinfo is None:
                import pytz
                txn_time = pytz.utc.localize(txn_time)

            Transaction.objects.create(
                transaction_id        = row['TransactionId'],
                batch                 = batch,
                account               = acc,
                subscription          = sub,
                customer              = cust,
                currency              = currency,
                country               = country,
                provider              = provider,
                product               = product,
                product_category      = cat,
                channel               = channel,
                pricing_strategy      = ps,
                amount                = float(row['Amount']),
                value                 = float(row['Value']),
                transaction_start_time= txn_time,
                fraud_result          = int(row['FraudResult']),
                is_flagged            = bool(row['FraudResult'] == 1),
            )
            created += 1

            if created % 500 == 0:
                self.stdout.write(f'  ... {created} giao dịch đã import')

        self.stdout.write(self.style.SUCCESS(
            f'\nHoàn thành! Created={created} | Skipped={skipped}'
        ))
        self.stdout.write(self.style.SUCCESS(
            f'Tổng transactions trong DB: {Transaction.objects.count()}'
        ))
        self.stdout.write(self.style.SUCCESS(
            f'Fraud: {Transaction.objects.filter(fraud_result=1).count()} '
            f'({Transaction.objects.filter(fraud_result=1).count()/max(Transaction.objects.count(),1)*100:.2f}%)'
        ))
