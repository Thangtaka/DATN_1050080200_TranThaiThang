from django.contrib import admin
from .models import (
    Currency, Country, Provider, ProductCategory, Product,
    Channel, PricingStrategy, Customer, Account, Subscription,
    Batch, Transaction, FraudAlert, ModelPredictionLog
)

@admin.register(Transaction)
class TransactionAdmin(admin.ModelAdmin):
    list_display  = ['transaction_id', 'customer', 'product_category',
                     'amount', 'channel', 'fraud_result', 'is_flagged',
                     'created_by', 'transaction_start_time']
    list_filter   = ['fraud_result', 'is_flagged', 'product_category', 'channel', 'created_by']
    search_fields = ['transaction_id', 'customer__customer_id']
    ordering      = ['-transaction_start_time']

@admin.register(FraudAlert)
class FraudAlertAdmin(admin.ModelAdmin):
    list_display  = ['transaction', 'severity', 'status',
                     'fraud_probability', 'reviewed_by', 'reviewed_at', 'created_at']
    list_filter   = ['severity', 'status', 'reviewed_by']

@admin.register(Customer)
class CustomerAdmin(admin.ModelAdmin):
    list_display  = ['customer_id', 'full_name', 'country', 'is_active']
    search_fields = ['customer_id', 'full_name']

@admin.register(Account)
class AccountAdmin(admin.ModelAdmin):
    list_display  = ['account_id', 'customer', 'balance', 'status']

admin.site.register(Currency)
admin.site.register(Country)
admin.site.register(Provider)
admin.site.register(ProductCategory)
admin.site.register(Product)
admin.site.register(Channel)
admin.site.register(PricingStrategy)
admin.site.register(Subscription)
admin.site.register(Batch)
admin.site.register(ModelPredictionLog)
