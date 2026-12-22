# Create your models here.
from django.db import models
from django.contrib.auth.models import User


# 1. Bảng tra cứu (Lookup tables)

class Currency(models.Model):
    code        = models.CharField(max_length=10, unique=True)
    name        = models.CharField(max_length=100, blank=True)
    symbol      = models.CharField(max_length=10, blank=True)
    created_at  = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table    = "currency"
        verbose_name = "Currency"

    def __str__(self):
        return self.code


class Country(models.Model):
    code        = models.CharField(max_length=10, unique=True)   # VD: 256 (Uganda)
    name        = models.CharField(max_length=200, blank=True)
    created_at  = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table    = "country"
        verbose_name = "Country"

    def __str__(self):
        return f"{self.code} - {self.name}"


class Provider(models.Model):
    provider_id  = models.CharField(max_length=50, unique=True)   # ProviderId gốc
    name         = models.CharField(max_length=200, blank=True)
    description  = models.TextField(blank=True)
    is_active    = models.BooleanField(default=True)
    created_at   = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table    = "provider"
        verbose_name = "Provider"

    def __str__(self):
        return self.provider_id


class ProductCategory(models.Model):
    name        = models.CharField(max_length=100, unique=True)   # ProductCategory gốc
    description = models.TextField(blank=True)
    created_at  = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table    = "product_category"
        verbose_name = "Product Category"
        verbose_name_plural = "Product Categories"

    def __str__(self):
        return self.name


class Product(models.Model):
    product_id  = models.CharField(max_length=50, unique=True)    # ProductId gốc
    name        = models.CharField(max_length=200, blank=True)
    category    = models.ForeignKey(
        ProductCategory,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="products"
    )
    is_active   = models.BooleanField(default=True)
    created_at  = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table    = "product"
        verbose_name = "Product"

    def __str__(self):
        return f"{self.product_id} - {self.name}"


class Channel(models.Model):
    channel_id   = models.CharField(max_length=50, unique=True)   # ChannelId gốc
    name         = models.CharField(max_length=100, blank=True)   # VD: Web, Android, iOS
    description  = models.TextField(blank=True)
    created_at   = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table    = "channel"
        verbose_name = "Channel"

    def __str__(self):
        return f"{self.channel_id} - {self.name}"


class PricingStrategy(models.Model):
    STRATEGY_CHOICES = [
        (0, "Free"),
        (1, "Standard"),
        (2, "Premium"),
        (4, "Enterprise"),
    ]
    code        = models.IntegerField(unique=True, choices=STRATEGY_CHOICES)
    name        = models.CharField(max_length=100, blank=True)
    description = models.TextField(blank=True)
    created_at  = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table    = "pricing_strategy"
        verbose_name = "Pricing Strategy"
        verbose_name_plural = "Pricing Strategies"

    def __str__(self):
        return f"{self.code} - {self.get_code_display()}"


# ── 2. Khách hàng & Tài khoản ────────────────────────────────────────────────

class Customer(models.Model):
    customer_id  = models.CharField(max_length=50, unique=True)   # CustomerId gốc
    user         = models.OneToOneField(
        User,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="customer"
    )
    full_name    = models.CharField(max_length=200, blank=True)
    email        = models.EmailField(blank=True)
    phone        = models.CharField(max_length=20, blank=True)
    country      = models.ForeignKey(
        Country,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="customers"
    )
    is_active    = models.BooleanField(default=True)
    created_at   = models.DateTimeField(auto_now_add=True)
    updated_at   = models.DateTimeField(auto_now=True)

    class Meta:
        db_table    = "customer"
        verbose_name = "Customer"

    def __str__(self):
        return self.customer_id


class Account(models.Model):
    STATUS_CHOICES = [
        ("active",    "Active"),
        ("suspended", "Suspended"),
        ("closed",    "Closed"),
    ]
    account_id   = models.CharField(max_length=50, unique=True)   # AccountId gốc
    customer     = models.ForeignKey(
        Customer,
        on_delete=models.CASCADE,
        related_name="accounts"
    )
    currency     = models.ForeignKey(
        Currency,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="accounts"
    )
    balance      = models.DecimalField(max_digits=18, decimal_places=2, default=0)
    status       = models.CharField(max_length=20, choices=STATUS_CHOICES, default="active")
    created_at   = models.DateTimeField(auto_now_add=True)
    updated_at   = models.DateTimeField(auto_now=True)

    class Meta:
        db_table    = "account"
        verbose_name = "Account"

    def __str__(self):
        return f"{self.account_id} ({self.customer})"


class Subscription(models.Model):
    STATUS_CHOICES = [
        ("active",    "Active"),
        ("expired",   "Expired"),
        ("cancelled", "Cancelled"),
    ]
    subscription_id  = models.CharField(max_length=50, unique=True)  # SubscriptionId gốc
    account          = models.ForeignKey(
        Account,
        on_delete=models.CASCADE,
        related_name="subscriptions"
    )
    product          = models.ForeignKey(
        Product,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="subscriptions"
    )
    pricing_strategy = models.ForeignKey(
        PricingStrategy,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="subscriptions"
    )
    status           = models.CharField(max_length=20, choices=STATUS_CHOICES, default="active")
    start_date       = models.DateTimeField(null=True, blank=True)
    end_date         = models.DateTimeField(null=True, blank=True)
    created_at       = models.DateTimeField(auto_now_add=True)
    updated_at       = models.DateTimeField(auto_now=True)

    class Meta:
        db_table    = "subscription"
        verbose_name = "Subscription"

    def __str__(self):
        return self.subscription_id


# ── 3. Giao dịch (bảng chính — ánh xạ trực tiếp dataset) ────────────────────

class Batch(models.Model):
    batch_id     = models.CharField(max_length=50, unique=True)   # BatchId gốc
    description  = models.TextField(blank=True)
    processed_at = models.DateTimeField(null=True, blank=True)
    created_at   = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table    = "batch"
        verbose_name = "Batch"

    def __str__(self):
        return self.batch_id


class Transaction(models.Model):
    """
    Giao dịch thanh toán — bảng chính, ánh xạ 1-1 với dataset gốc.

    Mỗi cột trong dataset gốc đều có mặt:
        TransactionId, BatchId, AccountId, SubscriptionId, CustomerId,
        CurrencyCode, CountryCode, ProviderId, ProductId, ProductCategory,
        ChannelId, Amount, Value, TransactionStartTime,
        PricingStrategy, FraudResult
    """
    FRAUD_RESULT_CHOICES = [
        (0, "Legitimate"),
        (1, "Fraud"),
    ]

    # ── Định danh ──────────────────────────────────────────────
    transaction_id       = models.CharField(max_length=100, unique=True)  # TransactionId
    batch                = models.ForeignKey(
        Batch,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="transactions"
    )

    # ── Tài khoản & Khách hàng ─────────────────────────────────
    account              = models.ForeignKey(
        Account,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="transactions"
    )
    subscription         = models.ForeignKey(
        Subscription,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="transactions"
    )
    customer             = models.ForeignKey(
        Customer,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="transactions"
    )

    # ── Địa lý & Tiền tệ ───────────────────────────────────────
    currency             = models.ForeignKey(
        Currency,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="transactions"
    )
    country              = models.ForeignKey(
        Country,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="transactions"
    )

    # ── Nhà cung cấp & Sản phẩm ────────────────────────────────
    provider             = models.ForeignKey(
        Provider,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="transactions"
    )
    product              = models.ForeignKey(
        Product,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="transactions"
    )
    product_category     = models.ForeignKey(
        ProductCategory,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="transactions"
    )

    # ── Kênh & Định giá ────────────────────────────────────────
    channel              = models.ForeignKey(
        Channel,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="transactions"
    )
    pricing_strategy     = models.ForeignKey(
        PricingStrategy,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="transactions"
    )

    # ── Số tiền ────────────────────────────────────────────────
    amount               = models.DecimalField(max_digits=18, decimal_places=2)   # Amount (có thể âm = hoàn tiền)
    value                = models.DecimalField(max_digits=18, decimal_places=2)   # Value (giá trị tuyệt đối)

    # ── Thời gian ──────────────────────────────────────────────
    transaction_start_time = models.DateTimeField()                               # TransactionStartTime

    # ── Nhãn phát hiện gian lận ────────────────────────────────
    fraud_result         = models.IntegerField(
        choices=FRAUD_RESULT_CHOICES,
        null=True,
        blank=True,
        help_text="0=Legitimate, 1=Fraud. Null nếu chưa được dự đoán."
    )

    # ── Kết quả dự đoán từ ML model ────────────────────────────
    fraud_probability    = models.FloatField(
        null=True, blank=True,
        help_text="Xác suất gian lận từ mô hình ML [0.0 - 1.0]"
    )
    is_flagged           = models.BooleanField(
        default=False,
        help_text="True nếu hệ thống tự động gắn cờ đáng ngờ"
    )

    # ── Metadata ───────────────────────────────────────────────
    created_by           = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="created_transactions",
        help_text="Người tạo giao dịch (trang Mô phỏng / upload CSV); trống nếu nạp từ dữ liệu"
    )
    created_at           = models.DateTimeField(auto_now_add=True)
    updated_at           = models.DateTimeField(auto_now=True)

    class Meta:
        db_table    = "transaction"
        verbose_name = "Transaction"
        ordering    = ["-transaction_start_time"]
        permissions = [
            ("run_simulation", "Dùng trang Mô phỏng: nhập tay, upload CSV"),
            ("run_batch_simulation", "Chạy mô phỏng hàng loạt và reset"),
            ("view_sensitive", "Xem đầy đủ mã tài khoản / khách hàng"),
        ]
        indexes     = [
            models.Index(fields=["transaction_id"]),
            models.Index(fields=["customer"]),
            models.Index(fields=["account"]),
            models.Index(fields=["transaction_start_time"]),
            models.Index(fields=["fraud_result"]),
            models.Index(fields=["is_flagged"]),
        ]

    def __str__(self):
        return f"{self.transaction_id} | {self.amount} | fraud={self.fraud_result}"

    @property
    def is_fraud(self):
        return self.fraud_result == 1

    @property
    def is_debit(self):
        """Amount âm = tiền ra (mua hàng, rút tiền)"""
        return self.amount < 0


# ── 4. Nhật ký & Phân tích ───────────────────────────────────────────────────

class FraudAlert(models.Model):
    """Cảnh báo gian lận được sinh ra bởi hệ thống ML"""
    SEVERITY_CHOICES = [
        ("low",      "Low"),
        ("medium",   "Medium"),
        ("high",     "High"),
        ("critical", "Critical"),
    ]
    STATUS_CHOICES = [
        ("open",       "Open"),
        ("reviewing",  "Reviewing"),
        ("resolved",   "Resolved"),
        ("false_alarm","False Alarm"),
    ]
    transaction      = models.OneToOneField(
        Transaction,
        on_delete=models.CASCADE,
        related_name="fraud_alert"
    )
    severity         = models.CharField(max_length=20, choices=SEVERITY_CHOICES, default="medium")
    status           = models.CharField(max_length=20, choices=STATUS_CHOICES,   default="open")
    fraud_probability = models.FloatField()
    alert_reason     = models.TextField(blank=True,
        help_text="Lý do gắn cờ — top SHAP features hoặc rule vi phạm"
    )
    reviewed_by      = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name="reviewed_alerts"
    )
    reviewed_at      = models.DateTimeField(null=True, blank=True)
    note             = models.TextField(blank=True)
    created_at       = models.DateTimeField(auto_now_add=True)
    updated_at       = models.DateTimeField(auto_now=True)

    class Meta:
        db_table    = "fraud_alert"
        verbose_name = "Fraud Alert"
        ordering    = ["-created_at"]
        permissions = [
            ("review_alert", "Xử lý cảnh báo (Resolve / False alarm)"),
        ]

    def __str__(self):
        return f"Alert [{self.severity}] → {self.transaction_id}"


class ModelPredictionLog(models.Model):
    """Lưu lịch sử mỗi lần model ML chạy dự đoán trên 1 giao dịch"""
    transaction      = models.ForeignKey(
        Transaction,
        on_delete=models.CASCADE,
        related_name="prediction_logs"
    )
    model_name       = models.CharField(max_length=100,
        help_text="VD: XGBoost_v2, Autoencoder_v1"
    )
    model_version    = models.CharField(max_length=50, blank=True)
    fraud_probability = models.FloatField()
    prediction_label = models.IntegerField(
        choices=[(0,"Legitimate"),(1,"Fraud")]
    )
    threshold_used   = models.FloatField(
        help_text="Ngưỡng phân loại dùng để quyết định nhãn"
    )
    top_shap_features = models.JSONField(
        null=True, blank=True,
        help_text="Top 5 SHAP features dạng JSON: [{'feature':'V17','value':-2.3,'shap':0.45}]"
    )
    latency_ms       = models.IntegerField(null=True, blank=True,
        help_text="Thời gian inference tính bằng milliseconds"
    )
    created_at       = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table    = "model_prediction_log"
        verbose_name = "Model Prediction Log"
        ordering    = ["-created_at"]

    def __str__(self):
        return f"{self.model_name} | txn={self.transaction_id} | p={self.fraud_probability:.3f}"