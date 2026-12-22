import csv
import json
from django.shortcuts import render, get_object_or_404, redirect
from django.core.paginator import Paginator
from django.contrib import messages

from .permissions import PERM_REVIEW_ALERT, permission_required
from django.utils import timezone
from django.db.models import Count, Q, Avg, Sum

from .models import (Transaction, Customer, FraudAlert,
                     ProductCategory, ModelPredictionLog, Channel, Provider)


def index(request):
    total_tx        = Transaction.objects.count()
    total_fraud     = Transaction.objects.filter(fraud_result=1).count()
    total_predicted = Transaction.objects.filter(is_flagged=True).count()
    fraud_rate      = round(total_fraud / max(total_tx, 1) * 100, 3)
    open_alerts     = FraudAlert.objects.filter(status='open').count()
    total_customers = Customer.objects.count()
    avg_latency     = ModelPredictionLog.objects.aggregate(a=Avg('latency_ms'))['a']

    # ── Biểu đồ 1: Giao dịch theo danh mục (stacked bar) ──
    cats = Transaction.objects.values('product_category__name').annotate(
        legit=Count('pk', filter=Q(fraud_result=0)),
        fraud=Count('pk', filter=Q(fraud_result=1)),
        flagged=Count('pk', filter=Q(is_flagged=True)),
    ).order_by('product_category__name')
    category_labels = json.dumps([c['product_category__name'] or 'N/A' for c in cats])
    category_legit  = json.dumps([c['legit'] for c in cats])
    category_fraud  = json.dumps([c['fraud'] for c in cats])

    # Bảng tỷ lệ gian lận theo danh mục (cột đỏ trên biểu đồ quá nhỏ để nhìn thấy)
    category_table = []
    for c in cats:
        total = c['legit'] + c['fraud']
        if not total:
            continue
        category_table.append({
            'name'   : c['product_category__name'] or 'N/A',
            'total'  : total,
            'fraud'  : c['fraud'],
            'flagged': c['flagged'],
            'rate'   : round(c['fraud'] / total * 100, 2),
        })
    category_table.sort(key=lambda r: (-r['rate'], -r['total']))
    max_rate = max((r['rate'] for r in category_table), default=0) or 1
    for r in category_table:
        r['bar'] = round(r['rate'] / max_rate * 100)

    # ── Biểu đồ 2: Fraud rate theo giờ trong ngày (line) ──
    from django.db.models.functions import ExtractHour
    hour_data = (
        Transaction.objects
        .annotate(hour=ExtractHour('transaction_start_time'))
        .values('hour')
        .annotate(total=Count('pk'), fraud=Count('pk', filter=Q(fraud_result=1)))
        .order_by('hour')
    )
    hour_labels      = json.dumps([f'{h["hour"]:02d}h' for h in hour_data])
    hour_fraud_rate  = json.dumps([
        round(h['fraud'] / max(h['total'], 1) * 100, 2) for h in hour_data
    ])
    hour_total       = json.dumps([h['total'] for h in hour_data])

    # ── Biểu đồ 3: Top 5 kênh theo fraud rate (horizontal bar) ──
    channels = (
        Transaction.objects
        .values('channel__channel_id', 'channel__name')
        .annotate(total=Count('pk'), fraud=Count('pk', filter=Q(fraud_result=1)))
        .filter(total__gte=10)
        .order_by('-fraud')[:6]
    )
    channel_labels    = json.dumps([c['channel__channel_id'] or 'N/A' for c in channels])
    channel_fraud_pct = json.dumps([
        round(c['fraud'] / max(c['total'], 1) * 100, 2) for c in channels
    ])

    # ── Biểu đồ 4: Fraud probability distribution (histogram) ──
    import numpy as np
    probs = list(
        ModelPredictionLog.objects
        .values_list('fraud_probability', flat=True)
        .order_by('fraud_probability')[:5000]
    )
    if probs:
        hist, edges = np.histogram(probs, bins=20, range=(0, 1))
        hist_labels = json.dumps([f'{edges[i]:.2f}' for i in range(len(edges)-1)])
        hist_values = json.dumps(hist.tolist())
    else:
        hist_labels = json.dumps([])
        hist_values = json.dumps([])

    # ── Giao dịch gần đây ──
    recent_transactions = Transaction.objects.select_related(
        'customer', 'product_category', 'channel'
    ).order_by('-transaction_start_time')[:10]

    return render(request, 'dashboard/index.html', {
        'stats': {
            'total_tx'       : total_tx,
            'total_fraud'    : total_fraud,
            'total_predicted': total_predicted,
            'fraud_rate'     : fraud_rate,
            'open_alerts'    : open_alerts,
            'total_customers': total_customers,
            'avg_latency'    : round(avg_latency, 1) if avg_latency else 0,
        },
        # Chart data
        'category_labels'    : category_labels,
        'category_legit'     : category_legit,
        'category_fraud'     : category_fraud,
        'hour_labels'        : hour_labels,
        'hour_fraud_rate'    : hour_fraud_rate,
        'hour_total'         : hour_total,
        'channel_labels'     : channel_labels,
        'channel_fraud_pct'  : channel_fraud_pct,
        'hist_labels'        : hist_labels,
        'hist_values'        : hist_values,
        'recent_transactions': recent_transactions,
        'category_table'     : category_table,
        'rf_metrics'         : _rf_offline_metrics(),
        'live_metrics'       : _live_metrics(),
    })


RF_DEFAULT_METRICS = {'precision': 0.7821, 'recall': 0.9242, 'f1': 0.8472,
                      'auc_pr': 0.8814, 'threshold': 0.37}


def _rf_offline_metrics():
    """Chỉ số Random Forest từ reports/zindi_model_comparison.csv (kết quả notebook)."""
    from django.conf import settings
    path = settings.BASE_DIR.parent / 'fraud_detection_datn' / 'reports' / 'zindi_model_comparison.csv'
    try:
        with open(path, encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if row.get('Model') == 'Random Forest':
                    return {'precision': float(row['Precision']), 'recall': float(row['Recall']),
                            'f1': float(row['F1']), 'auc_pr': float(row['AUC-PR']),
                            'threshold': float(row['Threshold'])}
    except (OSError, KeyError, ValueError):
        pass
    return RF_DEFAULT_METRICS


def _live_metrics():
    """Hiệu suất thực tế trên các giao dịch trong DB vừa có nhãn thật vừa đã được dự đoán."""
    qs = Transaction.objects.filter(fraud_result__isnull=False, fraud_probability__isnull=False)
    agg = qs.aggregate(
        n=Count('pk'),
        tp=Count('pk', filter=Q(is_flagged=True, fraud_result=1)),
        fp=Count('pk', filter=Q(is_flagged=True, fraud_result=0)),
        fn=Count('pk', filter=Q(is_flagged=False, fraud_result=1)),
    )
    if not agg['n']:
        return None
    tp, fp, fn = agg['tp'], agg['fp'], agg['fn']
    agg['precision'] = round(tp / (tp + fp), 4) if tp + fp else None
    agg['recall'] = round(tp / (tp + fn), 4) if tp + fn else None
    return agg


def _querystring_without_page(request):
    """Tham số lọc hiện tại (bỏ 'page') để gắn vào link phân trang.
    Nếu giữ cả 'page' cũ, QueryDict.get() lấy giá trị cuối nên trang không đổi."""
    params = request.GET.copy()
    params.pop('page', None)
    return params.urlencode()


def transactions(request):
    qs = Transaction.objects.select_related(
        'customer', 'product_category', 'channel'
    ).order_by('-transaction_start_time')

    # Filter
    category = request.GET.get('category')
    fraud    = request.GET.get('fraud')
    q        = request.GET.get('q')

    if category:
        qs = qs.filter(product_category__name=category)
    if fraud in ('0', '1'):
        qs = qs.filter(fraud_result=int(fraud))
    elif fraud == 'flagged':
        qs = qs.filter(is_flagged=True)
    if q:
        qs = qs.filter(transaction_id__icontains=q)

    paginator = Paginator(qs, 50)
    page_obj  = paginator.get_page(request.GET.get('page'))

    categories = ProductCategory.objects.values_list('name', flat=True)

    return render(request, 'dashboard/transactions.html', {
        'page_obj'   : page_obj,
        'categories' : categories,
        'querystring': _querystring_without_page(request),
    })


def alerts(request):
    alerts_qs = FraudAlert.objects.select_related('transaction').order_by('-created_at')

    status = request.GET.get('status', '')
    if status in ('open', 'resolved', 'false_alarm'):
        alerts_qs = alerts_qs.filter(status=status)
    else:
        status = ''

    counts = dict(FraudAlert.objects.values_list('status').annotate(n=Count('pk')))
    page_obj = Paginator(alerts_qs, 50).get_page(request.GET.get('page'))

    return render(request, 'dashboard/alerts.html', {
        'alerts'       : page_obj,
        'page_obj'     : page_obj,
        'status'       : status,
        'status_counts': {
            'all'        : sum(counts.values()),
            'open'       : counts.get('open', 0),
            'resolved'   : counts.get('resolved', 0),
            'false_alarm': counts.get('false_alarm', 0),
        },
        'querystring'  : _querystring_without_page(request),
    })


@permission_required(PERM_REVIEW_ALERT)
def resolve_alert(request, pk):
    if request.method == 'POST':
        alert = get_object_or_404(FraudAlert, pk=pk)
        alert.status      = 'resolved'
        alert.reviewed_at = timezone.now()
        if request.user.is_authenticated:
            alert.reviewed_by = request.user
        alert.save()
        messages.success(request, f'Alert #{pk} đã được resolve.')
    return redirect('dashboard:alerts')


@permission_required(PERM_REVIEW_ALERT)
def false_alarm(request, pk):
    if request.method == 'POST':
        alert = get_object_or_404(FraudAlert, pk=pk)
        alert.status      = 'false_alarm'
        alert.reviewed_at = timezone.now()
        if request.user.is_authenticated:
            alert.reviewed_by = request.user
        alert.save()
        messages.info(request, f'Alert #{pk} đã đánh dấu False Alarm.')
    return redirect('dashboard:alerts')


def transaction_detail(request, transaction_id):
    txn   = get_object_or_404(Transaction, transaction_id=transaction_id)
    log   = txn.prediction_logs.order_by('-created_at').first()
    alert = getattr(txn, 'fraud_alert', None)

    # Tạo lý do gắn cờ bằng ngôn ngữ tự nhiên từ SHAP
    flag_reasons = []
    if log and log.top_shap_features:
        for feat in log.top_shap_features:
            if feat['shap'] <= 0:
                continue  # chỉ lấy features đẩy fraud lên
            name = feat['feature']
            val  = feat['value']
            shap = feat['shap']
            if name == 'amount_abs':
                flag_reasons.append(f"Số tiền giao dịch cao bất thường ({val:,.0f} UGX)")
            elif name == 'amount_log':
                flag_reasons.append(f"Log(amount) cao ({val:.2f}), tương ứng giao dịch lớn")
            elif name == 'value_log':
                flag_reasons.append(f"Giá trị giao dịch cao ({val:.2f})")
            elif name == 'is_refund':
                flag_reasons.append("Đây là giao dịch hoàn tiền (refund)")
            elif name == 'amount_value_diff':
                flag_reasons.append(f"Chênh lệch Amount-Value lớn ({val:,.0f})")
            elif name == 'tx_count_1h':
                flag_reasons.append(f"Tài khoản thực hiện {int(val)} GD trong 1 giờ qua")
            elif name == 'tx_count_24h':
                flag_reasons.append(f"Tài khoản thực hiện {int(val)} GD trong 24 giờ qua")
            elif name == 'amount_vs_account_mean':
                flag_reasons.append(f"Số tiền gấp {val:.1f}x mức trung bình tài khoản")
            elif name == 'is_night':
                flag_reasons.append("Giao dịch vào giờ đêm khuya (22h-6h)")
            elif name == 'seconds_since_last_log':
                flag_reasons.append("Khoảng cách với giao dịch trước rất ngắn")
            elif name == 'ProductCategory_enc':
                flag_reasons.append(f"Danh mục sản phẩm có rủi ro cao")
            elif name == 'ProviderId_enc':
                flag_reasons.append(f"Provider có tỷ lệ fraud cao")

    # Base value của RF trên Zindi (~0.2% fraud rate)
    base_value = round(0.00172, 4)

    return render(request, 'dashboard/transaction_detail.html', {
        'txn'         : txn,
        'log'         : log,
        'alert'       : alert,
        'flag_reasons': flag_reasons,
        'base_value'  : base_value,
    })


def models_view(request):
    # Đọc kết quả từ CSV đã lưu
    import pandas as pd
    from django.conf import settings

    csv_path = settings.BASE_DIR.parent / 'fraud_detection_datn' / 'reports' / 'zindi_model_comparison.csv'
    model_results = []

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        type_map = {
            'Logistic Regression': 'supervised',
            'Random Forest'      : 'supervised',
            'XGBoost'            : 'supervised',
            'MLP'                : 'supervised',
            'Autoencoder'        : 'unsupervised',
            'Isolation Forest'   : 'unsupervised',
        }
        for _, row in df.iterrows():
            name = row.get('Model', '')
            model_results.append({
                'name'     : name,
                'type'     : type_map.get(name, 'supervised'),
                'auc_pr'   : round(float(row.get('AUC-PR', 0)), 4),
                'auc_roc'  : round(float(row.get('AUC-ROC', 0)), 4),
                'f1'       : round(float(row.get('F1', 0)), 4),
                'precision': round(float(row.get('Precision', 0)), 4),
                'recall'   : round(float(row.get('Recall', 0)), 4),
                'threshold': row.get('Threshold', 0.5),
            })

    # Kết quả kiểm tra lại trên tập test độc lập (scripts/holdout_evaluation.py)
    holdout = None
    holdout_path = csv_path.parent / 'holdout_results.json'
    if holdout_path.exists():
        import json
        try:
            holdout = json.loads(holdout_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            holdout = None

    return render(request, 'dashboard/models.html', {
        'model_results': model_results,
        'holdout'      : holdout,
    })
