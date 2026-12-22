"""
REST API cho hệ thống phát hiện gian lận.

POST /api/predict/
  Body JSON: { account_id, product_category, provider_id, channel_id,
               product_id, amount, value, pricing_strategy }
  Returns:   { fraud_probability, is_fraud, risk_level, threshold_used, latency_ms }

GET /api/stats/
  Returns:   { total_tx, total_fraud, fraud_rate, open_alerts }

GET /api/recent/?limit=10
  Returns:   [ {transaction_id, amount, fraud_probability, is_fraud, timestamp}, ... ]
"""
import math
import time
import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.utils import timezone


@csrf_exempt
@require_http_methods(['POST'])
def predict(request):
    try:
        data = json.loads(request.body)
    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)

    if not isinstance(data, dict):
        return JsonResponse({'error': 'Body must be a JSON object'}, status=400)

    row, errors = _validate_predict_input(data)
    if errors:
        return JsonResponse({'error': 'Invalid input', 'details': errors}, status=400)

    from ml_engine.predictor import predictor
    row['transaction_start_time'] = timezone.now().isoformat()

    t0     = time.time()
    result = predictor.predict(row)
    result['latency_ms'] = int((time.time() - t0) * 1000)

    return JsonResponse(result)


REQUIRED_TEXT_FIELDS = ['account_id', 'product_category', 'provider_id',
                        'channel_id', 'product_id']


def _validate_predict_input(data):
    """Kiểm tra và chuẩn hóa input của /api/predict/. Trả về (row, errors)."""
    errors = {}
    row = {}

    for field in REQUIRED_TEXT_FIELDS:
        value = data.get(field)
        if value is None or str(value).strip() == '':
            errors[field] = 'required'
        else:
            row[field] = str(value).strip()
    row['customer_id'] = str(data.get('customer_id') or '').strip()

    for field in ('amount', 'value'):
        if field not in data:
            errors[field] = 'required'
            continue
        try:
            number = float(data[field])
        except (TypeError, ValueError):
            errors[field] = 'must be a number'
            continue
        if not math.isfinite(number):
            errors[field] = 'must be a finite number'
        elif field == 'value' and number < 0:
            errors[field] = 'must be >= 0'
        else:
            row[field] = number

    try:
        row['pricing_strategy'] = int(data.get('pricing_strategy', 2))
    except (TypeError, ValueError):
        errors['pricing_strategy'] = 'must be an integer'

    return row, errors


@require_http_methods(['GET'])
def stats(request):
    from dashboard.models import Transaction, FraudAlert
    from django.db.models import Count

    total_tx    = Transaction.objects.count()
    total_fraud = Transaction.objects.filter(fraud_result=1).count()
    predicted_fraud = Transaction.objects.filter(is_flagged=True).count()
    open_alerts = FraudAlert.objects.filter(status='open').count()

    return JsonResponse({
        'total_tx'       : total_tx,
        'total_fraud'    : total_fraud,
        'fraud_rate_pct' : round(total_fraud / max(total_tx, 1) * 100, 4),
        'predicted_fraud': predicted_fraud,
        'open_alerts'    : open_alerts,
    })


@require_http_methods(['GET'])
def recent(request):
    from dashboard.models import ModelPredictionLog

    try:
        limit = int(request.GET.get('limit', 10))
    except (TypeError, ValueError):
        return JsonResponse({'error': 'limit must be an integer'}, status=400)
    limit = max(1, min(limit, 100))
    logs  = ModelPredictionLog.objects.select_related(
        'transaction__account', 'transaction__product_category'
    ).order_by('-created_at')[:limit]

    from dashboard.permissions import PERM_VIEW_SENSITIVE, mask_identifier, user_can
    show_ids = user_can(request.user, PERM_VIEW_SENSITIVE)

    data = []
    for log in logs:
        txn = log.transaction
        account_id = txn.account.account_id if txn.account else None
        data.append({
            'transaction_id'  : txn.transaction_id,
            'account_id'      : account_id if show_ids or account_id is None else mask_identifier(account_id),
            'product_category': str(txn.product_category) if txn.product_category else None,
            'amount'          : float(txn.amount),
            'fraud_probability': log.fraud_probability,
            'is_fraud'        : bool(log.prediction_label),
            'fraud_result'    : txn.fraud_result,
            'risk_level'      : _risk_level(log.fraud_probability, log.threshold_used),
            'timestamp'       : txn.transaction_start_time.isoformat(),
            'latency_ms'      : log.latency_ms,
        })

    return JsonResponse({'results': data, 'count': len(data)})


def _risk_level(prob, threshold):
    if prob < 0.3:   return 'low'
    if prob < 0.6:   return 'medium'
    if prob < 0.85:  return 'high'
    return 'critical'
