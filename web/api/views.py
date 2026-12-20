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

    required = ['account_id', 'product_category', 'provider_id',
                'channel_id', 'product_id', 'amount', 'value']
    missing = [f for f in required if f not in data]
    if missing:
        return JsonResponse({'error': f'Missing fields: {missing}'}, status=400)

    from ml_engine.predictor import predictor
    row = {
        'transaction_start_time': timezone.now().isoformat(),
        'account_id'            : data['account_id'],
        'customer_id'           : data.get('customer_id', ''),
        'product_category'      : data['product_category'],
        'provider_id'           : data['provider_id'],
        'channel_id'            : data['channel_id'],
        'product_id'            : data['product_id'],
        'amount'                : float(data['amount']),
        'value'                 : float(data['value']),
        'pricing_strategy'      : int(data.get('pricing_strategy', 2)),
    }

    t0     = time.time()
    result = predictor.predict(row)
    result['latency_ms'] = int((time.time() - t0) * 1000)

    return JsonResponse(result)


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

    limit = min(int(request.GET.get('limit', 10)), 100)
    logs  = ModelPredictionLog.objects.select_related(
        'transaction__account', 'transaction__product_category'
    ).order_by('-created_at')[:limit]

    data = []
    for log in logs:
        txn = log.transaction
        data.append({
            'transaction_id'  : txn.transaction_id,
            'account_id'      : txn.account.account_id if txn.account else None,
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
