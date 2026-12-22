import uuid
import time
import io
import pandas as pd
from django.shortcuts import render, redirect
from django.utils import timezone
from django.contrib import messages
from django.http import JsonResponse
from django.views.decorators.http import require_POST

from dashboard.models import (
    Account, ProductCategory, Provider, Channel, Product,
    Transaction, Customer, Batch, Subscription, PricingStrategy,
    FraudAlert, ModelPredictionLog, Currency, Country
)
from simulation.models import SimulationState
from dashboard.permissions import (PERM_RUN_BATCH, PERM_RUN_SIMULATION,
                                   permission_required)


# ── Trang chính Simulation ─────────────────────────────────────────
@permission_required(PERM_RUN_SIMULATION)
def index(request):
    state = SimulationState.objects.filter(name='main').first()

    context = {
        # Form nhập tay
        'accounts'   : Account.objects.all()[:50],
        'categories' : ProductCategory.objects.all(),
        'providers'  : Provider.objects.all(),
        'channels'   : Channel.objects.all(),
        'products'   : Product.objects.all(),
        'result'     : None,
        # Batch simulation state
        'sim_state'  : state,
        # Log gần đây
        'recent_logs': ModelPredictionLog.objects.select_related(
            'transaction__account', 'transaction__product_category'
        ).order_by('-created_at')[:15],
    }
    return render(request, 'simulation/index.html', context)


# ── Predict 1 giao dịch (nhập tay) ────────────────────────────────
@permission_required(PERM_RUN_SIMULATION)
def predict(request):
    if request.method != 'POST':
        return redirect('simulation:index')

    from api.views import _validate_predict_input
    clean, errors = _validate_predict_input({
        'account_id'      : request.POST.get('account_id'),
        'product_category': request.POST.get('product_category'),
        'provider_id'     : request.POST.get('provider_id'),
        'channel_id'      : request.POST.get('channel_id'),
        'product_id'      : request.POST.get('product_id'),
        'amount'          : request.POST.get('amount', 1000),
        'value'           : request.POST.get('value', 1000),
        'pricing_strategy': request.POST.get('pricing_strategy', 2),
    })
    if errors:
        labels = {'amount': 'Amount', 'value': 'Value', 'pricing_strategy': 'Pricing strategy'}
        detail = '; '.join(f'{labels.get(k, k)}: {v}' for k, v in errors.items())
        messages.error(request, f'Dữ liệu nhập không hợp lệ — {detail}')
        return redirect('simulation:index')

    account_id       = clean['account_id']
    product_category = clean['product_category']
    provider_id      = clean['provider_id']
    channel_id       = clean['channel_id']
    product_id       = clean['product_id']
    amount           = clean['amount']
    value            = clean['value']
    pricing_strategy = clean['pricing_strategy']

    try:
        account  = Account.objects.get(account_id=account_id)
        customer = account.customer
    except Account.DoesNotExist:
        messages.error(request, f'Không tìm thấy account: {account_id}')
        return redirect('simulation:index')

    from ml_engine.predictor import predictor
    row = {
        'transaction_start_time': timezone.now().isoformat(),
        'account_id'            : account_id,
        'customer_id'           : customer.customer_id,
        'product_category'      : product_category,
        'provider_id'           : provider_id,
        'channel_id'            : channel_id,
        'product_id'            : product_id,
        'amount'                : amount,
        'value'                 : value,
        'pricing_strategy'      : pricing_strategy,
    }

    t0 = time.time()
    result  = predictor.predict(row)
    latency = int((time.time() - t0) * 1000)

    txn_id   = f'SIM_{uuid.uuid4().hex[:12].upper()}'
    batch, _ = Batch.objects.get_or_create(
        batch_id=f'BATCH_SIM_{timezone.now().strftime("%Y%m%d")}')
    currency = Currency.objects.filter(code='UGX').first()
    country  = Country.objects.filter(code='256').first()
    provider = Provider.objects.filter(provider_id=provider_id).first()
    product  = Product.objects.filter(product_id=product_id).first()
    cat      = ProductCategory.objects.filter(name=product_category).first()
    channel  = Channel.objects.filter(channel_id=channel_id).first()
    ps       = PricingStrategy.objects.filter(code=pricing_strategy).first()
    sub      = Subscription.objects.filter(account=account).first()

    txn = Transaction.objects.create(
        transaction_id         = txn_id,
        batch                  = batch,
        account                = account,
        subscription           = sub,
        customer               = customer,
        currency               = currency,
        country                = country,
        provider               = provider,
        product                = product,
        product_category       = cat,
        channel                = channel,
        pricing_strategy       = ps,
        amount                 = amount,
        value                  = value,
        transaction_start_time = timezone.now(),
        fraud_probability      = result['fraud_probability'],
        is_flagged             = result['is_fraud'],
        created_by             = request.user if request.user.is_authenticated else None,
    )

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
            alert_reason=(
                f"RF dự đoán fraud (p={result['fraud_probability']:.4f}). "
                f"Category={product_category}, Amount={amount:.0f} UGX, Channel={channel_id}"
            ),
        )

    state = SimulationState.objects.filter(name='main').first()
    context = {
        'accounts'   : Account.objects.all()[:50],
        'categories' : ProductCategory.objects.all(),
        'providers'  : Provider.objects.all(),
        'channels'   : Channel.objects.all(),
        'products'   : Product.objects.all(),
        'result'     : result,
        'sim_state'  : state,
        'recent_logs': ModelPredictionLog.objects.select_related(
            'transaction__account', 'transaction__product_category'
        ).order_by('-created_at')[:15],
    }
    return render(request, 'simulation/index.html', context)


# ── Batch simulation (chạy từ CSV) ─────────────────────────────────
@require_POST
@permission_required(PERM_RUN_BATCH)
def batch_run(request):
    """Chạy một batch giao dịch từ CSV — gọi management command."""
    batch_size = int(request.POST.get('batch_size', 100))
    from django.core.management import call_command
    from io import StringIO
    out = StringIO()
    try:
        call_command('run_simulation', batch=batch_size, stdout=out)
        msg = out.getvalue().strip().split('\n')[-1]  # dòng cuối = tóm tắt
        messages.success(request, msg)
    except Exception as e:
        messages.error(request, f'Lỗi simulation: {e}')
    return redirect('simulation:index')


@require_POST
@permission_required(PERM_RUN_BATCH)
def batch_reset(request):
    """Reset simulation về đầu."""
    from django.core.management import call_command
    call_command('run_simulation', reset=True)
    messages.warning(request, 'Simulation đã được reset về đầu.')
    return redirect('simulation:index')


# ── Upload CSV tuỳ chọn ────────────────────────────────────────────
@require_POST
@permission_required(PERM_RUN_SIMULATION)
def upload_csv(request):
    """
    Nhận file CSV upload từ người dùng, chạy ML predict từng dòng,
    lưu kết quả vào DB và trả về trang kết quả.
    Hỗ trợ cả format training.csv (có FraudResult) lẫn test.csv (không có nhãn).
    """
    csv_file = request.FILES.get('csv_file')
    if not csv_file:
        messages.error(request, 'Vui lòng chọn file CSV.')
        return redirect('simulation:index')

    if not csv_file.name.endswith('.csv'):
        messages.error(request, 'File phải có định dạng .csv')
        return redirect('simulation:index')

    if csv_file.size > 50 * 1024 * 1024:  # giới hạn 50MB
        messages.error(request, 'File quá lớn (tối đa 50MB).')
        return redirect('simulation:index')

    # Thử nhiều encoding phổ biến
    raw = csv_file.read()
    df = None
    for enc in ('utf-8', 'utf-8-sig', 'latin-1', 'cp1252', 'iso-8859-1'):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=enc)
            break
        except Exception:
            continue
    if df is None:
        messages.error(request, 'Không đọc được file CSV. Hãy lưu file dưới dạng UTF-8 rồi thử lại.')
        return redirect('simulation:index')

    # Kiểm tra cột bắt buộc
    required_cols = ['AccountId', 'ProductCategory', 'ProviderId',
                     'ChannelId', 'ProductId', 'Amount', 'Value']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        messages.error(request, f'File thiếu cột: {missing}')
        return redirect('simulation:index')

    has_label     = 'FraudResult' in df.columns
    has_timestamp = 'TransactionStartTime' in df.columns
    has_txn_id    = 'TransactionId' in df.columns

    from ml_engine.predictor import predictor
    predictor.load()

    currency = Currency.objects.filter(code='UGX').first()
    country  = Country.objects.filter(code='256').first()
    batch, _ = Batch.objects.get_or_create(
        batch_id=f'BATCH_CSV_{timezone.now().strftime("%Y%m%d_%H%M%S")}')

    results      = []   # dùng để hiển thị bảng kết quả
    created      = 0
    fraud_count  = 0
    skip_count   = 0
    error_count  = 0

    # Dự đoán theo thứ tự thời gian: mỗi giao dịch được lưu ngay sau khi dự đoán và
    # trở thành lịch sử cho giao dịch sau. File không sắp xếp sẽ làm thiếu lịch sử.
    if has_timestamp:
        df = (df.assign(_ts=pd.to_datetime(df['TransactionStartTime'], utc=True, errors='coerce'))
                .sort_values('_ts', kind='stable')
                .drop(columns='_ts'))

    limit = min(len(df), 500)   # tối đa 500 dòng mỗi lần upload

    for _, row in df.head(limit).iterrows():
        try:
            txn_id = str(row['TransactionId']) if has_txn_id else f'CSV_{uuid.uuid4().hex[:12].upper()}'

            # Bỏ qua nếu đã tồn tại
            if has_txn_id and Transaction.objects.filter(transaction_id=txn_id).exists():
                skip_count += 1
                continue

            acc  = Account.objects.filter(account_id=str(row['AccountId'])).first()
            cust = Customer.objects.filter(
                accounts__account_id=str(row['AccountId'])
            ).first() if acc else None

            if not acc or not cust:
                error_count += 1
                continue

            provider = Provider.objects.filter(provider_id=str(row['ProviderId'])).first()
            product  = Product.objects.filter(product_id=str(row['ProductId'])).first()
            cat      = ProductCategory.objects.filter(name=str(row['ProductCategory'])).first()
            channel  = Channel.objects.filter(channel_id=str(row['ChannelId'])).first()
            ps_code  = int(row.get('PricingStrategy', 2))
            ps       = PricingStrategy.objects.filter(code=ps_code).first()
            sub      = Subscription.objects.filter(account=acc).first()

            ts = timezone.now()
            if has_timestamp:
                try:
                    import pytz
                    ts = pd.to_datetime(row['TransactionStartTime'], utc=True)
                    ts = ts.to_pydatetime()
                    if ts.tzinfo is None:
                        ts = pytz.utc.localize(ts)
                except Exception:
                    ts = timezone.now()

            amount = float(row['Amount'])
            value  = float(row['Value'])

            # ML predict
            ml_row = {
                'transaction_start_time': ts.isoformat(),
                'account_id'            : str(row['AccountId']),
                'customer_id'           : cust.customer_id,
                'product_category'      : str(row['ProductCategory']),
                'provider_id'           : str(row['ProviderId']),
                'channel_id'            : str(row['ChannelId']),
                'product_id'            : str(row['ProductId']),
                'amount'                : amount,
                'value'                 : value,
                'pricing_strategy'      : ps_code,
            }
            t0      = time.time()
            result  = predictor.predict(ml_row)
            latency = int((time.time() - t0) * 1000)

            fraud_label = int(row['FraudResult']) if has_label else None

            txn = Transaction.objects.create(
                transaction_id         = txn_id,
                batch                  = batch,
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
                amount                 = amount,
                value                  = value,
                transaction_start_time = ts,
                fraud_result           = fraud_label,
                fraud_probability      = result['fraud_probability'],
                is_flagged             = result['is_fraud'],
                created_by             = request.user if request.user.is_authenticated else None,
            )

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
                        f"[CSV Upload] RF p={result['fraud_probability']:.4f} "
                        f"Cat={row['ProductCategory']}, Amt={amount:.0f}"
                    ),
                )
                fraud_count += 1

            results.append({
                'txn_id'      : txn_id,
                'account'     : str(row['AccountId']),
                'category'    : str(row['ProductCategory']),
                'amount'      : amount,
                'prob'        : result['fraud_probability'],
                'risk'        : result['risk_level'],
                'is_fraud'    : result['is_fraud'],
                'real_label'  : fraud_label,
                'correct'     : (fraud_label == (1 if result['is_fraud'] else 0)) if has_label else None,
            })
            created += 1

        except Exception as e:
            error_count += 1
            continue

    # Tính accuracy nếu có nhãn thực
    accuracy = None
    if has_label and created > 0:
        correct = sum(1 for r in results if r['correct'])
        accuracy = round(correct / len(results) * 100, 2)

    messages.success(
        request,
        f'Đã xử lý {created} giao dịch | Fraud phát hiện: {fraud_count} | '
        f'Bỏ qua (trùng): {skip_count} | Lỗi: {error_count}'
    )

    state = SimulationState.objects.filter(name='main').first()
    context = {
        'accounts'       : Account.objects.all()[:50],
        'categories'     : ProductCategory.objects.all(),
        'providers'      : Provider.objects.all(),
        'channels'       : Channel.objects.all(),
        'products'       : Product.objects.all(),
        'result'         : None,
        'sim_state'      : state,
        'recent_logs'    : ModelPredictionLog.objects.select_related(
            'transaction__account', 'transaction__product_category'
        ).order_by('-created_at')[:15],
        # Kết quả upload CSV
        'csv_results'    : results[:200],   # hiển thị tối đa 200 dòng
        'csv_total'      : created,
        'csv_fraud'      : fraud_count,
        'csv_skipped'    : skip_count,
        'csv_errors'     : error_count,
        'csv_has_label'  : has_label,
        'csv_accuracy'   : accuracy,
        'csv_filename'   : csv_file.name,
    }
    return render(request, 'simulation/index.html', context)


# ── AJAX: trạng thái simulation ────────────────────────────────────
@permission_required(PERM_RUN_SIMULATION)
def sim_status(request):
    state = SimulationState.objects.filter(name='main').first()
    if not state:
        return JsonResponse({'offset': 0, 'total': 0, 'pct': 0, 'remaining': 0})
    return JsonResponse({
        'offset'   : state.offset,
        'total'    : state.total,
        'pct'      : state.progress_pct,
        'remaining': state.remaining,
    })
