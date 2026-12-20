# Phát hiện gian lận giao dịch tài chính bằng Machine Learning

Đồ án tốt nghiệp — Trần Thái Thắng (MSSV 1050080200, CNPM3).

Hệ thống gồm hai phần:
- **`fraud_detection_datn/`** — các notebook nghiên cứu: khám phá dữ liệu, tiền xử lý, huấn luyện và so sánh 6 mô hình (Logistic Regression, Random Forest, XGBoost, Isolation Forest, Autoencoder, MLP), giải thích mô hình bằng SHAP.
- **`web/`** — ứng dụng Django: dashboard giám sát, mô phỏng giao dịch, REST API dự đoán, quản lý cảnh báo, giải thích SHAP cho từng giao dịch.

## Dữ liệu
Bộ dữ liệu [Xente Fraud Detection Challenge (Zindi)](https://zindi.africa/competitions/xente-fraud-detection-challenge).
Tải `training.csv` và `test.csv` rồi đặt vào `fraud_detection_datn/data/`.

## Cấu trúc
```
fraud_detection_datn/
  notebooks/      # thử nghiệm ban đầu
  notebooks_2/    # pipeline chính trên dữ liệu Zindi (01 → 05)
  models/         # mô hình đã huấn luyện (zindi_*)
  reports/        # biểu đồ và bảng so sánh
web/
  fraud_system/   # cấu hình Django
  dashboard/      # models, dashboard, cảnh báo
  simulation/     # mô phỏng giao dịch + management commands
  api/            # REST API
  ml_engine/      # predictor.py — load mô hình và dự đoán
  templates/
```

## Kết quả (tập validation chia theo thời gian, 66 giao dịch gian lận)

| Mô hình | Precision | Recall | F1 | AUC-ROC | AUC-PR |
|---|---|---|---|---|---|
| **Random Forest** | 0.782 | 0.924 | **0.847** | 0.9997 | **0.881** |
| MLP | 0.475 | 1.000 | 0.644 | 0.9996 | 0.827 |
| Logistic Regression | 0.365 | 1.000 | 0.534 | 0.9995 | 0.815 |
| XGBoost | 0.402 | 1.000 | 0.574 | 0.9976 | 0.461 |
| Autoencoder | 0.492 | 0.455 | 0.472 | 0.9915 | 0.303 |
| Isolation Forest | 0.300 | 0.046 | 0.079 | 0.9818 | 0.168 |

Ứng dụng web dùng Random Forest (ngưỡng 0.37).

## Cài đặt và chạy

```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Tạo lại các file trung gian (`.npy`): chạy lần lượt các notebook trong `fraud_detection_datn/notebooks_2/`.

Chạy web:
```bash
cd web
python manage.py migrate
python manage.py seed_data --limit 5000      # nạp dữ liệu từ training.csv
python manage.py predict_existing --limit 500
python manage.py createsuperuser             # tuỳ chọn
python manage.py runserver
```
Mở http://127.0.0.1:8000

## API
- `POST /api/predict/` — body JSON: `account_id, product_category, provider_id, channel_id, product_id, amount, value[, pricing_strategy, customer_id]`
- `GET /api/stats/`
- `GET /api/recent/?limit=10`

> Lưu ý: cấu hình hiện tại (`DEBUG=True`, `SECRET_KEY` trong code, chưa có đăng nhập) chỉ dành cho môi trường demo.
