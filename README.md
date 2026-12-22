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

### Đánh giá trên tập test độc lập

Bảng trên chọn ngưỡng và báo cáo trên cùng một tập validation nên có thể hơi lạc quan.
`fraud_detection_datn/scripts/holdout_evaluation.py` chia lại theo thời gian **70% train / 15% validation / 15% test**,
chọn ngưỡng trên validation và chỉ báo cáo trên test (50 giao dịch gian lận, 01/02–13/02/2019), kèm khoảng tin cậy 95% bằng bootstrap:

| Mô hình | Ngưỡng | Precision | Recall | F1 (CI 95%) | AUC-PR (CI 95%) |
|---|---|---|---|---|---|
| **Random Forest** | 0.52 | 0.911 | 0.820 | 0.863 (0.79–0.93) | **0.940** (0.87–0.99) |
| Logistic Regression | 0.98 | 0.833 | 1.000 | **0.909** (0.85–0.96) | 0.907 (0.84–0.97) |
| XGBoost | 0.11 | 0.505 | 1.000 | 0.671 (0.61–0.73) | 0.562 (0.47–0.71) |

Random Forest vẫn có AUC-PR cao nhất trên dữ liệu chưa từng thấy; Logistic Regression đạt F1 cao hơn ở ngưỡng đã chọn.
Chi tiết: [`fraud_detection_datn/reports/holdout_results.md`](fraud_detection_datn/reports/holdout_results.md).

```bash
python fraud_detection_datn/scripts/holdout_evaluation.py --data fraud_detection_datn/data/training.csv
```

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
python manage.py setup_roles --demo-password <mật khẩu>   # tạo vai trò + 3 tài khoản để đăng nhập
python manage.py runserver
```
Mở http://127.0.0.1:8000

## Kiểm thử

```bash
cd web
python manage.py test
```
Gồm kiểm tra validate input của API, bắt buộc đăng nhập, và kiểm tra **đặc trưng hành vi tính trên web khớp với lúc huấn luyện**
(so với `fraud_detection_datn/src/features.py`, bản sao nguyên văn hàm trong notebook 02).

## Cấu hình (biến môi trường)

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `DJANGO_DEBUG` | `True` | Đặt `False` khi triển khai thật |
| `DJANGO_SECRET_KEY` | khóa dev | Bắt buộc khi `DJANGO_DEBUG=False` |
| `DJANGO_ALLOWED_HOSTS` | `*` (khi DEBUG) | Danh sách host, cách nhau dấu phẩy |
| `FRAUD_REQUIRE_LOGIN` | `False` | `True` để bắt buộc đăng nhập mọi trang và API (đăng nhập qua `/admin/login/`) |

## Phân quyền (3 vai trò)

Đăng nhập được **bật mặc định**: mở web sẽ chuyển tới trang đăng nhập `/accounts/login/`. Muốn tắt (ai mở web cũng có đủ quyền) thì đặt biến môi trường `FRAUD_REQUIRE_LOGIN=False`.

| Chức năng | Quản trị viên | Kiểm duyệt viên | Người xem |
|---|---|---|---|
| Dashboard, Giao dịch, Cảnh báo, Models | ✓ | ✓ | ✓ (mã tài khoản / khách hàng bị che) |
| Xử lý cảnh báo (Resolve / False alarm) | ✓ | ✓ | ✗ |
| Mô phỏng: nhập tay, upload CSV | ✓ | ✓ | ✗ |
| Mô phỏng hàng loạt, reset | ✓ | ✗ | ✗ |
| Trang `/admin/`, quản lý tài khoản và token | ✓ | ✗ | ✗ |

```bash
cd web
python manage.py migrate                                  # bảng token + quyền mới
python manage.py setup_roles                              # tạo 3 nhóm vai trò
python manage.py setup_roles --demo-password <mật khẩu>   # (tùy chọn) tạo quantri / kiemduyet / nguoixem
python manage.py assign_role <username> reviewer          # gán vai trò: admin | reviewer | viewer
python manage.py drf_create_token <username>              # cấp token gọi API
```

Database mới chưa có tài khoản nào: chạy `setup_roles --demo-password` hoặc `createsuperuser` trước khi đăng nhập.

- Gọi API kèm header `Authorization: Token <key>`; thiếu hoặc sai token trả `401`.
- Giao dịch tạo từ trang Mô phỏng / upload CSV ghi lại **người tạo**; cảnh báo ghi lại **người xử lý và thời điểm**.
- Quyền được kiểm tra ở cả view (trả `403`) lẫn giao diện (ẩn nút, ẩn menu).

## API
- `POST /api/predict/` — body JSON: `account_id, product_category, provider_id, channel_id, product_id, amount, value[, pricing_strategy, customer_id]`
- `GET /api/stats/`
- `GET /api/recent/?limit=10`

Input sai (thiếu trường, số không hợp lệ, `value` âm) trả về `400` kèm `details` cho từng trường.
