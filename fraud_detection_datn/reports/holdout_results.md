# Đánh giá trên tập test độc lập (chia theo thời gian 70/15/15)

Ngưỡng được chọn trên validation (tối đa F1, lưới 0.01–0.99), số liệu dưới đây chỉ tính trên test.
Khoảng tin cậy 95% từ 1.000 lần bootstrap phân tầng.

| Tập | Số giao dịch | Gian lận | Từ | Đến |
| --- | --- | --- | --- | --- |
| train | 66,963 | 104 | 2018-11-15 | 2019-01-21 |
| val | 14,349 | 39 | 2019-01-21 | 2019-02-01 |
| test | 14,350 | 50 | 2019-02-01 | 2019-02-13 |

| Mô hình | Ngưỡng | Precision | Recall | F1 (CI 95%) | AUC-PR (CI 95%) | AUC-ROC | TP / FP / FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 0.52 | 0.911 | 0.820 | 0.863 (0.79–0.93) | 0.940 (0.87–0.99) | 0.9998 | 41 / 4 / 9 |
| Logistic Regression | 0.98 | 0.833 | 1.000 | 0.909 (0.85–0.96) | 0.907 (0.84–0.97) | 0.9997 | 50 / 10 / 0 |
| XGBoost | 0.11 | 0.505 | 1.000 | 0.671 (0.61–0.73) | 0.562 (0.47–0.71) | 0.9987 | 50 / 49 / 0 |

Thời gian chạy: 21 giây.
