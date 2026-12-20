"""
Đánh giá lại mô hình trên TẬP TEST ĐỘC LẬP theo thời gian.

Vấn đề của thực nghiệm gốc (notebook 03-05): ngưỡng, early stopping và việc chọn
mô hình đều làm trên cùng một tập validation (20% cuối) rồi báo cáo trên chính tập đó,
nên kết quả hơi lạc quan.

Script này:
  1. Dùng đúng feature engineering của notebook 02 (src/features.py).
  2. Chia theo thời gian 70% train / 15% validation / 15% test.
  3. Fit encoder, cap_bounds, RobustScaler chỉ trên train.
  4. Huấn luyện Random Forest (cùng tham số mô hình triển khai), Logistic Regression
     và XGBoost (early stopping trên validation).
  5. Chọn ngưỡng tối đa F1 trên validation (lưới 0.01-0.99), rồi CHỈ báo cáo trên test,
     kèm khoảng tin cậy 95% bằng bootstrap.

Không ghi đè mô hình đang dùng trên web (models/zindi_*).
Chạy:  python fraud_detection_datn/scripts/holdout_evaluation.py --data fraud_detection_datn/data/training.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import (CAT_COLS, COUNT_CAP_COLS, FEATURE_COLS, LABEL_COL,  # noqa: E402
                          add_history_features, basic_features)

SEED = 42
THRESHOLDS = np.round(np.arange(0.01, 1.00, 0.01), 2)


def time_split(df, train_frac=0.70, val_frac=0.15):
    df = df.sort_values('ts').reset_index(drop=True)
    n = len(df)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()


def prepare(train, val, test):
    for col in CAT_COLS:
        mapping = {v: i for i, v in enumerate(sorted(train[col].astype(str).unique()))}
        for frame in (train, val, test):
            frame[col + '_enc'] = frame[col].astype(str).map(mapping).fillna(-1).astype(int)
    X = [f[FEATURE_COLS].copy() for f in (train, val, test)]
    for col in COUNT_CAP_COLS:
        lo, hi = X[0][col].quantile(0.001), X[0][col].quantile(0.999)
        for x in X:
            x[col] = x[col].clip(lo, hi)
    scaler = RobustScaler().fit(X[0])
    X = [scaler.transform(x) for x in X]
    y = [f[LABEL_COL].astype(int).to_numpy() for f in (train, val, test)]
    return X, y


def best_threshold(y, prob):
    scores = [f1_score(y, (prob >= t).astype(int), zero_division=0) for t in THRESHOLDS]
    i = int(np.argmax(scores))
    return float(THRESHOLDS[i]), float(scores[i])


def bootstrap_ci(y, prob, thr, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    aps, f1s = [], []
    for _ in range(n):  # lấy mẫu phân tầng để mỗi lần đều có giao dịch gian lận
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        aps.append(average_precision_score(y[idx], prob[idx]))
        f1s.append(f1_score(y[idx], (prob[idx] >= thr).astype(int), zero_division=0))
    q = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
    return q(aps), q(f1s)


def evaluate(name, y_val, p_val, y_test, p_test):
    thr, f1_val = best_threshold(y_val, p_val)
    pred = (p_test >= thr).astype(int)
    ci_ap, ci_f1 = bootstrap_ci(y_test, p_test, thr)
    tp = int(((pred == 1) & (y_test == 1)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    fn = int(((pred == 0) & (y_test == 1)).sum())
    return {
        'model': name, 'threshold_from_val': thr, 'f1_val': round(f1_val, 4),
        'auc_pr_val': round(average_precision_score(y_val, p_val), 4),
        'auc_pr_test': round(average_precision_score(y_test, p_test), 4),
        'auc_pr_test_ci95': ci_ap,
        'auc_roc_test': round(roc_auc_score(y_test, p_test), 4),
        'precision_test': round(precision_score(y_test, pred, zero_division=0), 4),
        'recall_test': round(recall_score(y_test, pred, zero_division=0), 4),
        'f1_test': round(f1_score(y_test, pred, zero_division=0), 4),
        'f1_test_ci95': ci_f1, 'tp': tp, 'fp': fp, 'fn': fn,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT / 'data' / 'training.csv'))
    ap.add_argument('--out', default=str(ROOT / 'reports'))
    args = ap.parse_args()

    t0 = time.time()
    df = add_history_features(basic_features(pd.read_csv(args.data)))
    train, val, test = time_split(df)
    (X_tr, X_va, X_te), (y_tr, y_va, y_te) = prepare(train, val, test)
    split = {name: {'rows': int(len(f)), 'fraud': int(f[LABEL_COL].sum()),
                    'from': str(f['ts'].min()), 'to': str(f['ts'].max())}
             for name, f in (('train', train), ('val', val), ('test', test))}
    print(json.dumps(split, indent=2, ensure_ascii=False))

    results = []
    rf = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=5,
                                class_weight='balanced', n_jobs=-1, random_state=SEED)
    rf.fit(X_tr, y_tr)
    results.append(evaluate('Random Forest', y_va, rf.predict_proba(X_va)[:, 1],
                            y_te, rf.predict_proba(X_te)[:, 1]))

    lr = LogisticRegression(class_weight='balanced', solver='liblinear', max_iter=5000, random_state=SEED)
    lr.fit(X_tr, y_tr)
    results.append(evaluate('Logistic Regression', y_va, lr.predict_proba(X_va)[:, 1],
                            y_te, lr.predict_proba(X_te)[:, 1]))

    try:
        from xgboost import XGBClassifier
        # Cấu hình chọn theo AUC-PR trên validation trong lưới nhỏ
        # scale_pos_weight ∈ {1, sqrt(neg/pos), neg/pos} × max_depth ∈ {3, 5}.
        # scale_pos_weight = neg/pos (~640) làm early stopping dừng ngay vòng 1.
        xgb = XGBClassifier(n_estimators=1500, learning_rate=0.03, max_depth=3,
                            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=1.0,
                            eval_metric='aucpr', early_stopping_rounds=200,
                            random_state=SEED, n_jobs=-1)
        xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        res = evaluate('XGBoost', y_va, xgb.predict_proba(X_va)[:, 1],
                       y_te, xgb.predict_proba(X_te)[:, 1])
        res['best_iteration'] = int(xgb.best_iteration)
        results.append(res)
    except ImportError:
        print('xgboost chưa cài, bỏ qua XGBoost')

    results.sort(key=lambda r: r['auc_pr_test'], reverse=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'holdout_results.json').write_text(
        json.dumps({'split': split, 'results': results}, indent=2, ensure_ascii=False), encoding='utf-8')

    lines = [
        '# Đánh giá trên tập test độc lập (chia theo thời gian 70/15/15)', '',
        'Ngưỡng được chọn trên validation (tối đa F1, lưới 0.01–0.99), số liệu dưới đây chỉ tính trên test.',
        'Khoảng tin cậy 95% từ 1.000 lần bootstrap phân tầng.', '',
        '| Tập | Số giao dịch | Gian lận | Từ | Đến |', '| --- | --- | --- | --- | --- |',
    ]
    for k, v in split.items():
        lines.append(f"| {k} | {v['rows']:,} | {v['fraud']} | {v['from'][:10]} | {v['to'][:10]} |")
    lines += ['', '| Mô hình | Ngưỡng | Precision | Recall | F1 (CI 95%) | AUC-PR (CI 95%) | AUC-ROC | TP / FP / FN |',
              '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in results:
        lines.append(
            f"| {r['model']} | {r['threshold_from_val']:.2f} | {r['precision_test']:.3f} | {r['recall_test']:.3f} "
            f"| {r['f1_test']:.3f} ({r['f1_test_ci95'][0]:.2f}–{r['f1_test_ci95'][1]:.2f}) "
            f"| {r['auc_pr_test']:.3f} ({r['auc_pr_test_ci95'][0]:.2f}–{r['auc_pr_test_ci95'][1]:.2f}) "
            f"| {r['auc_roc_test']:.4f} | {r['tp']} / {r['fp']} / {r['fn']} |")
    lines += ['', f'Thời gian chạy: {time.time() - t0:.0f} giây.']
    (out / 'holdout_results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
