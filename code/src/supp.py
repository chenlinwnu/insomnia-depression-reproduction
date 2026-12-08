# -*- coding: utf-8 -*-
"""补充分析：共同方法偏差（Harman 单因子）、规则式筛查效能。"""
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, roc_auc_score
from .config import CACHE, TAB, SCL_DEP13


def harman(scl):
    rows = []
    for y, d in scl.groupby('year'):
        X = d[[f'Q{i}' for i in range(1, 91)]].values.astype(float)
        X = (X - X.mean(0)) / X.std(0, ddof=1)
        p = PCA(n_components=10).fit(X)
        ev = p.explained_variance_ratio_
        rows.append({'年度': int(y), 'n': len(d),
                     '第1因子解释率%': round(100 * ev[0], 2),
                     '前3因子累计%': round(100 * ev[:3].sum(), 2),
                     '特征值>1 的因子数': int((p.explained_variance_ > 1).sum()),
                     '判定': '未发现严重共同方法偏差' if ev[0] < 0.40 else '存在单一因子主导'})
    return pd.DataFrame(rows)


def rule_screen(scl):
    """规则式筛查：以"任一睡眠条目≥很轻"作为阳性规则，报告检出效能。"""
    rows = []
    for y, d in scl.groupby('year'):
        ytrue = d['dep_pos'].values
        pred = d['sleep_pos'].values
        tn, fp, fn, tp = confusion_matrix(ytrue, pred).ravel()
        prev = ytrue.mean()
        ppv = tp / (tp + fp) if (tp + fp) else np.nan
        npv = tn / (tn + fn) if (tn + fn) else np.nan
        rows.append({'年度': int(y), 'n': len(d), '规则阳性率%': round(100 * pred.mean(), 1),
                     '敏感度': round(tp / (tp + fn), 3), '特异度': round(tn / (tn + fp), 3),
                     '阳性预测值': round(ppv, 3), '阴性预测值': round(npv, 3),
                     '约登指数': round(tp / (tp + fn) + tn / (tn + fp) - 1, 3),
                     '风险比': round((tp / (tp + fp)) / (fn / (fn + tn)), 2)})
    return pd.DataFrame(rows)


def main():
    scl = pd.read_parquet(os.path.join(CACHE, 'scl.parquet'))
    h = harman(scl)
    r = rule_screen(scl)
    with pd.ExcelWriter(os.path.join(TAB, '表10_补充分析.xlsx')) as w:
        h.to_excel(w, sheet_name='表10a_Harman单因子', index=False)
        r.to_excel(w, sheet_name='表10b_规则式筛查', index=False)
    print(h.to_string(index=False))
    print()
    print(r.to_string(index=False))


if __name__ == '__main__':
    main()
