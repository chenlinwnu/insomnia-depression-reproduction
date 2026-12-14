# -*- coding: utf-8 -*-
"""补充分析：共同方法偏差的量化（Harman、ULMC）、规则式筛查效能。

ULMC（unmeasured latent method construct）对应审稿意见 2 的 B.2.1：
在同源 SCL-90 的条目层构建“失眠因子 + 纯净抑郁因子”两因子模型，
再加入一个所有条目载荷固定为 1 的未测量方法因子，比较加入前后
两个特质因子的相关变化。等载荷设定下它既非方法偏差的上界也非下界，
只能作量级参照，不能与跨源系数直接比较（跨源数据没有相同的条目级结构）。
"""
import os
import numpy as np
import pandas as pd
import semopy
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from .config import CACHE, TAB, SCL_DEP_PURE, SCL_SLEEP3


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
    """规则式筛查：以“任一睡眠条目≥很轻”作为阳性规则，报告检出效能。"""
    rows = []
    for y, d in scl.groupby('year'):
        ytrue = d['dep_pos'].values
        pred = d['sleep_pos'].values
        tn, fp, fn, tp = confusion_matrix(ytrue, pred).ravel()
        ppv = tp / (tp + fp) if (tp + fp) else np.nan
        npv = tn / (tn + fn) if (tn + fn) else np.nan
        rows.append({'年度': int(y), 'n': len(d), '规则阳性率%': round(100 * pred.mean(), 1),
                     '敏感度': round(tp / (tp + fn), 3), '特异度': round(tn / (tn + fp), 3),
                     '阳性预测值': round(ppv, 3), '阴性预测值': round(npv, 3),
                     '约登指数': round(tp / (tp + fn) + tn / (tn + fp) - 1, 3),
                     '风险比': round((tp / (tp + fp)) / (fn / (fn + tn)), 2)})
    return pd.DataFrame(rows)


def _latent_r(model):
    e = model.inspect(std_est=False).set_index(['lval', 'rval'])
    cov = e.loc[('F1', 'F2'), 'Estimate']
    v1 = e.loc[('F1', 'F1'), 'Estimate']
    v2 = e.loc[('F2', 'F2'), 'Estimate']
    return float(cov / np.sqrt(v1 * v2))


def ulmc(scl):
    """逐年 ULMC：两因子模型 → 加入方法因子，比较潜相关。"""
    slp = [f'Q{i}' for i in SCL_SLEEP3]
    dep = [f'Q{i}' for i in SCL_DEP_PURE]
    items = slp + dep
    base = (f"F1 =~ {' + '.join(slp)}\n"
            f"F2 =~ {' + '.join(dep)}\n"
            "F1 ~~ F2\n")
    meth = (f"F1 =~ {' + '.join(slp)}\n"
            f"F2 =~ {' + '.join(dep)}\n"
            f"M =~ {' + '.join('1*' + i for i in items)}\n"
            "F1 ~~ F2\nF1 ~~ 0*M\nF2 ~~ 0*M\n")
    rows = []
    for y, d in scl.groupby('year'):
        X = d[items].astype(float).dropna()
        m0 = semopy.Model(base)
        m0.fit(X)
        s0 = semopy.calc_stats(m0)
        r0 = _latent_r(m0)
        m1 = semopy.Model(meth)
        m1.fit(X)
        s1 = semopy.calc_stats(m1)
        r1 = _latent_r(m1)
        rows.append({'年度': int(y), 'n': len(X),
                     'r(两因子)': round(r0, 3),
                     'r(加方法因子)': round(r1, 3),
                     '下降%': round(100 * (r0 - r1) / r0, 1),
                     '方法因子方差': round(float(
                         m1.inspect(std_est=False).set_index(['lval', 'rval'])
                         .loc[('M', 'M'), 'Estimate']), 4),
                     'CFI(两因子)': round(float(s0['CFI'].iloc[0]), 3),
                     'RMSEA(两因子)': round(float(s0['RMSEA'].iloc[0]), 3),
                     'CFI(ULMC)': round(float(s1['CFI'].iloc[0]), 3),
                     'RMSEA(ULMC)': round(float(s1['RMSEA'].iloc[0]), 3)})
    return pd.DataFrame(rows)


def main():
    scl = pd.read_parquet(os.path.join(CACHE, 'scl.parquet'))
    h = harman(scl)
    r = rule_screen(scl)
    u = ulmc(scl)
    note = pd.DataFrame([
        {'检验': 'Harman 单因子', '状态': '已完成', '定位': '基线描述，不作“校正”依据'},
        {'检验': 'ULMC（未测量方法因子）', '状态': '已完成（表10c）',
         '定位': '等载荷下既非方法偏差上界亦非下界；不能与跨源系数直接比较'},
        {'检验': '标记变量法', '状态': '不可执行',
         '定位': 'SCL-90 无理论上与失眠、抑郁均无关的中立条目，无法指定标记变量'},
        {'检验': '多质多法（多源）矩阵', '状态': '不可执行',
         '定位': '全部测量均为自评，缺他评/访谈/客观监测，报告者未分离'},
    ])
    with pd.ExcelWriter(os.path.join(TAB, '表10_补充分析.xlsx')) as w:
        h.to_excel(w, sheet_name='表10a_Harman单因子', index=False)
        r.to_excel(w, sheet_name='表10b_规则式筛查', index=False)
        u.to_excel(w, sheet_name='表10c_ULMC', index=False)
        note.to_excel(w, sheet_name='表10d_方法偏差检验状态', index=False)
    for t in (h, r, u, note):
        print(t.to_string(index=False))
        print()


if __name__ == '__main__':
    main()
