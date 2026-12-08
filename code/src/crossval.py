# -*- coding: utf-8 -*-
"""统计分析二：跨量表验证（同源 vs 跨源）与效应衰减。"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from .config import CACHE, TAB
from .analysis import fmt_p


def z(s):
    return (s - s.mean()) / s.std(ddof=1)


def std_beta(df, ycol, xcol, covars, label, year, source, design):
    d = df.dropna(subset=[ycol, xcol] + covars).copy()
    Y = z(d[ycol]).values
    Xv = [z(d[xcol]).values] + [d[c].values for c in covars]
    X = sm.add_constant(np.column_stack(Xv))
    m = sm.OLS(Y, X).fit(cov_type='HC1')
    b, se = m.params[1], m.bse[1]
    lo, hi = b - 1.959964 * se, b + 1.959964 * se
    t = b / se
    p = 2 * (1 - stats.t.cdf(abs(t), len(d) - X.shape[1]))
    return {'测量体系': label, '年度': year, '设计': design, '数据来源': source,
            'n': len(d), 'β': round(b, 3), 'SE': round(se, 3),
            '95%CI 下限': round(lo, 3), '95%CI 上限': round(hi, 3),
            'β(标准化)': round(b, 3), 'p': fmt_p(p),
            'R2': round(m.rsquared, 3), '_t': t, '_se': se}


def main():
    scl = pd.read_parquet(os.path.join(CACHE, 'scl.parquet'))
    cross = pd.read_parquet(os.path.join(CACHE, 'cross.parquet'))
    rows = []

    # ---- A. 同源 SCL：两套模型（仅控制变量 / +焦虑）----
    for y, d in scl.groupby('year'):
        rows.append(std_beta(d, 'dep_pure', 'sleep_idx', ['sex', 'dur_log'],
                             f'SCL-90（{int(y)}）', int(y), '同源自评', 'SCL-90'))
        rows.append(std_beta(d, 'dep_pure', 'sleep_idx', ['sex', 'dur_log', 'anx'],
                             f'SCL-90（{int(y)}）', int(y), '同源自评', 'SCL-90+焦虑'))

    # ---- B. 跨源：2022 UPI Q16 → SDS（剔除第4题）----
    d22 = cross[cross['year'] == 2022]
    rows.append(std_beta(d22, 'dep_score', 'sleep_pos', ['sex', 'dur_log'],
                         'UPI→SDS（2022）', 2022, '跨源异质工具', 'UPI→SDS'))

    # ---- C. 跨源：2024-2026 UPI Q16 → BDI（剔除第16题）----
    for y in (2024, 2025, 2026):
        d = cross[cross['year'] == y]
        rows.append(std_beta(d, 'dep_score', 'sleep_pos', ['sex', 'dur_log'],
                             f'UPI→BDI（{y}）', y, '跨源异质工具', 'UPI→BDI'))
    d_all = cross[cross['year'].isin([2024, 2025, 2026])].copy()
    # 年份固定效应
    for y in (2025, 2026):
        d_all[f'y{y}'] = (d_all['year'] == y).astype(int)
    d_all['y2024'] = 0
    rows.append(std_beta(d_all, 'dep_score', 'sleep_pos',
                         ['sex', 'dur_log', 'y2025', 'y2026'],
                         'UPI→BDI（2024-2026 合并）', '2024-2026', '跨源异质工具', 'UPI→BDI'))

    res = pd.DataFrame(rows)
    # 衰减幅度：同源含焦虑 vs 不含焦虑
    dec = []
    for y in (2020, 2021, 2023):
        a = res[(res['年度'] == y) & (res['设计'] == 'SCL-90')]['β'].iloc[0]
        b = res[(res['年度'] == y) & (res['设计'] == 'SCL-90+焦虑')]['β'].iloc[0]
        dec.append({'年度': y, 'β(未控焦虑)': a, 'β(控焦虑后)': b,
                    '衰减%': round(100 * (a - b) / a, 1)})
    dec = pd.DataFrame(dec)

    # 同源 vs 跨源：加权平均 β
    same = res[res['设计'] == 'SCL-90']
    same_n = same['n'].sum()
    same_beta = (same['β'] * same['n']).sum() / same_n
    cs = res[(res['设计'] == 'UPI→SDS') | (res['设计'] == 'UPI→BDI')]
    cs_beta = (cs['β'] * cs['n']).sum() / cs['n'].sum()
    summ = pd.DataFrame([
        {'对比': '同源自评（SCL-90，3 个年度加权）', 'n': int(same_n), '加权 β': round(same_beta, 3)},
        {'对比': '跨源异质工具（UPI→SDS / UPI→BDI，5 个年度加权）', 'n': int(cs['n'].sum()),
         '加权 β': round(cs_beta, 3)},
        {'对比': '跨源相对同源的效应收缩%', 'n': np.nan, '加权 β': round(100 * (1 - cs_beta / same_beta), 1)},
    ])

    with pd.ExcelWriter(os.path.join(TAB, '表5_跨量表验证.xlsx')) as w:
        res.drop(columns=['_t', '_se']).to_excel(w, sheet_name='表5a_各体系回归系数', index=False)
        dec.to_excel(w, sheet_name='表5b_焦虑控制后衰减', index=False)
        summ.to_excel(w, sheet_name='表5c_同源与跨源对比', index=False)
    res.assign(年度=res['年度'].astype(str)).to_parquet(os.path.join(CACHE, 'crossval.parquet'))
    print(res.drop(columns=['_t', '_se']).to_string(index=False))
    print()
    print(dec.to_string(index=False))
    print()
    print(summ.to_string(index=False))


if __name__ == '__main__':
    main()
