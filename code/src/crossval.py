# -*- coding: utf-8 -*-
"""统计分析二：跨量表验证（同源 vs 跨源）、异质性检验与差异来源分解。

本模块对应审稿意见 2 的三项修正：
  B.1.1 加权系数只纳入相互独立的批次，合并行（2024—2026）不得计入；
  B.1.2 以 DerSimonian–Laird 随机效应模型合并，报告 Q、I²、τ²；
  B.1.3 把“系数差异从何而来”从断言变为检验：
        同一工具内部按批次检验异质性（工具恒定），再比较两种量表之间的差异。
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from .config import (CACHE, TAB, SAME_SOURCE_COHORTS, POOLED_YEAR_LABEL)
from .analysis import fmt_p

Z975 = 1.959964


def z(s):
    return (s - s.mean()) / s.std(ddof=1)


def std_beta(df, ycol, xcol, covars, label, year, source, design):
    d = df.dropna(subset=[ycol, xcol] + covars).copy()
    Y = z(d[ycol]).values
    Xv = [z(d[xcol]).values] + [d[c].values for c in covars]
    X = sm.add_constant(np.column_stack(Xv))
    m = sm.OLS(Y, X).fit(cov_type='HC1')
    b, se = float(m.params[1]), float(m.bse[1])
    lo, hi = b - Z975 * se, b + Z975 * se
    t = b / se
    p = 2 * (1 - stats.t.cdf(abs(t), len(d) - X.shape[1]))
    return {'测量体系': label, '年度': year, '设计': design, '数据来源': source,
            'n': len(d), 'β': round(b, 3), 'SE': round(se, 3),
            '95%CI 下限': round(lo, 3), '95%CI 上限': round(hi, 3),
            'β(标准化)': round(b, 3), 'p': fmt_p(p),
            'R2': round(m.rsquared, 3), '_t': t, '_se': se, '_b': b}


# ---------------------------------------------------------------- 随机效应
def dl_meta(betas, ses):
    """DerSimonian–Laird 随机效应合并。k=1 时退化为该单批次的估计。"""
    b = np.asarray(betas, float)
    se = np.asarray(ses, float)
    k = len(b)
    w = 1.0 / se ** 2
    fe = float((w * b).sum() / w.sum())
    if k > 1:
        Q = float((w * (b - fe) ** 2).sum())
        dfree = k - 1
        C = float(w.sum() - (w ** 2).sum() / w.sum())
        tau2 = max(0.0, (Q - dfree) / C) if C > 0 else 0.0
        I2 = max(0.0, (Q - dfree) / Q) * 100 if Q > 0 else 0.0
        pQ = float(1 - stats.chi2.cdf(Q, dfree))
    else:
        Q, dfree, tau2, I2, pQ = 0.0, 0, 0.0, np.nan, np.nan
    wr = 1.0 / (se ** 2 + tau2)
    be = float((wr * b).sum() / wr.sum())
    see = float(np.sqrt(1.0 / wr.sum()))
    return {'k': k, 'beta': be, 'se': see, 'lo': be - Z975 * see, 'hi': be + Z975 * see,
            'Q': Q, 'df': dfree, 'p_Q': pQ, 'I2': I2, 'tau2': tau2, 'fe': fe}


# ---------------------------------------------------------------- 主流程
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
    for y in (2025, 2026):
        d_all[f'y{y}'] = (d_all['year'] == y).astype(int)
    d_all['y2024'] = 0
    rows.append(std_beta(d_all, 'dep_score', 'sleep_pos',
                         ['sex', 'dur_log', 'y2025', 'y2026'],
                         'UPI→BDI（2024—2026 合并）', POOLED_YEAR_LABEL,
                         '跨源异质工具', 'UPI→BDI'))

    res = pd.DataFrame(rows)

    # ---- 衰减幅度：同源含焦虑 vs 不含焦虑 ----
    dec = []
    for y in SAME_SOURCE_COHORTS:
        a = res[(res['年度'] == y) & (res['设计'] == 'SCL-90')]['β'].iloc[0]
        b = res[(res['年度'] == y) & (res['设计'] == 'SCL-90+焦虑')]['β'].iloc[0]
        dec.append({'年度': y, 'β(未控焦虑)': a, 'β(控焦虑后)': b,
                    '衰减%': round(100 * (a - b) / a, 1)})
    dec = pd.DataFrame(dec)

    # ---- 独立批次 vs 旧口径（含合并行）加权 ----
    same = res[res['设计'] == 'SCL-90']
    cross_ind = res[(res['设计'].isin(['UPI→SDS', 'UPI→BDI'])) &
                    (res['年度'].astype(str) != POOLED_YEAR_LABEL)]
    cross_all = res[res['设计'].isin(['UPI→SDS', 'UPI→BDI'])]

    def wmean(x):
        return float((x['β'] * x['n']).sum() / x['n'].sum())

    same_b, cross_b = wmean(same), wmean(cross_ind)
    shr = 100 * (1 - cross_b / same_b)
    shr_old = 100 * (1 - wmean(cross_all) / same_b)
    summ = pd.DataFrame([
        {'口径': '同源自评（SCL-90，3 个独立批次加权）', '纳入批次': '2020/2021/2023',
         'n': int(same['n'].sum()), '加权 β': round(same_b, 3), '收缩%': np.nan},
        {'口径': '跨源异质工具（UPI→SDS、UPI→BDI，4 个独立批次加权）',
         '纳入批次': '2022/2024/2025/2026', 'n': int(cross_ind['n'].sum()),
         '加权 β': round(cross_b, 3), '收缩%': round(shr, 2)},
        {'口径': '参照：旧口径（误将 2024—2026 合并行计入，三年样本重复一次）',
         '纳入批次': '2022/2024/2025/2026/合并行', 'n': int(cross_all['n'].sum()),
         '加权 β': round(wmean(cross_all), 3), '收缩%': round(shr_old, 2)},
    ])

    # ---- B.1.2 随机效应合并 ----
    def meta_row(label, sub, note=''):
        r = dl_meta(sub['_b'].values, sub['_se'].values)
        return {'合并对象': label, 'k': r['k'], 'n': int(sub['n'].sum()),
                '合并 β': round(r['beta'], 3), 'SE': round(r['se'], 3),
                '95%CI 下限': round(r['lo'], 3), '95%CI 上限': round(r['hi'], 3),
                'Q': round(r['Q'], 3), 'df': r['df'],
                'p(Q)': fmt_p(r['p_Q']) if r['df'] > 0 else '',
                '_pQ': r['p_Q'],
                'I²%': round(r['I2'], 1) if r['df'] > 0 else np.nan,
                'τ²': round(r['tau2'], 4) if r['df'] > 0 else np.nan,
                '说明': note}

    sds = cross_ind[cross_ind['设计'] == 'UPI→SDS']
    bdi = cross_ind[cross_ind['设计'] == 'UPI→BDI']
    meta = pd.DataFrame([
        meta_row('同源 SCL-90（3 个独立批次）', same, '工具恒定，仅批次不同'),
        meta_row('跨源全部（4 个独立批次）', cross_ind, '含 SDS 与 BDI 两种量表'),
        meta_row('跨源·UPI→SDS（2022）', sds, '单批次，不合并'),
        meta_row('跨源·UPI→BDI（2024—2026）', bdi, '工具恒定，仅批次不同'),
    ])

    # ---- B.1.3 差异来源分解：工具恒定下的批次检验 + 量表间比较 ----
    r_sds = res[res['设计'] == 'UPI→SDS'].iloc[0]
    row_bdi = res[(res['设计'] == 'UPI→BDI') &
                  (res['年度'].astype(str) == POOLED_YEAR_LABEL)].iloc[0]
    zdiff = (float(row_bdi['_b']) - float(r_sds['_b'])) / \
        np.sqrt(float(row_bdi['_se']) ** 2 + float(r_sds['_se']) ** 2)
    tests = pd.DataFrame([
        {'比较': '同源 SCL-90 内部：3 个批次之间', '系数': '0.474 / 0.486 / 0.462',
         '统计量': f'Q = {meta.loc[0, "Q"]:.3f}', 'df': 2,
         'p': fmt_p(float(meta.loc[0, '_pQ'])), 'I²%': meta.loc[0, 'I²%'],
         '说明': '工具恒定，波动只能来自批次/年份'},
        {'比较': '跨源 UPI→BDI 内部：3 个批次之间', '系数': '0.316 / 0.343 / 0.353',
         '统计量': f'Q = {meta.loc[3, "Q"]:.3f}', 'df': 2,
         'p': fmt_p(float(meta.loc[3, '_pQ'])), 'I²%': meta.loc[3, 'I²%'],
         '说明': '工具恒定，波动只能来自批次/年份'},
        {'比较': '量表之间：UPI→SDS（2022）vs UPI→BDI（2024—2026 合并）',
         '系数': f'{float(r_sds["β"]):.3f} vs {float(row_bdi["β"]):.3f}',
         '统计量': f'z = {zdiff:.3f}', 'df': 1,
         'p': fmt_p(2 * (1 - stats.norm.cdf(abs(zdiff)))),
         'I²%': np.nan, '说明': '两个独立样本的系数差异检验（χ² = z²）'},
    ])

    with pd.ExcelWriter(os.path.join(TAB, '表5_跨量表验证.xlsx')) as w:
        res.drop(columns=['_t', '_se', '_b']).to_excel(
            w, sheet_name='表5a_各体系回归系数', index=False)
        dec.to_excel(w, sheet_name='表5b_焦虑控制后衰减', index=False)
        summ.to_excel(w, sheet_name='表5c_同源与跨源对比', index=False)
        meta.drop(columns=['_pQ']).to_excel(w, sheet_name='表5d_随机效应合并', index=False)
        tests.to_excel(w, sheet_name='表5e_差异来源分解', index=False)
    res.assign(年度=res['年度'].astype(str)).to_parquet(os.path.join(CACHE, 'crossval.parquet'))
    tests.astype({'df': 'int64'}).to_parquet(os.path.join(CACHE, 'heterogeneity.parquet'))

    for t in (res.drop(columns=['_t', '_se', '_b']), dec, summ,
              meta.drop(columns=['_pQ']), tests):
        print(t.to_string(index=False))
        print()


if __name__ == '__main__':
    main()
