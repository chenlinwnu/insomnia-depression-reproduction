# -*- coding: utf-8 -*-
"""统计分析一：描述统计、相关、分层回归、剂量-反应、ROC/DeLong。"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
import statsmodels.api as sm
from .config import CACHE, TAB, SCL_SLEEP_LABEL

RNG = np.random.default_rng(20261201)


# ---------------------------------------------------------------- 工具
def zscore(s):
    return (s - s.mean()) / s.std(ddof=1)


def delong_test(y, p1, p2):
    """DeLong 非参数检验：两个相关 ROC 的 AUC 差异。"""
    y = np.asarray(y)
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    pos = y == 1
    neg = ~pos
    m, n = pos.sum(), neg.sum()

    def midrank(x):
        J = np.argsort(np.argsort(x, kind='mergesort'), kind='mergesort') + 1.0
        # 处理并列：平均秩
        order = np.argsort(x, kind='mergesort')
        xs = x[order]
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and xs[j + 1] == xs[i]:
                j += 1
            if j > i:
                J[order[i:j + 1]] = (i + j) / 2.0 + 1
            i = j + 1
        return J

    def fastdelong(pred):
        x, y_ = pred[pos], pred[neg]
        tx, ty = midrank(x), midrank(y_)
        tz = midrank(np.concatenate([x, y_]))
        auc = (tz[:m].sum() - m * (m + 1) / 2.0) / (m * n)
        v01 = (tz[:m] - tx) / n
        v10 = 1.0 - (tz[m:] - ty) / m
        return auc, v01, v10

    a1, v01_1, v10_1 = fastdelong(p1)
    a2, v01_2, v10_2 = fastdelong(p2)
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s = s01 / m + s10 / n
    diff = a1 - a2
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    if var <= 0:
        return diff, np.nan, np.nan
    z = diff / np.sqrt(var)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return diff, z, p


def ols_hier(df, ycol, blocks, covars):
    """分层回归：返回各层 β、ΔR²、F 检验。"""
    blocks = [tuple(b) for b in blocks]
    allvars = [v for _, vs in blocks for v in vs]
    d = df.dropna(subset=[ycol] + list(covars) + allvars).copy()
    y = zscore(d[ycol]).values
    res = []
    prev_r2, prev_k = 0.0, 0
    X_all = []
    for name, vars_ in blocks:
        X_all = X_all + vars_
        X = sm.add_constant(d[X_all].apply(zscore).values)
        m = sm.OLS(y, X).fit()
        r2 = m.rsquared
        k = X.shape[1]
        df1 = k - prev_k
        df2 = len(d) - k
        if df1 > 0 and df2 > 0:
            F = ((r2 - prev_r2) / df1) / ((1 - r2) / df2)
            p = 1 - stats.f.cdf(F, df1, df2)
        else:
            F, p = np.nan, np.nan
        beta = m.params[-1] if len(vars_) == 1 else np.nan
        se = m.bse[-1] if len(vars_) == 1 else np.nan
        t = m.tvalues[-1] if len(vars_) == 1 else np.nan
        # 单变量块取该块变量的偏系数
        if len(vars_) == 1:
            res.append(dict(模型=name, n=len(d), R2=r2, dR2=r2 - prev_r2,
                            F=round(F, 2) if not np.isnan(F) else np.nan,
                            p=fmt_p(p), 新增变量=vars_[0],
                            beta=round(beta, 3), se=round(se, 3),
                            t=round(t, 2), p_beta=fmt_p(2 * (1 - stats.t.cdf(abs(t), df2)))))
        else:
            res.append(dict(模型=name, n=len(d), R2=r2, dR2=r2 - prev_r2,
                            F=round(F, 2) if not np.isnan(F) else np.nan,
                            p=fmt_p(p), 新增变量='+'.join(vars_), beta=np.nan,
                            se=np.nan, t=np.nan, p_beta=''))
        prev_r2, prev_k = r2, k
    return pd.DataFrame(res), d


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ''
    if p < 0.001:
        return '<.001'
    return f'{p:.3f}'


def cohen_d(a, b):
    na, nb = len(a), len(b)
    s = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / s


# ---------------------------------------------------------------- 1. 描述与相关
def descriptive(scl):
    rows, corr_rows = [], []
    for y, d in scl.groupby('year'):
        rows.append({
            '调查年度': int(y), 'n': len(d),
            '女生%': round(100 * (d['sex'] == 1).mean(), 1),
            '抑郁得分 M(SD)': f"{d['dep_pure'].mean():.2f} ({d['dep_pure'].std():.2f})",
            '焦虑得分 M(SD)': f"{d['anx'].mean():.2f} ({d['anx'].std():.2f})",
            '失眠指数 M(SD)': f"{d['sleep_idx'].mean():.2f} ({d['sleep_idx'].std():.2f})",
            '抑郁阳性%': round(100 * d['dep_pos'].mean(), 1),
            '失眠阳性%': round(100 * d['sleep_pos'].mean(), 1),
        })
        r_sd, p_sd = stats.pearsonr(d['sleep_idx'], d['dep_pure'])
        r_sa, p_sa = stats.pearsonr(d['sleep_idx'], d['anx'])
        r_ad, p_ad = stats.pearsonr(d['anx'], d['dep_pure'])
        corr_rows.append({'年度': int(y), 'n': len(d),
                          '失眠—抑郁 r': round(r_sd, 3), 'p': fmt_p(p_sd),
                          '失眠—焦虑 r': round(r_sa, 3), 'p ': fmt_p(p_sa),
                          '焦虑—抑郁 r': round(r_ad, 3), 'p  ': fmt_p(p_ad)})
    return pd.DataFrame(rows), pd.DataFrame(corr_rows)


# ---------------------------------------------------------------- 2. 分层回归
def hier_by_year(scl):
    covars = ['sex', 'dur_log']
    out = []
    for y, d in scl.groupby('year'):
        t, _ = ols_hier(d, 'dep_pure',
                        [('M1 控制变量', covars),
                         ('M2 +失眠指数', ['sleep_idx']),
                         ('M3 +焦虑因子', ['anx'])], covars)
        t.insert(0, '年度', int(y))
        out.append(t)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- 3. 剂量-反应
def dose_response(scl):
    def grp(v):
        if v == 0:
            return '无症状'
        if v < 1:
            return '轻度'
        if v < 2:
            return '中度'
        return '重度'
    order = ['无症状', '轻度', '中度', '重度']
    out, trend = [], []
    for y, d in scl.groupby('year'):
        d = d.copy()
        d['grp'] = d['sleep_idx'].map(grp)
        for g in order:
            s = d[d['grp'] == g]
            n, k = len(s), int(s['dep_pos'].sum())
            lo, hi = wilson(k, n)
            out.append({'年度': int(y), '失眠等级': g, 'n': n, '抑郁阳性 n': k,
                        '阳性率%': round(100 * k / n, 1) if n else np.nan,
                        '95%CI 下限': round(100 * lo, 1), '95%CI 上限': round(100 * hi, 1)})
        code = d['grp'].map({g: i for i, g in enumerate(order)})
        r, pr = stats.pearsonr(code, d['dep_pos'])
        z = r * np.sqrt(len(d) - 1)
        trend.append({'年度': int(y), 'n': len(d), '抑郁阳性 n': int(d['dep_pos'].sum()),
                      '趋势 r': round(r, 3), 'Cochran-Armitage Z': round(z, 2),
                      '趋势 p': fmt_p(2 * (1 - stats.norm.cdf(abs(z))))})
    return pd.DataFrame(out), pd.DataFrame(trend)


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0, c - h), min(1, c + h)


# ---------------------------------------------------------------- 4. ROC
def roc_models(scl):
    out, curves = [], {}
    for y, d in scl.groupby('year'):
        d = d.dropna(subset=['dep_pos', 'anx', 'sleep_idx', 'sex', 'dur_log'])
        X1 = sm.add_constant(np.column_stack([d['sex'], d['dur_log'], d['anx']]))
        m1 = sm.Logit(d['dep_pos'], X1).fit(disp=0)
        X2 = sm.add_constant(np.column_stack([d['sex'], d['dur_log'], d['anx'], d['sleep_idx']]))
        m2 = sm.Logit(d['dep_pos'], X2).fit(disp=0)
        p1, p2 = m1.predict(X1), m2.predict(X2)
        ytrue = d['dep_pos'].values
        a1, a2 = roc_auc_score(ytrue, p1), roc_auc_score(ytrue, p2)
        ci1 = boot_auc_ci(ytrue, p1, seed=20261201 + int(y))
        ci2 = boot_auc_ci(ytrue, p2, seed=20261202 + int(y))
        diff, z, p = delong_test(ytrue, p2, p1)   # 加入失眠 - 未加入
        out.append({'年度': int(y), 'n': len(d), '阳性 n': int(ytrue.sum()),
                    'AUC 焦虑+控制': round(a1, 3), '95%CI': f'[{ci1[0]:.3f}, {ci1[1]:.3f}]',
                    'AUC +失眠': round(a2, 3), '95%CI ': f'[{ci2[0]:.3f}, {ci2[1]:.3f}]',
                    'ΔAUC': round(a2 - a1, 4), 'DeLong z': round(z, 2), 'DeLong p': fmt_p(p)})
        curves[int(y)] = (roc_curve(ytrue, p1), roc_curve(ytrue, p2), a1, a2)
    return pd.DataFrame(out), curves


def boot_auc_ci(y, p, B=500, seed=None):
    """Bootstrap AUC 置信区间。给定 seed 时使用独立随机流，
    保证结果不受此前调用次数影响（可复现）。"""
    rng = RNG if seed is None else np.random.default_rng(seed)
    idx = np.arange(len(y))
    vals = []
    for _ in range(B):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].sum() in (0, len(b)):
            continue
        vals.append(roc_auc_score(y[b], p[b]))
    return np.percentile(vals, [2.5, 97.5])


# ---------------------------------------------------------------- 5. 分性别/分学科
def subgroup(scl):
    out = []
    for y, d in scl.groupby('year'):
        for sex, lab in [(0, '男'), (1, '女')]:
            s = d[d['sex'] == sex]
            r, p = stats.pearsonr(s['sleep_idx'], s['dep_pure'])
            b = sm.OLS(zscore(s['dep_pure']), sm.add_constant(
                np.column_stack([zscore(s['sleep_idx']), s['dur_log']]))).fit()
            out.append({'年度': int(y), '分组': f'性别-{lab}', 'n': len(s),
                        'r': round(r, 3), 'p': fmt_p(p), 'β': round(b.params[1], 3)})
    return pd.DataFrame(out)


def main():
    scl = pd.read_parquet(os.path.join(CACHE, 'scl.parquet'))
    desc, corr = descriptive(scl)
    hier = hier_by_year(scl)
    dose, trend = dose_response(scl)
    roc, curves = roc_models(scl)
    sub = subgroup(scl)
    with pd.ExcelWriter(os.path.join(TAB, '表1_描述统计与相关.xlsx')) as w:
        desc.to_excel(w, sheet_name='表1a_年度描述', index=False)
        corr.to_excel(w, sheet_name='表1b_相关矩阵', index=False)
    hier.to_excel(os.path.join(TAB, '表2_分层回归.xlsx'), index=False)
    with pd.ExcelWriter(os.path.join(TAB, '表3_剂量反应.xlsx')) as w:
        dose.to_excel(w, sheet_name='表3a_分级阳性率', index=False)
        trend.to_excel(w, sheet_name='表3b_趋势检验', index=False)
    roc.to_excel(os.path.join(TAB, '表4_ROC比较.xlsx'), index=False)
    sub.to_excel(os.path.join(TAB, '表4b_性别分层.xlsx'), index=False)
    print(desc.to_string(index=False))
    print()
    print(corr.to_string(index=False))
    print()
    print(hier.to_string(index=False))
    print()
    print(dose.to_string(index=False))
    print()
    print(trend.to_string(index=False))
    print()
    print(roc.to_string(index=False))
    print()
    print(sub.to_string(index=False))


if __name__ == '__main__':
    main()
