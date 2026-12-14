# -*- coding: utf-8 -*-
"""数据构建：五套测量体系 → 统一面板 + 样本流失表。"""
import os, re
import numpy as np
import pandas as pd
from .config import (RAW, CACHE, TAB, SCL_DEP13, SCL_DEP_PURE, SCL_ANX10, SCL_SLEEP3,
                     SCL_FEATURES, SCL_DEP_CUT, SCL_SLEEP_CUT, SCL_N_ITEM,
                     UPI_LIE, UPI_SLEEP_Q, UPI_TOTAL_CORE, SDS_N_ITEM, SDS_REVERSE,
                     SDS_SLEEP_Q, BDI_ITEMS, BDI_SLEEP_Q, BDI_PURE,
                     LETTER_ABCD, BDI_MAP, UPI_MAP, MIN_SEC_PER_ITEM, EXCLUDE_YMS)

FLOW = []      # 样本流失记录

# 编号列：原始库分来源命名为 用户I3 / 帐号 / 学号；公开包脱敏后统一为「受试编号」。
# 本函数只做列名解析，不改变任何清洗顺序，故同一份代码可跑原始库与公开包。
ID_ALIASES = {
    'scl': ('用户I3', '受试编号'),
    'old': ('帐号', '受试编号'),
    'bdi': ('学号', '受试编号'),
}


def _key(df, kind):
    for c in ID_ALIASES[kind]:
        if c in df.columns:
            return c
    raise KeyError(f'未找到 {kind} 编号列（候选 {ID_ALIASES[kind]}）；'
                   f'实际前几列：{list(df.columns)[:10]}')


def _log(step, n, note=''):
    FLOW.append({'步骤': step, '剩余样本量': int(n), '说明': note})


def _dur_from_text(s):
    """'1分39秒' -> 99"""
    if pd.isna(s):
        return np.nan
    s = str(s)
    m = re.match(r'(?:(\d+)\s*时)?\s*(?:(\d+)\s*分)?\s*(?:(\d+)\s*秒)?', s)
    if not m:
        return np.nan
    hh, mm, ss = (int(x) if x else 0 for x in m.groups())
    return hh * 3600 + mm * 60 + ss


def _dedup(df, key, tcol='_dur'):
    df = df.sort_values([key, tcol], ascending=[True, False])   # 保留作答最完整者
    return df.drop_duplicates(subset=[key], keep='first')


# =====================================================================
# 一、SCL-90（同源 3 年）
# =====================================================================
def build_scl():
    d = pd.read_excel(RAW['scl'])
    d.columns = [str(c) for c in d.columns]
    d['ym'] = d['测评时间'].astype(str).str[:7]
    d['yr'] = d['ym'].str[:4].astype(int)
    d['grade'] = pd.to_numeric(d['年级'], errors='coerce')
    _log('SCL-90 原始记录（清洗库全量）', len(d))

    d = d[~d['ym'].isin(EXCLUDE_YMS)]
    _log('剔除 2020-05/06 补测', len(d), '与冯乐工程口径一致')

    d = d[d['grade'] == d['yr']]
    _log('仅保留当年入学新生（年级=测评年）', len(d))

    d = d[d['yr'].isin([2020, 2021, 2023])]
    _log('限定 2020/2021/2023 三个年度', len(d))

    d['_dur'] = pd.to_numeric(d['测评时长（秒）'], errors='coerce')
    d = d[d['_dur'] >= MIN_SEC_PER_ITEM * SCL_N_ITEM]
    _log(f'作答时长 ≥{MIN_SEC_PER_ITEM*SCL_N_ITEM:.0f}s（1.3 秒/题）', len(d))

    qcols = [f'Q{i}' for i in range(1, 91)]
    d = d.dropna(subset=qcols)
    _log('90 题全部作答', len(d))

    kid = _key(d, 'scl')
    d = _dedup(d, kid)
    _log('同年度重复作答去重（保留最完整 1 条）', len(d))

    d['dep_pure'] = d[[f'Q{i}' for i in SCL_DEP_PURE]].mean(axis=1)
    d['dep_full'] = d[[f'Q{i}' for i in SCL_DEP13]].mean(axis=1)
    d['anx'] = d[[f'Q{i}' for i in SCL_ANX10]].mean(axis=1)
    d['sleep_idx'] = d[[f'Q{i}' for i in SCL_SLEEP3]].mean(axis=1)
    d['dep_pos'] = (d['dep_pure'] >= SCL_DEP_CUT).astype(int)
    d['dep_pos_full'] = (d['dep_full'] >= SCL_DEP_CUT).astype(int)
    d['sleep_pos'] = (d['sleep_idx'] >= SCL_SLEEP_CUT).astype(int)
    d['sleep_bin'] = (d['sleep_idx'] > 0).astype(int)          # 任一睡眠条目 >0
    d['anx_pos'] = (d['anx'] >= 1).astype(int)
    d['year'] = d['yr']
    d['id'] = d[kid].astype(str)
    d['sex'] = d['性别'].map({'男': 0, '女': 1})
    d['sex_raw'] = d['性别']
    d['college'] = d['学院']
    d['dur_log'] = np.log1p(d['_dur'])
    keep = (['id', 'year', 'sex', 'sex_raw', 'college', 'dur_log', 'dep_pure', 'dep_full',
             'anx', 'sleep_idx', 'dep_pos', 'dep_pos_full', 'sleep_pos', 'sleep_bin', 'anx_pos']
            + [f'Q{i}' for i in range(1, 91)])
    out = d[keep].copy()
    out.to_parquet(os.path.join(CACHE, 'scl.parquet'))
    print('[SCL] n =', len(out), '| by year:', out.groupby('year').size().to_dict())
    print('     抑郁阳性率:', out.groupby('year')['dep_pos'].mean().round(4).to_dict())
    print('     睡眠阳性率:', out.groupby('year')['sleep_pos'].mean().round(4).to_dict())
    return out


# =====================================================================
# 二、2022：UPI → SDS（跨源一）
# =====================================================================
def _read_old(path):
    hdr = pd.read_excel(path, header=None, skiprows=3, nrows=1).iloc[0].tolist()
    d = pd.read_excel(path, header=None, skiprows=4)
    d.columns = hdr
    return d


def build_2022():
    u = _read_old(RAW['upi22'])
    s = _read_old(RAW['sds22'])
    _log('2022 UPI 原始记录', len(u))
    _log('2022 SDS 原始记录', len(s))

    for d in (u, s):
        d['入学年份'] = pd.to_numeric(d['入学年份'], errors='coerce')
    u = u[u['入学年份'] == 2022]
    s = s[s['入学年份'] == 2022]
    _log('2022 UPI 仅新生', len(u))
    _log('2022 SDS 仅新生', len(s))

    u['_dur'] = pd.to_numeric(u['测评时长（秒）'], errors='coerce')
    s['_dur'] = pd.to_numeric(s['测评时长（秒）'], errors='coerce')
    u = u[u['_dur'] >= MIN_SEC_PER_ITEM * 64]
    s = s[s['_dur'] >= MIN_SEC_PER_ITEM * SDS_N_ITEM]
    _log('2022 两表时长达标（1.3 秒/题）', min(len(u), len(s)), f'UPI={len(u)}, SDS={len(s)}')

    ucols = [c for c in u.columns if isinstance(c, (int, np.integer)) and 1 <= c <= 64]
    scols = [c for c in s.columns if isinstance(c, (int, np.integer)) and 1 <= c <= 20]
    assert len(ucols) == 64 and len(scols) == 20, (len(ucols), len(scols))

    # UPI 计分（A=是=1）
    um = u[ucols].applymap(lambda x: UPI_MAP.get(str(x).strip().upper(), np.nan)) \
        if hasattr(u[ucols], 'applymap') else u[ucols].apply(lambda c: c.map(lambda x: UPI_MAP.get(str(x).strip().upper(), np.nan)))
    u['upi_total'] = um[[q for q in UPI_TOTAL_CORE]].sum(axis=1, min_count=56)
    u['sleep_item'] = um[UPI_SLEEP_Q]
    u = u.dropna(subset=['sleep_item'])
    _log('2022 UPI 睡眠条目可用', len(u))

    # SDS 计分（A=1..D=4，10 条反向）
    sm = s[scols].apply(lambda c: c.map(lambda x: LETTER_ABCD.get(str(x).strip().upper(), np.nan)))
    raw = sm.sum(axis=1, min_count=SDS_N_ITEM)
    rev = s[scols][[q for q in scols if q in SDS_REVERSE]] \
        .apply(lambda c: c.map(lambda x: LETTER_ABCD.get(str(x).strip().upper(), np.nan)))
    raw_adj = raw + (len(SDS_REVERSE) * 5) - 2 * rev.sum(axis=1)
    s['sds_raw'] = raw_adj
    s['sds_std'] = np.floor(raw_adj * 1.25)
    # 剔除睡眠条目（第 4 题）后的纯净分
    keepc = [q for q in scols if q != SDS_SLEEP_Q]
    raw_p = sm[keepc].sum(axis=1, min_count=len(keepc))
    rev_p = sm[[q for q in keepc if q in SDS_REVERSE]].sum(axis=1)
    s['sds_raw_pure'] = raw_p + (len([q for q in keepc if q in SDS_REVERSE]) * 5) - 2 * rev_p
    s['sds_std_pure'] = np.floor(s['sds_raw_pure'] * 1.25)
    s = s.dropna(subset=['sds_raw'])
    _log('2022 SDS 计分可用', len(s))

    ku, ks = _key(u, 'old'), _key(s, 'old')
    m = u.merge(s[[ks, 'sds_raw', 'sds_std', 'sds_raw_pure', 'sds_std_pure']]
                .rename(columns={ks: ku}),
                on=ku, how='inner')
    _log(f'2022 UPI∩SDS 按{ku}匹配', len(m))

    m['id'] = m[ku].astype(str)
    m = _dedup(m, 'id', '_dur')
    _log('2022 去重', len(m))

    m['year'] = 2022
    m['sex'] = m['性别'].map({'男': 0, '女': 1})
    m['sex_raw'] = m['性别']
    m['college'] = m['学院']
    m['dur_log'] = np.log1p(m['_dur'])
    # 主结局：SDS 标准分（剔除睡眠题）≥53
    m['dep_pos'] = (m['sds_std_pure'] >= 53).astype(int)
    m['dep_pos_full'] = (m['sds_std'] >= 53).astype(int)
    m['dep_score'] = m['sds_std_pure']
    m['dep_score_full'] = m['sds_std']
    m['sleep_pos'] = m['sleep_item'].astype(int)
    m['sleep_bin'] = m['sleep_pos']
    out = m[['id', 'year', 'sex', 'sex_raw', 'college', 'dur_log', 'sleep_item',
             'sleep_pos', 'sleep_bin', 'dep_score', 'dep_score_full', 'dep_pos', 'dep_pos_full',
             'sds_raw', 'sds_std', 'sds_raw_pure', 'sds_std_pure', 'upi_total']].copy()
    out.to_parquet(os.path.join(CACHE, 'y2022.parquet'))
    print('[2022] n =', len(out), '| 睡眠阳性率', round(out['sleep_pos'].mean(), 4),
          '| SDS 阳性率(纯)', round(out['dep_pos'].mean(), 4),
          '| (全)', round(out['dep_pos_full'].mean(), 4))
    return out


# =====================================================================
# 三、2024-2026：UPI → BDI（跨源二）
# =====================================================================
def build_bdi(year, upi_key, cri_key):
    u = pd.read_excel(RAW[upi_key])
    c = pd.read_excel(RAW[cri_key])
    _log(f'{year} UPI 原始', len(u))
    _log(f'{year} 危机量表原始', len(c))
    for d in (u, c):
        d['入学年份'] = pd.to_numeric(d['入学年份'], errors='coerce')
    u = u[u['入学年份'] == year]
    c = c[c['入学年份'] == year]
    _log(f'{year} UPI 仅新生', len(u))
    _log(f'{year} 危机量表仅新生', len(c))

    u['_dur'] = u['答题时长'].map(_dur_from_text)
    c['_dur'] = c['答题时长'].map(_dur_from_text)
    u = u[u['_dur'] >= MIN_SEC_PER_ITEM * 64]
    c = c[c['_dur'] >= MIN_SEC_PER_ITEM * 96]
    _log(f'{year} 两表时长达标', min(len(u), len(c)), f'UPI={len(u)}, CRI={len(c)}')

    uq = [f'Q{i}' for i in range(1, 65)]
    u['sleep_item'] = u[f'Q{UPI_SLEEP_Q}'].map(lambda x: UPI_MAP.get(str(x).strip().upper(), np.nan))
    u = u.dropna(subset=['sleep_item'])

    bq = [f'Q{i}' for i in BDI_ITEMS]
    bm = c[bq].apply(lambda col: col.map(lambda x: BDI_MAP.get(str(x).strip().upper(), np.nan)))
    c['bdi_total'] = bm[bq].sum(axis=1, min_count=len(bq))
    c['bdi_pure'] = bm[[f'Q{i}' for i in BDI_PURE]].sum(axis=1, min_count=len(BDI_PURE))
    c = c.dropna(subset=['bdi_total'])
    _log(f'{year} BDI 计分可用', len(c))

    ku, kc = _key(u, 'bdi'), _key(c, 'bdi')
    m = u[[ku, '性别', '组织机构2', '_dur', 'sleep_item']].merge(
        c[[kc, 'bdi_total', 'bdi_pure']].rename(columns={kc: ku}), on=ku, how='inner')
    _log(f'{year} UPI∩BDI 按{ku}匹配', len(m))

    m['id'] = m[ku].astype(str)
    m = _dedup(m, 'id', '_dur')
    _log(f'{year} 去重', len(m))

    m['year'] = year
    m['sex'] = m['性别'].map({'男': 0, '女': 1})
    m['sex_raw'] = m['性别']
    m['college'] = m['组织机构2']
    m['dur_log'] = np.log1p(m['_dur'])
    m['dep_pos'] = (m['bdi_pure'] >= 13).astype(int)      # 剔除睡眠题后 >=13
    m['dep_pos_full'] = (m['bdi_total'] >= 14).astype(int)
    m['dep_score'] = m['bdi_pure']
    m['dep_score_full'] = m['bdi_total']
    m['sleep_pos'] = m['sleep_item'].astype(int)
    m['sleep_bin'] = m['sleep_pos']
    return m[['id', 'year', 'sex', 'sex_raw', 'college', 'dur_log', 'sleep_item',
              'sleep_pos', 'sleep_bin', 'dep_score', 'dep_score_full',
              'dep_pos', 'dep_pos_full', 'bdi_total', 'bdi_pure']].copy()


def build_cross():
    y22 = build_2022()
    parts = [y22]
    for y, k1, k2 in [(2024, 'upi24', 'cri24'), (2025, 'upi25', 'cri25'), (2026, 'upi26', 'cri26')]:
        p = build_bdi(y, k1, k2)
        print(f'[{y}] n =', len(p), '| 睡眠阳性率', round(p['sleep_pos'].mean(), 4),
              '| BDI 阳性率(纯)', round(p['dep_pos'].mean(), 4),
              '| (全)', round(p['dep_pos_full'].mean(), 4))
        parts.append(p)
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(os.path.join(CACHE, 'cross.parquet'))
    print('[跨源合计] n =', len(out), '| by year:', out.groupby('year').size().to_dict())
    return out


def main():
    scl = build_scl()
    cross = build_cross()
    f = pd.DataFrame(FLOW)
    f.to_excel(os.path.join(TAB, '表0_样本流失与清洗记录.xlsx'), index=False)
    print('\n样本流失记录：')
    print(f.to_string(index=False))


if __name__ == '__main__':
    main()
