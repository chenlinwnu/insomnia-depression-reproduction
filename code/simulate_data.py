# -*- coding: utf-8 -*-
"""
simulate_data.py — 生成与原始库字段结构一致的**模拟数据**

本发布包不含任何真实个体记录。本脚本按论文报告的样本流失链（表 0）与
条目边际分布，重建一套完全虚构的数据，使 code/src 的清洗、统计与建模
流程可原样运行、结论方向与量级可复现。

用法（在 code/ 目录下）：
    python simulate_data.py                # 全量（默认 scale=1.0，复现表 0 的记录量）
    python simulate_data.py --scale 0.1    # 十分之一，快速试跑

生成到 ../data_synthetic/raw/：
    scl90.xlsx                             SCL-90（2020/2021/2023，含脏数据环节）
    upi_2022.xlsx  sds_2022.xlsx           跨源一（旧版导出格式，带前导行）
    upi_2024..26.xlsx cri_2024..26.xlsx    跨源二（新版导出格式）

隐私：不生成姓名、手机号、身份证号、家庭住址、出生日期、真实校名与院系名；
不给任何行标注学号或登录账号，全部记录只带一个随机「受试编号」（前缀+十六进制），
仅用于去重与跨表匹配，不含个人信息语义。详见 docs/DATA_DICTIONARY.md。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from src.config import (SCL_FACTORS, SCL_DEP13, SCL_SLEEP3,
                        SDS_REVERSE, SEED)   # noqa: E402

# =====================================================================
# 一、构造参数（来自论文表 0 的记录量与已清洗数据的群体统计量）
# =====================================================================
SCL_TOTAL = 77371
SCL_MAYJUN = 21422          # 剔除 2020-05/06 补测后剩 55,949
SCL_NONFRESH = 34203        # 仅当年入学新生后剩 21,746
SCL_SHORT = 172             # 作答时长不足 → 21,574
SCL_MISSING = 81            # 关键条目缺失 → 21,493
SCL_DUP = 1                 # 同年度重复作答 → 21,492
SCL_CLEAN_BY_YEAR = {2020: 6604, 2021: 7398, 2023: 7490}

DEP_RATE = {2020: 0.071, 2021: 0.109, 2023: 0.126}      # 抑郁阳性率
SLEEP_RATE = {2020: 0.133, 2021: 0.172, 2023: 0.166}    # 失眠阳性率

# SCL-90 条目均值（0-4 分），用于对齐边际分布
SCL_MEANS = [
    0.388, 0.498, 0.552, 0.167, 0.582, 0.289, 0.266, 0.389, 1.014, 1.191,
    0.708, 0.156, 0.319, 0.520, 0.063, 0.096, 0.122, 0.350, 0.341, 0.462,
    0.714, 0.153, 0.222, 0.315, 0.366, 0.441, 0.499, 0.540, 0.519, 0.353,
    0.466, 0.328, 0.262, 0.535, 0.396, 0.296, 0.236, 0.744, 0.243, 0.279,
    0.624, 0.421, 0.167, 0.313, 0.981, 0.833, 0.207, 0.109, 0.125, 0.586,
    0.381, 0.123, 0.211, 0.314, 0.477, 0.294, 0.718, 0.160, 0.342, 0.463,
    0.790, 0.330, 0.155, 0.304, 0.270, 0.470, 0.182, 0.375, 0.199, 0.326,
    0.291, 0.171, 0.402, 0.211, 0.191, 0.306, 0.366, 0.189, 0.261, 0.238,
    0.091, 0.186, 0.118, 0.239, 0.748, 0.927, 0.218, 0.311, 0.126, 0.158,
]
SCL_CUTS = [0.9, 1.6, 2.4, 3.2]          # 0-4 分的四个切点

# 各维度的载荷 (a=一般痛苦 G, b=维度特异因子)
# 参数经网格搜索校准：使 dep_pure 均值 .35、阳性率 .103、r(焦虑,抑郁)≈.83、
# r(失眠,抑郁)≈.52、r(失眠,焦虑)≈.55、控制焦虑后 β≈.08，与已发表描述的分布形状一致。
LOAD = {
    'dep': (0.75, 0.00), 'anx': (0.72, 0.18), 'sleep': (0.47, 0.15),
    'appetite_low': (0.60, 0.30), 'appetite_high': (0.45, 0.30),
    'other': (0.62, 0.35),
}
# 睡眠条目额外负载在「焦虑特异因子」上。真实数据 r(失眠,焦虑)=.546 高于 r(失眠,抑郁)=.516，
# 而共同痛苦因子 G 无法同时满足这两个量；这一额外载荷正是控制焦虑后 β 塌缩到 .08 的来源。
SLEEP_ANX = 0.16
SLOPE = 0.55     # UPI Q16（常常失眠）对 G 的 logit 斜率

CROSS = {
    2022: dict(n=7853, dep=0.108, sleep=0.115, r=0.266, mean=2.036, cuts=[2.10, 2.90, 3.60]),
    2024: dict(n=8418, dep=0.084, sleep=0.068, r=0.321, mean=0.221, cuts=[0.60, 1.40, 2.20]),
    2025: dict(n=8398, dep=0.070, sleep=0.067, r=0.352, mean=0.193, cuts=[0.60, 1.40, 2.20]),
    2026: dict(n=8529, dep=0.077, sleep=0.083, r=0.372, mean=0.199, cuts=[0.60, 1.40, 2.20]),
}

FLOW = {
    2022: dict(upi_raw=8203, cri_raw=8156, upi_fresh=8107, cri_fresh=8060,
               upi_ok=7903, cri_ok=8049, matched=7854),
    2024: dict(upi_raw=26614, cri_raw=26645, upi_fresh=8539, cri_fresh=8539,
               upi_ok=8424, cri_ok=8510, matched=8418),
    2025: dict(upi_raw=27552, cri_raw=27569, upi_fresh=8584, cri_fresh=8584,
               upi_ok=8406, cri_ok=8546, matched=8398),
    2026: dict(upi_raw=25322, cri_raw=25388, upi_fresh=8628, cri_fresh=8632,
               upi_ok=8532, cri_ok=8618, matched=8529),
}

COLLEGES = ['文学院', '历史学院', '教育学院', '经济学院', '外国语学院',
            '数学学院', '物理学院', '化学学院']

OUT_DIR = os.path.join(HERE, '..', 'data_synthetic', 'raw')


# =====================================================================
# 二、工具
# =====================================================================
def bisect(f, lo, hi, iters=40):
    """单调递增函数求根。"""
    flo = f(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mu_for_mean(target, cuts):
    """求正态均值 μ，使 E[Σ 1(z > cut)] = target。"""
    cuts = np.asarray(cuts, float)
    return bisect(lambda mu: norm.sf(cuts - mu).sum() - target, -8.0, 8.0)


def discretize(z, cuts, base=0):
    out = np.full(z.shape, base, dtype=np.int8)
    for t in cuts:
        out += (z > t).astype(np.int8)
    return out


def write_xlsx(df, path, startrow=0, preamble=None):
    # 注意：不要开 constant_memory——它会让字符串列只剩最后一行（XlsxWriter 的
    # 逐行刷新与 pandas 的写单元格顺序冲突）。
    writer = pd.ExcelWriter(
        path, engine='xlsxwriter',
        engine_kwargs={'options': {'strings_to_numbers': False}})
    df.to_excel(writer, index=False, startrow=startrow)
    if preamble:
        ws = writer.sheets['Sheet1']
        for (r, c), text in preamble.items():
            ws.write(r, c, text)
    writer.close()


def fake_id(rng, n, prefix='P', width=9):
    """生成不含个人信息语义的受试编号：前缀 + 大写十六进制。

    刻意不用纯数字、也不用年份前缀，避免与学号/账号的形态相似（此前
    用「2024+6位数字」生成，视觉上与真实学号难以区分，被数据银行判为
    疑似个人信息）。编号仅用于同一文件内去重与两份量表之间的匹配，
    由随机数生成，无法回溯到任何真实个人。
    """
    if n <= 0:
        return []
    seen, out = set(), []
    while len(out) < n:
        s = f'{prefix}{int(rng.integers(0, 16 ** width)):0{width}X}'
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def dur_text(sec):
    return [f'{int(s) // 60}分{int(s) % 60}秒' for s in sec]


def dates(rng, year, n, months=(9, 10)):
    d = rng.integers(1, 28, n)
    m = rng.integers(months[0], months[1] + 1, n)
    return [f'{year}-{mm:02d}-{dd:02d} {rng.integers(8, 21):02d}:'
            f'{rng.integers(0, 60):02d}:{rng.integers(0, 60):02d}'
            for dd, mm in zip(d, m)]


def scale_n(base, scale, lo=1):
    return max(lo, int(round(base * scale)))


# =====================================================================
# 三、SCL-90
# =====================================================================
def scl_params():
    dom = {}
    mapping = {'F1_躯体化': 'other', 'F2_强迫': 'other', 'F3_人际敏感': 'other',
               'F4_抑郁': 'dep', 'F5_焦虑': 'anx', 'F6_敌对': 'other',
               'F7_恐怖': 'other', 'F8_偏执': 'other', 'F9_精神病性': 'other',
               'F10_附加': 'other'}
    for name, items in SCL_FACTORS.items():
        for i in items:
            dom[i] = mapping[name]
    for i in SCL_SLEEP3:
        dom[i] = 'sleep'
    dom[19] = 'appetite_low'
    dom[60] = 'appetite_high'
    # 五元组：条目号、G 载荷、维度特异载荷、维度名、焦虑特异因子载荷
    return [(i, LOAD[dom[i]][0], LOAD[dom[i]][1], dom[i],
             SLEEP_ANX if dom[i] == 'sleep' else 0.0) for i in range(1, 91)]


def _latent(params, mu, G, D, E):
    """由因子得分还原 90 条目的潜变量（scl_build 与 scl_calibrate 共用，避免两处口径漂移）。"""
    z = np.empty((len(G), len(params)))
    for j, (item, a, b, dname, b2) in enumerate(params):
        u = np.sqrt(max(0.0, 1.0 - a * a - b * b - b2 * b2))
        z[:, j] = mu[j] + a * G + b * D[dname] + b2 * (D['anx'] if b2 else 0.0) + u * E[:, j]
    return z


def scl_calibrate(params, mu, rng, n=30000):
    """逐年标定 G 的位移与睡眠条目的偏移，使两类阳性率对齐论文。"""
    dep_idx = [i - 1 for i in SCL_DEP13 if i not in (14, 30)]
    sleep_idx = [i - 1 for i in SCL_SLEEP3]
    a_vec = np.array([a for _, a, _, _, _ in params])
    G0 = rng.normal(0, 1, n)
    E = rng.normal(0, 1, (n, 90))
    D = {d: rng.normal(0, 1, n) for d in {p[3] for p in params}}

    z0 = _latent(params, mu, G0, D, E)

    def pos_rate(z_sub, cut=1.0):
        """人均条目均分 ≥ cut 的比例，与 analysis.py 的判定一致。"""
        return (discretize(z_sub, SCL_CUTS).mean(axis=1) >= cut).mean()

    out = {}
    for year in (2020, 2021, 2023):
        # G 的位移等价于每条目加上 a_j * delta，故无需重建整张潜变量矩阵
        delta = bisect(lambda dd: pos_rate(z0[:, dep_idx] + a_vec[dep_idx] * dd)
                       - DEP_RATE[year], -1.5, 1.5)
        base_sleep = z0[:, sleep_idx] + a_vec[sleep_idx] * delta
        shift = bisect(lambda s: pos_rate(base_sleep + s) - SLEEP_RATE[year], -1.5, 1.5)
        out[year] = (delta, shift)
    return out


def scl_build(rng, n, delta, shift, params, mu):
    G = rng.normal(delta, 1.0, n)
    D = {d: rng.normal(0, 1, n) for d in {p[3] for p in params}}
    E = rng.normal(0, 1, (n, 90))
    z = _latent(params, mu, G, D, E)
    # 睡眠条目的位置偏移只作用于 Q44/Q64/Q66，用于对齐各年失眠阳性率
    z[:, [i - 1 for i in SCL_SLEEP3]] += shift
    X = np.empty((n, 90), dtype=np.int8)
    for j in range(90):
        X[:, j] = discretize(z[:, j], SCL_CUTS)
    return X


def scl_frame(rng, X, years_col, grade_col):
    n = X.shape[0]
    df = pd.DataFrame(X, columns=[f'Q{i}' for i in range(1, 91)])
    df['总分'] = X.sum(axis=1)
    df['标准差'] = X.std(axis=1).round(3)
    for name, items in SCL_FACTORS.items():
        df[name] = X[:, [i - 1 for i in items]].mean(axis=1).round(3)
    df['受试编号'] = fake_id(rng, n, 'P', 9)
    df['性别'] = np.where(rng.random(n) < 0.696, '女', '男')
    df['学历'] = '大学本科'
    df['测评时间'] = dates(rng, 2020, n)
    # 作答时长与抑郁相关 r≈.31（原始库实测），使控制变量模型具有真实解释力
    dep_pure = X[:, [i - 1 for i in SCL_DEP13 if i not in (14, 30)]].mean(axis=1)
    z = (dep_pure - dep_pure.mean()) / (dep_pure.std() + 1e-9)
    dur_log = 5.655 + 0.344 * (0.309 * z + 0.951 * rng.normal(0, 1, n))
    df['测评时长（秒）'] = np.clip(np.exp(dur_log), 130, 3600).astype(int)
    df['学院'] = rng.choice(COLLEGES, n)
    df['年级'] = 2020
    return df


def cheap_items(rng, n):
    """被剔除的脏数据行不需要因子结构，按边际分布随机生成。"""
    X = np.zeros((n, 90), dtype=np.int8)
    for j, m in enumerate(SCL_MEANS):
        p = np.array([m * 0.74, m * 0.15, m * 0.07, m * 0.04])
        p = np.clip(p, 0, None)
        p = np.append(p, max(0.0, 1.0 - p.sum()))
        X[:, j] = rng.choice(5, size=n, p=p / p.sum())
    return X


def gen_scl(rng, scale, out_dir):
    params = scl_params()
    mu = np.array([mu_for_mean(m, SCL_CUTS) for m in SCL_MEANS])
    calib = scl_calibrate(params, mu, rng)

    frames = []
    for year in (2020, 2021, 2023):
        n = scale_n(SCL_CLEAN_BY_YEAR[year], scale)
        delta, shift = calib[year]
        X = scl_build(rng, n, delta, shift, params, mu)
        f = scl_frame(rng, X, year, year)
        f['测评时间'] = dates(rng, year, n)
        f['年级'] = year
        dep = X[:, [i - 1 for i in SCL_DEP13 if i not in (14, 30)]].mean(axis=1)
        slp = X[:, [i - 1 for i in SCL_SLEEP3]].mean(axis=1)
        print(f'  SCL {year}: n={n:,}  抑郁阳性 {np.mean(dep >= 1):.3f}'
              f'  失眠阳性 {np.mean(slp >= 1):.3f}')
        frames.append(f)
    clean = pd.concat(frames, ignore_index=True)

    dirty = []
    # (1) 2020 年 5-6 月补测
    n = scale_n(SCL_MAYJUN, scale)
    f = scl_frame(rng, cheap_items(rng, n), 2020, 2020)
    f['测评时间'] = [f'2020-{rng.integers(5, 7):02d}-{rng.integers(10, 28):02d} '
                     f'{rng.integers(9, 18):02d}:00:00' for _ in range(n)]
    dirty.append(f)
    # (2) 非当年入学（全年级普测）
    n = scale_n(SCL_NONFRESH, scale)
    f = scl_frame(rng, cheap_items(rng, n), 2020, 2020)
    yy = rng.choice([2020, 2021, 2023], n)
    f['年级'] = rng.integers(1, 5, n)     # 1-4 年级，必然不等于 2020/2021/2023
    f['测评时间'] = [dates(rng, int(y), 1)[0] for y in yy]
    dirty.append(f)
    # (3) 作答时长不足
    n = scale_n(SCL_SHORT, scale)
    f = scl_frame(rng, cheap_items(rng, n), 2020, 2020)
    yy = rng.choice([2020, 2021, 2023], n)
    f['年级'] = yy
    f['测评时间'] = [dates(rng, int(y), 1)[0] for y in yy]
    f['测评时长（秒）'] = rng.integers(40, 110, n)
    dirty.append(f)
    # (4) 关键条目缺失
    n = scale_n(SCL_MISSING, scale)
    f = scl_frame(rng, cheap_items(rng, n), 2020, 2020)
    yy = rng.choice([2020, 2021, 2023], n)
    f['年级'] = yy
    f['测评时间'] = [dates(rng, int(y), 1)[0] for y in yy]
    for r in range(n):
        f.loc[r, f'Q{rng.integers(1, 91)}'] = np.nan
    dirty.append(f)
    # (5) 同年度重复作答：时长略短，去重时保留原记录
    if SCL_DUP:
        dup = clean.iloc[[0]].copy()
        dup['测评时长（秒）'] = int(dup['测评时长（秒）'].iloc[0]) - 1
        dirty.append(dup)

    allx = pd.concat([clean] + dirty, ignore_index=True)
    allx = allx.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    allx.insert(0, '序号', np.arange(1, len(allx) + 1))
    cols = (['序号'] + [f'Q{i}' for i in range(1, 91)] +
            ['总分', '标准差'] + list(SCL_FACTORS) +
            ['受试编号', '性别', '学历',
             '测评时间', '测评时长（秒）', '学院', '年级'])
    write_xlsx(allx[cols], os.path.join(out_dir, 'scl90.xlsx'))
    print(f'[SCL-90] 写出 {len(allx):,} 条（其中有效 {len(clean):,} 条）')


# =====================================================================
# 四、跨源样本（2022 旧版格式 / 2024-2026 新版格式）
# =====================================================================
def cross_core(rng, year, n_items, n_base, grid):
    """生成"匹配核心"：共享潜变量 G，返回 (抑郁量表矩阵, 睡眠条目 0/1, 参数)。

    失眠条目是二分类，其与抑郁的相关由 logit 斜率决定（载荷 a 到 0.5 以后
    基本饱和），因此这里固定 a，反解斜率 slope 来对齐目标相关。
    """
    t = CROSS[year]
    G = rng.normal(0, 1, n_base)
    cuts = t['cuts']
    mu = mu_for_mean(t['mean'], cuts)
    E = rng.normal(0, 1, (n_base, n_items))
    a = 0.85

    def draw(shift):
        z = np.empty((n_base, n_items))
        for j in range(n_items):
            z[:, j] = mu + shift + a * G + np.sqrt(1 - a * a) * E[:, j]
        return discretize(z, cuts, base=grid)

    sleep_col = 15 if n_items == 21 else 3        # BDI 第16题 / SDS 第4题
    pure = lambda v: np.delete(v, sleep_col, axis=1)   # noqa: E731
    base_rate = t['sleep']

    # 固定随机数后再反解斜率，保证 f 关于 slope 单调且无抽样噪声
    U = rng.random(n_base)

    def sleep_at(slope, c):
        p = 1 / (1 + np.exp(-(c + slope * G)))
        return (U < p).astype(int)

    cut = 13 if n_items == 21 else 42.4
    tf = (lambda s: np.floor(s * 1.25)) if grid == 1 else (lambda s: s)   # 与 build 的计分一致

    # 先定位置参数（决定阳性率），再解斜率：分段离散化下，位置会改变相关
    shift = bisect(lambda s: np.mean(pure(draw(s)).sum(axis=1) >= cut)
                   - t['dep'], -2.0, 2.0)
    v0 = draw(shift)

    def r_with(b):
        return np.corrcoef(tf(pure(v0).sum(axis=1)),
                           sleep_at(b, c).astype(float))[0, 1]

    c = float(np.log(base_rate / (1 - base_rate)))
    slope = 0.55
    # 斜率决定相关、截距决定阳性率；两者交替校准两轮即可收敛
    for _ in range(3):
        slope = bisect(lambda b: r_with(b) - t['r'], 0.10, 4.50)
        c = bisect(lambda cc: sleep_at(slope, cc).mean() - base_rate, -6.0, 3.0)
    sleep = sleep_at(slope, c)

    return v0, sleep, a, shift, mu


def gen_2022(rng, scale, out_dir):
    t, f = CROSS[2022], FLOW[2022]
    n_match = scale_n(t['n'], scale)
    n_u, n_s = scale_n(f['upi_ok'], scale), scale_n(f['cri_ok'], scale)
    fu, fs = scale_n(f['upi_fresh'], scale), scale_n(f['cri_fresh'], scale)

    v, sleep, a_opt, shift, mu = cross_core(rng, 2022, 20, n_match, 1)
    letters = np.array(['A', 'B', 'C', 'D'])
    mirror = {'A': 'D', 'B': 'C', 'C': 'B', 'D': 'A'}

    def sds_letters(n):
        Gx = rng.normal(0, 1, n)
        out = {}
        for j in range(20):
            z = mu + shift + a_opt * Gx + np.sqrt(max(0.0, 1 - a_opt ** 2)) * rng.normal(0, 1, n)
            col = letters[discretize(z, t['cuts'], base=1) - 1]
            if (j + 1) in SDS_REVERSE:
                col = np.array([mirror[x] for x in col])
            out[f'Q{j+1}'] = col
        return pd.DataFrame(out)

    sds = pd.concat([
        pd.DataFrame({f'Q{j+1}': ([mirror[x] for x in letters[v[:, j] - 1]]
                                  if (j + 1) in SDS_REVERSE else letters[v[:, j] - 1])
                      for j in range(20)}),
        sds_letters(n_s - n_match)], ignore_index=True)

    upi = pd.DataFrame({f'Q{i}': rng.choice(['A', 'B', 'C', 'D'], n_u,
                                            p=[0.10, 0.72, 0.13, 0.05])
                        for i in range(1, 65)})
    upi.loc[:n_match - 1, 'Q16'] = np.where(sleep == 1, 'A', 'B')
    # 第 n_match 行是同年度重复作答：与第 0 行同受试编号、选项相同、时长更短，
    # 使「匹配 7854 条 → 去重 7853 条」这一级与真实库一致
    upi.loc[n_match, 'Q16'] = upi.loc[0, 'Q16']
    upi['Q16'] = upi['Q16'].fillna('B')

    # 被试编号从同一个池里切分，保证「仅 SDS 有的被试」不会撞上「仅 UPI 有的被试」
    pool = fake_id(rng, n_s + (n_u - n_match - 1), 'P', 9)
    ids_s = pool[:n_s]
    ids_u = list(ids_s[:n_match]) + [ids_s[0]] + list(pool[n_s:])

    def pad(items, n_total, n_fresh, n_ok, id_list, dmin, dmax,
            dup_at=None, short_max=70):
        n_short = max(0, n_fresh - n_ok)
        n_non = max(0, n_total - n_fresh)
        dur = np.empty(n_total, int)
        dur[:n_ok] = rng.integers(dmin, dmax, n_ok)
        if dup_at is not None:
            dur[dup_at] = max(5, int(dur[0]) - 1)
        dur[n_ok:n_fresh] = rng.integers(10, short_max, n_short)
        dur[n_fresh:] = rng.integers(dmin, dmax, n_non)
        out = pd.DataFrame({
            '序号': np.arange(1, n_total + 1),
            '受试编号': list(id_list) + [''] * (n_total - len(id_list)),
            '性别': np.where(rng.random(n_total) < 0.68, '女', '男'),
            '民族': '汉族',
            '学历': '大学本科',
            '测评时间': dates(rng, 2022, n_total),
            '测评时长（秒）': dur,
            '入学年份': 2022,
            '学院': rng.choice(COLLEGES, n_total),
        })
        out.loc[n_fresh:, '入学年份'] = rng.choice([2019, 2020, 2021], n_non)
        body = items.reindex(range(n_total))
        return pd.concat([out, body], axis=1)

    upi_df = pad(upi, scale_n(f['upi_raw'], scale), fu, n_u, ids_u, 90, 900,
                 dup_at=n_match, short_max=78)
    sds_df = pad(sds, scale_n(f['cri_raw'], scale), fs, n_s, ids_s, 30, 400,
                 short_max=24)

    for df, name, items in ((upi_df, 'upi_2022.xlsx', [f'Q{i}' for i in range(1, 65)]),
                            (sds_df, 'sds_2022.xlsx', [f'Q{i}' for i in range(1, 21)])):
        meta = ['序号', '受试编号', '性别', '民族', '学历', '测评时间', '测评时长（秒）',
                '入学年份', '学院']
        full = df[meta + items].copy()
        full.columns = meta + list(range(1, len(items) + 1))
        write_xlsx(full, os.path.join(out_dir, name), startrow=3,
                   preamble={(2, 0): '用户类型：本科生'})
    print(f'[2022] UPI {len(upi_df):,} 条 / SDS {len(sds_df):,} 条')


def gen_bdi_year(rng, year, scale, out_dir):
    t, f = CROSS[year], FLOW[year]
    n_match = scale_n(t['n'], scale)
    n_u, n_c = scale_n(f['upi_ok'], scale), scale_n(f['cri_ok'], scale)
    fu, fc = scale_n(f['upi_fresh'], scale), scale_n(f['cri_fresh'], scale)

    v, sleep, a_opt, shift, mu = cross_core(rng, year, 21, n_match, 0)
    letters = np.array(['A', 'B', 'C', 'D'])

    def bdi_letters(n):
        Gx = rng.normal(0, 1, n)
        out = {}
        for j in range(21):
            z = mu + shift + a_opt * Gx + np.sqrt(max(0.0, 1 - a_opt ** 2)) * rng.normal(0, 1, n)
            out[f'Q{j+1}'] = letters[discretize(z, t['cuts'], base=0)]
        return pd.DataFrame(out)

    cri = pd.concat([pd.DataFrame({f'Q{j+1}': letters[v[:, j]] for j in range(21)}),
                     bdi_letters(n_c - n_match)], ignore_index=True)
    for i in range(22, 97):
        cri[f'Q{i}'] = rng.choice(['A', 'B', 'C', 'D'], len(cri), p=[0.55, 0.30, 0.10, 0.05])

    upi = pd.DataFrame({f'Q{i}': rng.choice(['A', 'B', 'C', 'D'], n_u,
                                            p=[0.09, 0.74, 0.12, 0.05])
                        for i in range(1, 65)})
    upi.loc[:n_match - 1, 'Q16'] = np.where(sleep == 1, 'A', 'B')
    upi['Q16'] = upi['Q16'].fillna('B')

    pool = fake_id(rng, n_c + (n_u - n_match), 'P', 9)
    ids_c = pool[:n_c]
    ids_u = list(ids_c[:n_match]) + list(pool[n_c:])

    def pad(items, n_total, n_fresh, n_ok, id_list, label, dmin, dmax, short_max=70):
        n_short = max(0, n_fresh - n_ok)
        n_non = max(0, n_total - n_fresh)
        dur = np.empty(n_total, int)
        dur[:n_ok] = rng.integers(dmin, dmax, n_ok)
        dur[n_ok:n_fresh] = rng.integers(10, short_max, n_short)
        dur[n_fresh:] = rng.integers(dmin, dmax, n_non)
        out = pd.DataFrame({
            '序号': np.arange(1, n_total + 1),
            '受试编号': list(id_list) + [''] * (n_total - len(id_list)),
            '性别': np.where(rng.random(n_total) < 0.68, '女', '男'),
            '入学年份': year,
            '组织机构1': '某大学',
            '组织机构2': rng.choice(COLLEGES, n_total),
            '学历等级': '本科',
            '学生类型': '普通全日制',
            '答题开始时间': dates(rng, year, n_total),
            '答题结束时间': dates(rng, year, n_total),
            '答题时长': dur_text(dur),
            '测评计划': f'{year}级新生心理健康普查',
            '量表名称': label,
        })
        out.loc[n_fresh:, '入学年份'] = rng.choice([year - 1, year - 2], n_non)
        return pd.concat([out, items.reindex(range(n_total))], axis=1)

    upi_df = pad(upi, scale_n(f['upi_raw'], scale), fu, n_u, ids_u,
                 '大学生心理健康调查表(UPI)', 150, 1200, short_max=78)
    cri_df = pad(cri, scale_n(f['cri_raw'], scale), fc, n_c, ids_c,
                 '危机干预量表', 150, 1500, short_max=110)

    write_xlsx(upi_df, os.path.join(out_dir, f'upi_{year}.xlsx'))
    write_xlsx(cri_df, os.path.join(out_dir, f'cri_{year}.xlsx'))
    print(f'[{year}] UPI {len(upi_df):,} 条 / 危机量表 {len(cri_df):,} 条')


# =====================================================================
# 五、入口
# =====================================================================
def main():
    global OUT_DIR
    ap = argparse.ArgumentParser(description='生成 OSF 复现包用的模拟数据')
    ap.add_argument('--scale', type=float, default=1.0, help='记录量缩放，1.0 复现表 0')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--out', default=OUT_DIR)
    args = ap.parse_args()

    OUT_DIR = os.path.abspath(args.out)
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print(f'生成模拟数据 → {OUT_DIR}（scale={args.scale}, seed={args.seed}）')
    gen_scl(rng, args.scale, OUT_DIR)
    gen_2022(rng, args.scale, OUT_DIR)
    for y in (2024, 2025, 2026):
        gen_bdi_year(rng, y, args.scale, OUT_DIR)
    print('完成。')


if __name__ == '__main__':
    main()
