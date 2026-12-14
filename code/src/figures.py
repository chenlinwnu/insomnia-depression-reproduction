# -*- coding: utf-8 -*-
"""图 1–6：投稿规格（无图内标题、600 dpi、图内脚注标数据来源）。"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.metrics import roc_curve, roc_auc_score
import statsmodels.api as sm
from .config import CACHE, TAB, FIG
from .ml import LABELS

# 华文宋体（STSong）：衬线宋体观感，且西文为比例宽度。
# 不用 SimSun 是因为它把半角逗号、句点排成整字宽，会出现「0. 094」「6, 604」的假空隙。
rcParams['font.sans-serif'] = ['STSong', 'SimSun']
rcParams['font.serif'] = ['Times New Roman']
rcParams['axes.unicode_minus'] = False
rcParams['mathtext.fontset'] = 'stix'
rcParams['savefig.dpi'] = 600
rcParams['axes.linewidth'] = 0.8
rcParams['font.size'] = 9
rcParams['axes.labelsize'] = 9.5
rcParams['xtick.labelsize'] = 8.5
rcParams['ytick.labelsize'] = 8.5
rcParams['legend.fontsize'] = 8
rcParams['xtick.direction'] = 'out'
rcParams['ytick.direction'] = 'out'
rcParams['xtick.major.width'] = 0.8
rcParams['ytick.major.width'] = 0.8

BLUE = '#2E5C8A'
LBLUE = '#9DBBD8'
LLBLUE = '#D6E0EC'
GRAY = '#7F7F7F'
LGRAY = '#BFBFBF'
RED = '#A23B2A'

NOTE_FS = 6.6


def style_axis(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3, width=0.8)


def canvas(w, h, left=0.15, right=0.97, top=0.95, bottom=0.34):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    return fig, ax


def footnote(fig, text, y=0.015, x=0.015):
    fig.text(x, y, text, fontsize=NOTE_FS, ha='left', va='bottom', color='#1A1A1A',
             linespacing=1.5)


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=600, facecolor='white')
    plt.close(fig)
    print('saved', p)


# =====================================================================
def fig1():
    hier = pd.read_excel(os.path.join(TAB, '表2_分层回归.xlsx'))
    years = [2020, 2021, 2023]
    g = lambda y, m, c: hier[(hier['年度'] == y) & (hier['模型'] == m)][c].iloc[0]
    d1 = [g(y, 'M1 控制变量', 'dR2') for y in years]
    d2 = [g(y, 'M2 +失眠指数', 'dR2') for y in years]
    d3 = [g(y, 'M3 +焦虑因子', 'dR2') for y in years]
    tot = [g(y, 'M3 +焦虑因子', 'R2') for y in years]

    fig, ax = plt.subplots(figsize=(4.5, 3.9))
    fig.subplots_adjust(left=0.155, right=0.975, top=0.86, bottom=0.30)
    x = np.arange(len(years))
    w = 0.48
    ax.bar(x, d1, w, color=LLBLUE, edgecolor='white', linewidth=0.9, label=r'$\mathit{M1}$ 控制变量')
    ax.bar(x, d2, w, bottom=d1, color=LBLUE, edgecolor='white', linewidth=0.9, label=r'$\mathit{M2}$ 增加失眠指数')
    ax.bar(x, d3, w, bottom=np.array(d1) + np.array(d2), color=BLUE,
           edgecolor='white', linewidth=0.9, label=r'$\mathit{M3}$ 增加焦虑因子')
    for i, y in enumerate(years):
        ax.text(x[i], d1[i] / 2, f'{d1[i]:.3f}', ha='center', va='center', fontsize=7.2, color='#333333')
        ax.text(x[i], d1[i] + d2[i] / 2, f'{d2[i]:.3f}', ha='center', va='center', fontsize=7.6, color='white')
        ax.text(x[i], d1[i] + d2[i] + d3[i] / 2, f'{d3[i]:.3f}', ha='center', va='center',
                fontsize=7.6, color='white')
        ax.text(x[i], tot[i] + 0.02, f'$R^2$={tot[i]:.3f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{y}\n($n$={int(g(y, "M1 控制变量", "n")):,})' for y in years], fontsize=8.2)
    ax.set_xlabel('调查年度', labelpad=9)
    ax.set_ylabel('抑郁症状方差解释率 $\\Delta R^2$')
    ax.set_ylim(0, 0.92)
    ax.set_xlim(-0.55, len(years) - 0.45)
    ax.set_yticks(np.arange(0, 0.81, 0.1))
    style_axis(ax)
    ax.legend(loc='upper left', frameon=False, ncol=3, bbox_to_anchor=(-0.02, 1.06),
              handlelength=1.2, columnspacing=1.0, handletextpad=0.5)
    footnote(fig,
             '注：因变量为 SCL-90 纯净抑郁因子均分（剔除第 14、30 题）。各层 $\\Delta R^2$ 均 $p<.001$；\n'
             '$\\mathit{M3}$ 为最终模型。数据来源：某高校 2020—2023 年新生心理健康普查（SCL-90）。', y=0.012)
    save(fig, '图1_方差分解.png')


# =====================================================================
def fig2():
    cv = pd.read_parquet(os.path.join(CACHE, 'crossval.parquet'))
    cv['年度'] = cv['年度'].astype(str)
    meta = pd.read_excel(os.path.join(TAB, '表5_跨量表验证.xlsx'),
                         sheet_name='表5d_随机效应合并')
    i2_same = float(meta.loc[0, 'I²%'])
    i2_cross = float(meta.loc[1, 'I²%'])
    # DL 法在 Q < df 时 I² 的原始估计为负，按惯例截尾为 0：不得写成 0.0%（会读作精确测得的零）
    i2_same_s = '0（截尾）' if i2_same <= 0 else f'{i2_same:.1f}%'

    rows = []
    for lab in ['2020', '2021', '2023']:
        r = cv[(cv['年度'] == lab) & (cv['设计'] == 'SCL-90')].iloc[0]
        rows.append((f'{lab}  SCL-90（同源，未控焦虑）', r, BLUE, False))
        r = cv[(cv['年度'] == lab) & (cv['设计'] == 'SCL-90+焦虑')].iloc[0]
        rows.append((f'{lab}  SCL-90（同源，控制焦虑）', r, GRAY, False))
    r = cv[cv['设计'] == 'UPI→SDS'].iloc[0]
    rows.append(('2022  UPI → SDS（跨源）', r, RED, False))
    for lab in ['2024', '2025', '2026']:
        r = cv[(cv['设计'] == 'UPI→BDI') & (cv['年度'] == lab)].iloc[0]
        rows.append((f'{lab}  UPI → BDI（跨源）', r, RED, False))
    r = cv[cv['年度'] == '2024-2026'].iloc[0]
    rows.append(('2024—2026  UPI → BDI（合并估计）', r, RED, True))

    fig, ax = plt.subplots(figsize=(5.6, 4.7))
    fig.subplots_adjust(left=0.345, right=0.905, top=0.93, bottom=0.30)
    ys = np.arange(len(rows))[::-1]
    for yy, (lab, r, c, merged) in zip(ys, rows):
        b, lo, hi = r['β'], r['95%CI 下限'], r['95%CI 上限']
        ax.plot([lo, hi], [yy, yy], color=c, lw=1.5,
                ls=(0, (2.2, 1.4)) if merged else '-', solid_capstyle='round')
        ax.plot(b, yy, 'o', color=('white' if merged else c), ms=4.2,
                mec=c, mew=0.9, zorder=3)
        ax.text(hi + 0.008, yy, f'{b:.3f}', va='center', ha='left',
                fontsize=7.2, color='#333333')
    ax.axvline(0, color='#999999', lw=0.7, ls=':')
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax.set_xlabel('失眠 $\\rightarrow$ 抑郁的标准化回归系数 $\\beta$（95% $CI$）')
    ax.set_xlim(-0.03, 0.65)
    ax.set_ylim(-0.85, len(rows) - 0.15)
    tr = ax.get_yaxis_transform()
    ax.text(1.015, 7.5, '同源（SCL-90 → SCL-90）', fontsize=7.4, ha='center', va='center',
            rotation=270, color=BLUE, transform=tr)
    ax.text(1.015, 2.0, '跨源（UPI → SDS / BDI）', fontsize=7.4, ha='center', va='center',
            rotation=270, color=RED, transform=tr)
    cmp = pd.read_excel(os.path.join(TAB, '表5_跨量表验证.xlsx'),
                        sheet_name='表5c_同源与跨源对比')
    b_same, n_same = float(cmp.loc[0, '加权 β']), int(cmp.loc[0, 'n'])
    b_cross, n_cross = float(cmp.loc[1, '加权 β']), int(cmp.loc[1, 'n'])
    shrink = float(cmp.loc[1, '收缩%'])
    n_s = [int(v) for v in cv[cv['设计'] == 'SCL-90'].sort_values('年度')['n']]
    n_c = [int(v) for v in cv[cv['设计'].isin(['UPI→SDS', 'UPI→BDI'])
                              & (cv['年度'] != '2024-2026')].sort_values('年度')['n']]
    fmt_n = lambda xs: ' / '.join(f'{v:,}' for v in xs)   # noqa: E731

    style_axis(ax)
    footnote(fig,
             '注：系数为标准化回归系数（控制性别与作答时长），误差线为 95% $CI$。跨源模型的抑郁结局已剔除\n'
             f'量表中的睡眠条目（SDS 第 4 题、BDI 第 16 题）。按独立批次加权：同源 $\\beta$={b_same:.3f}（$N$={n_same:,}）、\n'
             f'跨源 $\\beta$={b_cross:.3f}（$N$={n_cross:,}），差异 {shrink:.2f}%；空心标记为合并估计，不参与加权。\n'
             f'随机效应合并的 $I^2$：同源 {i2_same_s}、跨源 {i2_cross:.1f}%。同源各年 $n$ = {fmt_n(n_s)}；\n'
             f'跨源各年 $n$ = {fmt_n(n_c)}。数据来源：某高校 2020—2026 年新生心理健康普查。',
             y=0.006)
    save(fig, '图2_跨量表系数森林图.png')


# =====================================================================
def fig3():
    dose = pd.read_excel(os.path.join(TAB, '表3_剂量反应.xlsx'), sheet_name='表3a_分级阳性率')
    trend = pd.read_excel(os.path.join(TAB, '表3_剂量反应.xlsx'), sheet_name='表3b_趋势检验')
    order = ['无症状', '轻度', '中度', '重度']
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    fig.subplots_adjust(left=0.145, right=0.975, top=0.945, bottom=0.345)
    x = np.arange(4)
    styles = [(BLUE, 'o', '-'), (LBLUE, 's', '--'), (GRAY, '^', '-.')]
    vals = {}
    for (c, m, ls), y in zip(styles, [2020, 2021, 2023]):
        d = dose[dose['年度'] == y].set_index('失眠等级').reindex(order)
        v = d['阳性率%'].values
        vals[y] = v
        lo = v - d['95%CI 下限'].values
        hi = d['95%CI 上限'].values - v
        ax.errorbar(x, v, yerr=[lo, hi], color=c, marker=m, ls=ls, lw=1.5,
                    ms=4.6, capsize=2.8, elinewidth=0.9, label=f'{y} 年（$n$ = {int(d["n"].sum()):,}）')
    place = [((-23, -1), 'right'), ((23, -1), 'left'), ((0, 14), 'center')]
    for xi in range(1, 4):
        trio = sorted([(vals[y][xi], i) for i, y in enumerate([2020, 2021, 2023])])
        for rank, (vi, si) in enumerate(trio):
            xy, ha = place[rank]
            ax.annotate(f'{vi:.3f}', (x[xi], vi), textcoords='offset points',
                        xytext=xy, ha=ha, va='center', fontsize=6.6,
                        color=styles[si][0], zorder=6,
                        bbox=dict(facecolor='white', edgecolor='none', pad=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels(['无症状\n（指数 = 0）', '轻度\n（0, 1）', '中度\n[1, 2）', '重度\n（≥ 2）'], fontsize=8)
    ax.set_xlabel('失眠症状等级')
    ax.set_ylabel('抑郁阳性检出率（%）')
    ax.set_ylim(0, 74)
    ax.set_xlim(-0.45, 3.62)
    ax.yaxis.grid(True, color='#EDEDED', lw=0.6)
    ax.set_axisbelow(True)
    style_axis(ax)
    ax.legend(frameon=False, loc='upper left', handlelength=2.0)
    z = [f'{v:.3f}' for v in trend['Cochran-Armitage Z'].tolist()]
    v0 = [vals[y][0] for y in (2020, 2021, 2023)]
    footnote(fig,
             f'注：误差线为 Wilson 95% 置信区间；无症状组三年阳性率分别为\n'
             f'{v0[0]:.3f}%、{v0[1]:.3f}%、{v0[2]:.3f}%。三年 Cochran-Armitage 趋势检验均 $p<.001$\n'
             f'（$Z$ = {z[0]}、{z[1]}、{z[2]}）。数据来源：某高校 2020—2023 年新生\n'
             f'心理健康普查（SCL-90）。',
             y=0.008)
    save(fig, '图3_剂量反应.png')


# =====================================================================
def fig4():
    scl = pd.read_parquet(os.path.join(CACHE, 'scl.parquet'))
    d = scl[scl['year'] == 2023].dropna(subset=['dep_pos', 'anx', 'sleep_idx'])
    y = d['dep_pos'].values
    X1 = sm.add_constant(np.column_stack([d['sex'], d['dur_log'], d['anx']]))
    X2 = sm.add_constant(np.column_stack([d['sex'], d['dur_log'], d['anx'], d['sleep_idx']]))
    p1 = sm.Logit(y, X1).fit(disp=0).predict(X1)
    p2 = sm.Logit(y, X2).fit(disp=0).predict(X2)
    f1, t1, _ = roc_curve(y, p1)
    f2, t2, _ = roc_curve(y, p2)
    a1, a2 = roc_auc_score(y, p1), roc_auc_score(y, p2)

    fig, ax = plt.subplots(figsize=(4.1, 4.1))
    fig.subplots_adjust(left=0.145, right=0.975, top=0.945, bottom=0.285)
    ax.plot([0, 1], [0, 1], color=LGRAY, lw=0.8, ls='--')
    ax.plot(f1, t1, color=GRAY, lw=1.6, label=f'焦虑 + 控制变量   $AUC$ = {a1:.3f}')
    ax.plot(f2, t2, color=BLUE, lw=1.6, label=f'再加失眠指数   $AUC$ = {a2:.3f}')
    ax.set_xlabel('1 - 特异度')
    ax.set_ylabel('敏感度')
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect('equal')
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    style_axis(ax)
    ax.legend(loc='lower right', frameon=False, handlelength=1.8, borderaxespad=0.2)
    footnote(fig, '注：$\\Delta AUC$ = 0.001，DeLong $p$ = .021。2023 年新生 $n$ = 7,490，抑郁阳性 944 人（12.600%）。\n'
                  '数据来源：某高校 2023 年新生心理健康普查（SCL-90）。', y=0.012)
    save(fig, '图A_logisticROC_未入正文.png')


# =====================================================================
def fig5():
    sv = np.load(os.path.join(CACHE, 'shap_values.npy'))
    X = pd.read_parquet(os.path.join(CACHE, 'shap_X.parquet'))
    cols = list(X.columns)
    mabs = np.abs(sv).mean(axis=0)
    order = np.argsort(mabs)
    rng = np.random.default_rng(7)
    cmap = plt.get_cmap('coolwarm')

    fig, ax = plt.subplots(figsize=(5.0, 3.9))
    fig.subplots_adjust(left=0.235, right=0.905, top=0.96, bottom=0.29)
    for row, j in enumerate(order):
        v = sv[:, j]
        fv = X.iloc[:, j].values.astype(float)
        r_ = (fv - fv.min()) / (fv.max() - fv.min() + 1e-9)
        jit = rng.normal(0, 0.085, len(v))
        ax.scatter(v, np.full(len(v), row) + jit, c=r_, cmap=cmap, s=2.0,
                   alpha=0.5, linewidths=0, vmin=0, vmax=1, rasterized=True)
    ax.axvline(0, color='#888888', lw=0.7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABELS.get(cols[j], cols[j]) for j in order], fontsize=8.5)
    ax.set_xlabel('SHAP 值（对抑郁风险的边际贡献，对数几率）')
    ax.set_ylim(-0.7, len(order) - 0.3)
    style_axis(ax)
    sm_ = plt.cm.ScalarMappable(cmap=cmap)
    sm_.set_array([0, 1])
    cb = fig.colorbar(sm_, ax=ax, fraction=0.04, pad=0.025, ticks=[0, 1])
    cb.ax.set_yticklabels(['低', '高'], fontsize=7.2)
    cb.set_label('条目得分', fontsize=7.6)
    cb.outline.set_linewidth(0.6)
    footnote(fig, '注：XGBoost 模型，训练集为 2020—2021 年（$n$ = 11,902），SHAP 值在测试集 2023 年（$n$ = 7,490）上计算；\n'
                  '条目按平均绝对 SHAP 值自下而上递增排列。', y=0.012)
    save(fig, '图4_SHAP蜂群图.png')


# =====================================================================
def fig5b():
    """各层级模型在时间外部验证集上的 AUC（95% CI）。"""
    import re as _re
    d = pd.read_excel(os.path.join(TAB, '表6_机器学习模型性能.xlsx'),
                      sheet_name='表6a_模型性能')
    short = {
        'M0 仅性别': 'M0  仅性别',
        'M1 睡眠三题+性别': 'M1  睡眠三题',
        'M5 行为清单（睡眠3+食欲2+精力1+性别）': 'M5  行为清单',
        'M2 焦虑十题+性别': 'M2  焦虑十题',
        'M3 焦虑+睡眠+性别': 'M3  焦虑+睡眠',
        'M4 全条目（77题+性别，参照）': 'M4  全条目',
    }
    d['lab'] = d['模型'].map(short)
    assert d['lab'].notna().all(), '模型标签未完全映射'
    d = d.sort_values('特征数').reset_index(drop=True)
    ci = d['95%CI'].str.extract(r'\[([\d.]+),\s*([\d.]+)\]').astype(float)

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    fig.subplots_adjust(left=0.275, right=0.925, top=0.965, bottom=0.335)
    ys = np.arange(len(d))
    for i, r in d.iterrows():
        lo, hi = ci.loc[i, 0], ci.loc[i, 1]
        ax.plot([lo, hi], [ys[i], ys[i]], color=LBLUE, lw=2.2, solid_capstyle='round', zorder=2)
        ax.plot(r['AUC(测试)'], ys[i], 'o', color=BLUE, ms=4.6, zorder=3)
        ax.text(hi + 0.008, ys[i], f'{r["AUC(测试)"]:.3f}', va='center', ha='left',
                fontsize=7.4, color='#333333')
    ax.axvline(0.5, color='#999999', lw=0.7, ls=':')
    ax.text(0.504, -0.62, '随机水平', ha='left', va='center', fontsize=6.6, color='#777777')
    ax.set_yticks(ys)
    ax.set_yticklabels([f'{l}（{int(n)} 项）' for l, n in zip(d['lab'], d['特征数'])], fontsize=8)
    ax.set_xlabel('测试集 $AUC$（95% $CI$）')
    ax.set_xlim(0.44, 1.045)
    ax.set_ylim(-0.85, len(d) - 0.25)
    ax.set_xticks(np.arange(0.5, 1.01, 0.1))
    style_axis(ax)
    footnote(fig,
             '注：误差线为 Bootstrap（500 次）95% $CI$，虚线为随机水平（$AUC$ = 0.500）。训练集为 2020—2021 年\n'
             '新生（$n$ = 11,902），测试集为 2023 年新生（$n$ = 7,490，抑郁阳性 944 人，12.600%）。$\\mathit{M4}$ 为全\n'
             '条目参照模型，其预测变量含与抑郁语义近似的条目，不构成可用工具。数据来源：某高校 2020—2023 年\n'
             '新生心理健康普查（SCL-90）。',
             y=0.008)
    save(fig, '图5_各层级AUC.png')


# =====================================================================
def fig6():
    dca = pd.read_parquet(os.path.join(CACHE, 'dca.parquet'))
    show = [('M5 行为清单（睡眠3+食欲2+精力1+性别）', '行为清单（6 条 + 性别）', BLUE, '-', 1.7),
            ('M2 焦虑十题+性别', '焦虑十题 + 性别', GRAY, '--', 1.3),
            ('M1 睡眠三题+性别', '睡眠三题 + 性别', LBLUE, '-', 1.4),
            ('全部筛查', '全部筛查', RED, ':', 1.2),
            ('不筛查', '不筛查', '#666666', '-', 0.9)]
    fig, ax = plt.subplots(figsize=(4.7, 3.9))
    fig.subplots_adjust(left=0.145, right=0.975, top=0.955, bottom=0.295)
    ax.axvspan(0.10, 0.30, color='#F2F2F2', zorder=0, lw=0)
    for key, lab, c, ls, lw in show:
        d = dca[dca['策略'] == key]
        ax.plot(d['阈概率'], d['净收益'], color=c, ls=ls, lw=lw, label=lab)
    ax.axhline(0, color='#BBBBBB', lw=0.6)
    ax.text(0.20, 0.004, '常用阈值区间', ha='center', fontsize=6.8, color='#777777')
    ax.set_xlim(0.01, 0.50)
    ax.set_ylim(-0.035, 0.135)
    ax.set_xticks(np.arange(0.1, 0.51, 0.1))
    ax.set_xlabel('阈概率 $p_t$')
    ax.set_ylabel('净收益')
    style_axis(ax)
    ax.legend(frameon=False, loc='upper right', fontsize=7.2, handlelength=1.9,
              borderaxespad=0.3, labelspacing=0.35)
    footnote(fig, '注：净收益 = 真阳性率 - 假阳性率 × $p_t/(1-p_t)$。测试集为 2023 年新生\n'
                  '（$n$ = 7,490，阳性率 12.600%）；模型阈值取验证集约登指数最优点。', y=0.012)
    save(fig, '图6_决策曲线.png')


def main():
    fig1(); fig2(); fig3(); fig4(); fig5(); fig5b(); fig6()


if __name__ == '__main__':
    main()
