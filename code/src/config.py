# -*- coding: utf-8 -*-
"""
7-冯乐的扩展研究二：失眠的抑郁信号 —— 跨量表验证与机器学习提取
全局口径配置。任何分析脚本不得自行硬编码条目、阈值、路径。

OSF 公开版：全部路径改为相对本发布包，整体移动目录不影响运行。

设计要点：
  1) 五套测量体系并列：同源 3 套（SCL-90 2020/2021/2023）、跨源 2 套（UPI→SDS 2022、UPI→BDI 2024-2026）
  2) 统一"剔除睡眠条目"的结局计分：SDS 第4题、BDI 第16题、SCL 无（睡眠条目属 F10 附加因子）
  3) 机器学习特征集显式排除 13 条抑郁因子条目，杜绝结局泄漏
  4) 时间外部验证：2020+2021 训练 → 2023 测试
"""
import os
from pathlib import Path

# ---------------- 路径（相对本包，勿写绝对路径） ----------------
# config.py 位于 code/src/，向上两级即发布包根目录
PKG = Path(__file__).resolve().parents[2]
DATA = PKG / 'data_synthetic' / 'raw'
OUT = str(PKG / 'output')
TAB = os.path.join(OUT, 'tables')
FIG = os.path.join(OUT, 'figures')
CACHE = os.path.join(OUT, '_cache')

# ---------------- 数据：全部为模拟数据，不含任何真实个体记录 ----------------
# 字段结构与原始库一致，使 build.py 的清洗逻辑可原样运行；详见 docs/DATA_DICTIONARY.md
RAW = {
    # 同源：SCL-90（2020/2021/2023 新生）
    'scl': str(DATA / 'scl90.xlsx'),
    # 跨源一：2022 新生 UPI + SDS
    'upi22': str(DATA / 'upi_2022.xlsx'),
    'sds22': str(DATA / 'sds_2022.xlsx'),
    # 跨源二：2024-2026 UPI + 危机干预量表（含 BDI-II 1-21 题）
    'upi24': str(DATA / 'upi_2024.xlsx'),
    'cri24': str(DATA / 'cri_2024.xlsx'),
    'upi25': str(DATA / 'upi_2025.xlsx'),
    'cri25': str(DATA / 'cri_2025.xlsx'),
    'upi26': str(DATA / 'upi_2026.xlsx'),
    'cri26': str(DATA / 'cri_2026.xlsx'),
}

# ---------------- SCL-90 ----------------
SCL_N_ITEM = 90
SCL_FACTORS = {
    'F1_躯体化': [1, 4, 12, 27, 40, 42, 48, 49, 52, 53, 56, 58],
    'F2_强迫': [3, 9, 10, 28, 38, 45, 46, 51, 55, 65],
    'F3_人际敏感': [6, 21, 34, 36, 37, 41, 61, 69, 73],
    'F4_抑郁': [5, 14, 15, 20, 22, 26, 29, 30, 31, 32, 54, 71, 79],
    'F5_焦虑': [2, 17, 23, 33, 39, 57, 72, 78, 80, 86],
    'F6_敌对': [11, 24, 63, 67, 74, 81],
    'F7_恐怖': [13, 25, 47, 50, 70, 75, 82],
    'F8_偏执': [8, 18, 43, 68, 76, 83],
    'F9_精神病性': [7, 16, 35, 62, 77, 84, 85, 87, 88, 90],
    'F10_附加': [19, 44, 59, 60, 64, 66, 89],
}
SCL_DEP13 = SCL_FACTORS['F4_抑郁']
SCL_ANX10 = SCL_FACTORS['F5_焦虑']
SCL_SLEEP3 = [44, 64, 66]
SCL_SLEEP_LABEL = {44: '入睡困难', 64: '醒得太早', 66: '睡得不稳不深'}
# "纯净"抑郁因子：剔除与睡眠/焦虑语义邻近的条目（14 精力下降、30 感到苦闷）
SCL_DEP_PURE = [i for i in SCL_DEP13 if i not in (14, 30)]
SCL_DEP_PURE_DROP = {14: '精力下降（与睡眠/疲劳语义邻近）', 30: '感到苦闷（与焦虑语义邻近）'}
# 机器学习特征池：90 题剔除 13 条抑郁因子条目，杜绝结局泄漏
SCL_FEATURES = [i for i in range(1, 91) if i not in SCL_DEP13]

SCL_RAW_MAX = 4          # 本库实测 0-4，非文献 1-5
SCL_DEP_CUT = 1.0        # 因子均分 >=1 即"轻及以上"
SCL_SLEEP_CUT = 1.0

# ---------------- UPI ----------------
UPI_N_ITEM = 64
UPI_LIE = [5, 20, 35, 50]
UPI_SLEEP_Q = 16         # "常常失眠"，A=是=1
UPI_SUICIDE_Q = 25       # "想轻生"
UPI_TOTAL_CORE = [q for q in range(1, 61) if q not in UPI_LIE]   # 56 题

# ---------------- SDS（Zung） ----------------
SDS_N_ITEM = 20
SDS_REVERSE = [2, 5, 6, 11, 12, 14, 16, 17, 18, 20]
SDS_SLEEP_Q = 4          # "我夜间睡眠不好"——结局计分必须剔除
SDS_CUT_STD = 53

# ---------------- BDI-II（危机干预量表 Q1-Q21） ----------------
BDI_ITEMS = list(range(1, 22))
BDI_SLEEP_Q = 16         # 睡眠改变——结局计分必须剔除
BDI_PURE = [q for q in BDI_ITEMS if q != BDI_SLEEP_Q]   # 20 题，0-60
BDI_CUT_TOTAL = 14       # 原 21 题口径：>=14 轻度及以上
BDI_CUT_PURE = 13        # 剔除睡眠题后按比例下调整（14*20/21≈13.3）

# 选项编码
LETTER_ABCD = {'A': 1, 'B': 2, 'C': 3, 'D': 4}
BDI_MAP = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
UPI_MAP = {'A': 1, 'B': 0, 'C': 0, 'D': 0}

# ---------------- 样本与清洗 ----------------
MIN_SEC_PER_ITEM = 1.3   # 平均每题作答时长下限（秒），统一口径
FRESHMAN_ONLY = True
WAVES = {
    'SCL2020': 2020, 'SCL2021': 2021, 'SCL2023': 2023,
}
EXCLUDE_YMS = ('2020-05', '2020-06')   # 2020 补测，与冯乐口径一致

# ---------------- 跨体系合并口径（回应审稿意见 2）----------------
# 加权合并只能纳入相互独立的观测单元。2024—2026 的“合并行”本身已包含
# 2024、2025、2026 三个年度，若再与三个年度行一并加权，三年样本被重复
# 计入一次，会把跨源加权 β 抬到 0.328、收缩率压到 30.9%（原稿错误口径）。
# 正确口径：同源 3 个年度、跨源 4 个年度，合计 7 个独立批次。
SAME_SOURCE_COHORTS = (2020, 2021, 2023)            # SCL-90，三套独立批次
CROSS_SOURCE_COHORTS = (2022, 2024, 2025, 2026)     # UPI→SDS(2022)、UPI→BDI(2024—2026)
POOLED_YEAR_LABEL = '2024-2026'                      # 合并估计行：仅报告，禁止进入加权

# ---------------- 机器学习 ----------------
SEED = 20261201
TEST_YEAR = 2023
TRAIN_YEARS = (2020, 2021)

for _p in (OUT, TAB, FIG, CACHE):
    os.makedirs(_p, exist_ok=True)
