# 失眠的抑郁信号：跨量表验证与机器学习提取

**复现包（代码 + 脱敏模拟数据）**
Insomnia as a Depression Signal: Cross-Instrument Validation and Machine-Learning Extraction — Reproduction Package

---

## 1. 这个包里有什么

本仓库是上述论文的完整复现材料，包含两部分：

| 目录 | 内容 |
|---|---|
| `code/` | 全部分析代码（Python），从原始表到论文表 1–表 10、图 1–图 6 |
| `data_synthetic/raw/` | **脱敏模拟数据** 9 个 Excel 文件，条目字段、选项编码与作答时长格式与原始普查导出一致；**标识字段（学号、帐号、用户 ID、测评记录号）一律不生成**，全部记录只保留一列随机 `受试编号` |

**重要：`data_synthetic/raw/` 中没有任何真实个体的作答记录。** 每一行都是按论文报告的边际分布与相关结构程序化生成的独立抽样，与真实被试不存在任何对应关系。原始数据受伦理审批与被试知情同意的限制，不能公开；本包用「同结构 + 同统计特征」的模拟数据替代，使分析代码可以**原样运行并复现论文的方向、量级与显著性**。

> 用模拟数据跑出的具体小数不会与论文逐位相同（例如同源 r 可能在 .50–.53 之间，而论文为 .516/.528/.509）。这与模拟数据的性质有关，不是代码错误。详见 `docs/DATA_DICTIONARY.md` 第 1 节。

---

## 2. 快速开始

```bash
# 环境：Python 3.8+（开发环境为 3.8.10）
pip install -r requirements.txt

# 一步运行全部（清洗 → 统计 → 跨量表验证 → 机器学习 → 图）
cd code
python -m src.run_all
```

全量模拟数据（约 17 万行）跑完约需 3–4 分钟，产出：

- `output/tables/` — 14 个 Excel（表 0–表 10，含表 1a/1b、表 4b、表 7a/7b/7c 等分表）
- `output/figures/` — 6 张 600 dpi PNG（图 1–图 6）
- `output/_cache/` — 中间 parquet 缓存，可单独复算某一步

### 只想快速验证代码能跑

```bash
cd code
python simulate_data.py --scale 0.1     # 十分之一规模，约 30 秒
python -m src.run_all                   # 约 40 秒
```

`--scale` 只改变人数，不改变各清洗步骤的剔除比例与统计结构。

### 重新生成模拟数据

```bash
cd code
python simulate_data.py                 # 默认 scale=1.0，复现表 0 的逐级人数
python simulate_data.py --seed 123      # 换一个随机样本
```

随机种子固定为 `20261201`，同种子同规模可得到逐字节一致的文件。

---

## 3. 代码结构

```
code/
├── simulate_data.py          # 生成脱敏模拟数据（9 个 xlsx）
└── src/
    ├── config.py             # 全局口径：条目、阈值、路径。任何脚本不得自行硬编码
    ├── build.py              # 数据清洗与派生变量构造（表 0 的流失链即在此实现）
    ├── analysis.py           # 描述统计、分层回归、剂量反应、ROC/DeLong、性别分层
    ├── crossval.py           # 跨量表验证（UPI→SDS、UPI→BDI），含跨源系数收缩估计
    ├── ml.py                 # 机器学习：XGBoost + SHAP + 校准曲线 + 决策曲线（DCA）
    ├── figures.py            # 图 1–图 6 绘制
    ├── supp.py               # 补充分析（Harman 单因子检验、敏感性分析等）
    └── run_all.py            # 一键入口，按依赖顺序调用上述模块
```

**口径集中原则**：所有条目编号、阈值、变量定义都写在 `config.py`，其余模块只引用、不重定义。修改口径只需改一处，全流程同步生效。

### 关键口径（与论文一致）

| 项目 | 定义 |
|---|---|
| 抑郁结局（同源） | SCL-90 抑郁因子 13 条，**剔除 Q14、Q30**（与睡眠条目语义重叠）后均分 ≥ 1 |
| 抑郁结局（跨源） | SDS 剔除第 4 题后标准分 ≥ 53；BDI-II 剔除第 16 题后总分 ≥ 13 |
| 失眠指数 | SCL-90 Q44（入睡困难）、Q64（睡得不稳不深）、Q66（醒得太早）均分 ≥ 1 |
| 失眠条目（跨源） | UPI 第 16 题「常常失眠」，选 A 记 1 |
| 机器学习特征 | 显式排除 13 条抑郁因子条目，杜绝结局泄漏 |
| 时间外部验证 | 2020 + 2021 训练 → 2023 测试 |

---

## 4. 论文产物对应表

| 论文位置 | 代码 | 产物 |
|---|---|---|
| 表 0 样本流失 | `build.py` 的 `FLOW` 记录 | `表0_样本流失与清洗记录.xlsx` |
| 表 1a/1b 描述与相关 | `analysis.py` | `表1_描述统计与相关.xlsx` |
| 表 2 分层回归 | `analysis.py` | `表2_分层回归.xlsx` |
| 表 3 剂量反应 | `analysis.py` | `表3_剂量反应.xlsx` |
| 表 4 / 4b ROC 与性别分层 | `analysis.py`（DeLong 检验） | `表4_ROC比较.xlsx`、`表4b_性别分层.xlsx` |
| 表 5 跨量表验证 | `crossval.py` | `表5_跨量表验证.xlsx` |
| 表 6 机器学习性能 | `ml.py` | `表6_机器学习模型性能.xlsx` |
| 表 7a/7b/7c SHAP 排序 | `ml.py` | `表7a/7b/7c_SHAP_*.xlsx` |
| 表 8/9 校准与决策曲线 | `ml.py` | `表8_校准曲线数据.xlsx`、`表9_决策曲线数据.xlsx` |
| 表 10 补充分析 | `supp.py` | `表10_补充分析.xlsx` |
| 图 1–图 6 | `figures.py` | `output/figures/*.png`（600 dpi） |

---

## 5. 数据可得性与伦理

- **原始数据不公开**。普查数据含姓名、学号、手机号等直接标识信息，且被试知情同意范围限于校内心理健康服务与经审批的研究使用。
- **本包中的数据为模拟数据**，由 `code/simulate_data.py` 生成，不含任何真实个体信息；已刻意剔除姓名、手机号、身份证号、出生日期、家庭住址、真实校名与院系名（统一写为「某大学」「文学院」等泛称）。
- **不含学号、登录帐号与用户 ID**。所有记录只保留一列随机生成的 `受试编号`（`P` + 9 位大写十六进制，如 `PC18B504AA`），仅用于去重与两份量表之间的匹配，无法回溯到任何个人。该编号不带年份前缀、非纯数字，不会与真实学号在形态上混淆（V1 初版曾用 `2024xxxxxx` 式编号，已按数据银行审核意见全部替换，见 `docs/DATA_DICTIONARY.md` 第 2 节）。
- **模拟数据的统计特征来自真实数据的汇总统计量**（条目均值、阳性率、相关系数等群体层面数字），未使用任何个体记录。
- 研究经所在单位伦理审查批准，遵循《赫尔辛基宣言》。

---

## 6. 已知限制

1. **模拟数据不等于原始数据**。它复现的是边际分布与主要相关结构，条目间的精细协方差结构是近似的（因子模型拟合，非逐条目重构）。因此不能用于检验论文未报告的任何新假设。
2. **部分数值会有系统性偏差**，已知四处：
   - 控制焦虑后的失眠系数（表 5b）在模拟数据中衰减 80.3%–83.6%，论文为 79.1%–82.7%，方向与量级一致；
   - 剂量反应的**重度组**（表 3）人数偏少（65–113 人 vs 142–255 人），因其抑郁阳性率偏高（58.5%–69.0% vs 51.4%–59.6%）。原因是用高斯潜变量离散化难以同时复现真实李克特数据的「零膨胀 + 重尾」形态；无症状、轻度、中度三组的阳性率与论文的差距明显更小；
   - 「仅性别」参照模型（表 6 的 M0）AUC 稳定在 0.505 左右，论文为 0.517。原因是模拟时性别与抑郁独立生成，而真实库中性别的效应极弱但非零。M0 仅作基线参照，不参与任何结论。
   全条目参照模型（M4）AUC 为 0.959，论文为 0.979；层级排序（M1 < M5 < M2 ≈ M3 < M4）完全一致。
   - **ULMC 的潜相关在模拟数据中明显偏高**（0.885–0.913，论文为 0.581–0.612；CFI .996–.998、RMSEA .011–.013，论文为 .928–.958、.054–.065）。原因是模拟器为保证条目级相关达到实测水平，让睡眠条目与抑郁共享了较强的一般因子。因此**表 10c 在模拟数据上只用于验证代码可运行，不能用它复核论文的 ULMC 数值**；论文中的 ULMC 结论以真实数据为准。
3. **重跑结果存在随机波动**。XGBoost 与 SHAP 依赖随机种子，`ml.py` 已固定 `random_state`；但不同机器/版本仍可能有小数点后第三位的差异。
4. **依赖版本敏感**。`requirements.txt` 记录的是开发环境版本，scikit-learn 与 xgboost 的跨大版本行为可能变化。

---

## 7. 引用

若使用本包的代码或模拟数据，请引用论文与本文档（见 `CITATION.cff`）。

## 8. 许可

代码采用 MIT 许可（见 `LICENSE`）；模拟数据采用 CC BY 4.0。

---

## English Summary

This repository contains the complete reproduction package for the paper *"Insomnia as a Depression Signal: Cross-Instrument Validation and Machine-Learning Extraction."*

- `code/` — all analysis code (Python 3.8+), from raw export tables to Tables 1–10 and Figures 1–6.
- `data_synthetic/raw/` — 9 Excel files of **fully synthetic data**. Column layout, coding scheme, and statistical properties (item means, positivity rates, correlation structure, and the sample attrition chain reported in Table 0) match the original exports, so the cleaning and analysis code runs unchanged.

**No real participant records are included.** The original survey data contain direct identifiers and are restricted by ethics approval and informed consent. The synthetic data were calibrated using aggregate statistics only (group-level means, rates, and correlations), never individual records.

Run everything with:

```bash
pip install -r requirements.txt
cd code && python -m src.run_all
```

Outputs land in `output/tables/` (14 workbooks) and `output/figures/` (6 PNGs at 600 dpi). A 10% subsample runs in about 40 seconds via `python simulate_data.py --scale 0.1`.

Because the data are synthetic, exact decimals will differ from the published values while directions, magnitudes, and significance patterns are reproduced. See `docs/DATA_DICTIONARY.md` for the full data dictionary and the list of deliberately omitted identifier fields.
