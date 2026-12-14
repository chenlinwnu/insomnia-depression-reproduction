# OSF 上传指引

本文件说明如何把 `osf_release/` 的内容发布到 OSF，以及各栏目的填写建议。
可直接照做，不需要再改代码。

---

## 一、上载前的三项确认

1. **不再包含真实数据**。`data_synthetic/raw/` 下 9 个 xlsx 全部为程序生成，
   已通过 `tools/osf_audit.py` 审计（无手机号、身份证、住址、真实校名/院系名）。
2. **代码可独立运行**。把整个目录换一个路径（例如 D 盘、另一台电脑），
   `cd code && python -m src.run_all` 仍可跑通；包内无任何绝对路径。
3. **模拟数据可重新生成**。`python simulate_data.py` 用固定种子 20261201
   可逐字节复现这批模拟数据，审稿人可自行验证数据不是手工拼凑的。

---

## 二、建议的项目结构

OSF 项目（Project）下设三个组件（Component），便于分别引用：

```
失眠的抑郁信号：跨量表验证与机器学习提取
├── Code            代码        ← code/
├── Synthetic Data  模拟数据    ← data_synthetic/raw/
└── Outputs         复现结果    ← output/tables/、output/figures/
```

若不想拆分，直接把 zip 解压后的整个 `osf_release/` 上传到项目根目录亦可，
README 会显示在项目首页。

---

## 三、逐项填写建议

| 栏目 | 建议内容 |
|---|---|
| Title | 失眠的抑郁信号：跨量表验证与机器学习提取——复现包 |
| Description | 用 README.md 第 1、2 节的两段话（说明「代码 + 脱敏模拟数据」与「不含真实个体记录」） |
| Category | Social and Behavioral Sciences → Psychology |
| License | Code: MIT；Data: CC BY 4.0（在每个组件的 License 栏分别设置） |
| Tags | insomnia; depression; common method bias; cross-instrument validation; machine learning; SHAP; SCL-90; UPI; BDI-II |
| Contributors | 陈莉（西北师范大学心理学院） |
| DOI | 项目设置里点 **Create DOI**，把生成的 DOI 写进论文的「数据可得性」声明 |
| Supplement | 论文定稿 PDF（可选，方便审稿人对照表图） |

---

## 四、上传方式

**方式 A（推荐，最快）**

1. 新建项目 → 进入 **Files**；
2. 点 **Upload** 上传 `OSF_reproduction_insomnia_depression_v1.0.zip`；
3. 上传后右键 zip → **Extract**，确认得到 `osf_release/` 目录；
4. 删除 zip（避免重复占空间）。

**方式 B（更规范，便于单文件引用）**

按第二节建三个组件，分别上传 `code/`、`data_synthetic/`、`output/` 的内容；
组件可各自设 License，也可各自生成 DOI。

---

## 五、上传后自检

- [ ] 项目首页能正常渲染 README（Markdown 表格不错行）
- [ ] `docs/FILE_MANIFEST.md` 的文件数与页面上传文件数一致
- [ ] 下载 zip 解压后，`cd code && python -m src.run_all` 能跑完（约 2–3 分钟）
- [ ] `docs/checksums.sha256` 可校验（Windows：`certutil -hashfile <文件> SHA256`）
- [ ] DOI 已生成，并回填论文的「数据可得性」段落

---

## 六、常见退回原因

| 现象 | 原因 | 处理 |
|---|---|---|
| 审稿人说「跑不出论文的数」 | 用模拟数据期待逐位一致 | 指向 README 第 6 节「已知限制」，说明哪三处会有系统偏差 |
| 提示文件过大 | 单个 xlsx 超过 5 GB | 本包最大文件 27 MB，不会触发 |
| 图表字体缺失报警 | Linux 无 STSong | `figures.py` 已设回退到 SimSun / DejaVu Sans，图仍可生成，仅字形不同 |
| Excel 版本告警 | openpyxl 读带前导说明行的旧格式 | 属正常，`build.py` 的 `_read_old()` 已按 `skiprows=3` 处理 |
