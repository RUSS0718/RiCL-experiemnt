# WP-18 §18.0c 确定性多源离线题库盘点、0.97 近重复审计与 §18.3 自然开发池报告

- **UTC 时间**：`2026-12-14T16:26:07.581249+00:00` · **Git HEAD**：`110ca3eda8f23fea5e52c311f9ead40e226a1394` · **确定性鸽笼 5-gram 去重**：`True`（与 `inventory_recheck.py` 顺序及计数 100% 对齐）
- **全历史黑名单规模**：唯一 `gid=2652`、唯一指纹 `fp=2652`、规范文本 `2652` 条（阈值 `≥ 0.97`）。

## 1. 确定性顺序去重后本地磁盘净余量（`Omni 短答 → MATH-500 → OlympiadBench → AIME → Omni 放宽格式`）

| 题源 | 原始总行 | 格式合格 | 黑名单重/近重 | 跨源 `≥0.97` 近重 | **净可用独立题数** | 明细分层 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Omni-MATH** (数字短答 ≤25) | 4428 | 3383 | 1534 | 3 | **`1846`** | {'4.0-5.0': 552, '5.0-5.5': 528, '5.5-6.5': 37, '6.5-7.5': 36, '<4.0': 625, '>=7.5': 68} |
| **MATH-500** | 500 | 497 | 56 | 0 | **`441`** | Levels {'1': 43, '2': 89, '3': 104, '4': 127, '5': 78} |
| **OlympiadBench** (纯文本英) | 674 | 666 | 101 | 6 | **`559`** | {'Algebra': 219, 'Combinatorics': 119, 'Geometry': 111, 'Number Theory': 110} |
| **AIME24 / 25 / Beyond** | 160 | 160 | 160 | 0 | **`0`** | 全已纳入 WP-16/17 队列 |
| **Omni-MATH** (放宽长数字/无数字) | 4428 | 589 | 12 | 1 | **`576`** | 长数字(26-64)=`417`, 无数字=`159` |
| **MMLU-Pro STEM Science MCQ** | 4527 | 4527 | 89 | 53 | **`4385`** | {'biology': 629, 'chemistry': 1111, 'computer science': 406, 'engineering': 951, 'physics': 1288} |
| **MMLU-Pro Math MCQ** | 1349 | 1349 | 8 | 19 | **`1322`** | 独立 MCQ 对照 |

## 2. 格式/去重上限与缺口核算（待 `target_prep` 质量质检终审）

- **严格开放数学三源合计** (`Omni 短答 1846 + MATH-500 441 + OlympiadBench 559`) = **`2846`** 题；纳入放宽格式 Omni (`+576`) 后格式上限 = **`3422`** 题。
- **对比 `Pilot 300 + WP-19 (1,400 + 1,600) = 3,300`**：仅格式上限余量为 `+122` 题（尚需经 `target_prep` 逐题剔除缺图/证明/泛化公式/错题，详见 [`TARGET_POPULATION_AND_PILOT_PREP_REPORT.md`](../stage18_0_target_prep/TARGET_POPULATION_AND_PILOT_PREP_REPORT.md)）。
- **MMLU-Pro STEM 科学 MCQ 净容量**：**`4385`** 题（完全独立于 Stage 2 `QA_MMLUPro`，仅作独立外部复现池，不混入开放数学）。

## 3. §18.3 合规开发缓存自然 `K4-leader-wrong` 样本盘点

| 队列（`18.0 v2_online` 严格判分） | 总题数 | K4 无有效领先 | **自然 `K4 领先错` 题数 (%)** | 独立 `GID` 数 | 其中在 `J` 内 | `J` 内前缀含正解 vs 无正解 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DevMath-711 (excl. frozen200) | 711 | 0 | **`108`** (15.19%) | 108 | `76` | `15` vs `61` |
| Round1_Clean73 | 73 | 3 | **`0`** (0.0%) | 0 | `0` | `0` vs `0` |
| Compliant_Dev_Combined (DevMath-711 + Round1_Clean73) | 784 | 3 | **`108`** (13.78%) | 108 | `76` | `15` vs `61` |

## 4. 一键离线复现命令

```powershell
Set-Location D:\project\RiCL-woDAG-v2
.\.venv\Scripts\python.exe -B scripts\build_wp18_19_master_pool.py --stage inventory
```
