# RiCL v0.6.1 工程修复、机制隔离与止损裁决报告（Stage A–C）

**最终裁决：`NO-GO`（触发 Stage B 止损条件，正式放弃可执行数学探针作为核心创新；保留 CARE 及删失感知可靠性主线）**

- **实验仓与分支**：`D:\project\RiCL-v06-experiments`（`codex/ricl-v06-experiments`）
- **关联 Draft PR**：[`RUSS0718/RiCL-experiemnt#54`](https://github.com/RUSS0718/RiCL-experiemnt/pull/54)
- **治理状态**：
  - `results/track2-frozen200/` **全程只读未动**
  - **Phase 2 保持锁定**
  - **`qwen3.8-flash` 保持暂停**：已缓存 `804 / 1000` 条轨迹，剩余 `196` 条未续采

---

## 1. Stage A：零 API 工程修复与评估审计

### 1.1 已完成的工程与评估漏洞修复

1. **统一答案规范化与等价聚类**（[`motivation_v5/grading.py`](../src/ricl_experiment/motivation_v5/grading.py)、[`baselines/qwen_tir.py`](../src/ricl_experiment/baselines/qwen_tir.py)）：修复 `\displaystyle` / `\left` / `\right` / `\,/\;/\!/\ `、千分位逗号顺序、单顶层等式去左侧标签、单元素集合 `\{X\}`、简写 `\frac14` / `\sqrt2` 等等价识别，`summarize_initial_pool` 与所有 SC / Resample / CARE 基线共用相同规范化与等价聚类规则。
2. **代码提取与 `empty_code` 单次重试**（[`ricl_v06/sandbox.py`](../src/ricl_experiment/ricl_v06/sandbox.py)、[`ricl_v06/core.py`](../src/ricl_experiment/ricl_v06/core.py)、[`ricl_v06/prompts.py`](../src/ricl_experiment/ricl_v06/prompts.py)）：支持未闭合 ```python 代码块提取；当模型未产出代码块（`empty_code`）时允许基于 `EMPTY_CODE_RETRY_PROMPT` 重试一次。
3. **三值裁决机制 `VERIFIED / REFUTED / UNKNOWN`**：在 `core.py`、`prompts.py` 与 `stage_b.py` 中强制使用严格三值枚举；缺失 verdict、布尔值 `True/False`、未知字符串或执行失败统一解析为 `UNKNOWN`，严禁视为验证通过或用于推翻初始多数票。
4. **`Resample_Matched` 严守等预算上限**（[`ricl_v06/baselines.py`](../src/ricl_experiment/ricl_v06/baselines.py)）：删除超支后仍强制追加 1 条长轨迹的分支，改为严格 `tok + tr_tok <= budget`。在原有 N=52 切片上，`Resample_Matched` 的额外总消耗从 **1,197,918 tokens（RiCL 的 3.593×）** 修正为 **147,046 tokens（0.441×，严格不超支）**，修正后准确率为 `21/52 (40.38%)`。
5. **清除未经校准的置信度覆盖与标签泄漏**：移除 `core.py` 中 `0.80 / 0.85 / 0.95 / 0.70 / 0.55 / 0.50` 等硬编码覆盖（统一使用真实门槛/CARE 置信度或弃权 `0.0`）；修复 `baselines.py` `evaluate_care_scale_baselines` 中用 `0.85 if ok` 和 `"1" if ok` 直接泄露正确性标签的问题。
6. **封堵 2C 逻辑漏洞与 Gate 验收缺陷**（[`ricl_v06/metrics.py`](../src/ricl_experiment/ricl_v06/metrics.py)）：2C 在盲检失败或缺失 witness 时必须真弃权（`final_answer=None, final_confidence=0.0, witness_used=None`）；`evaluate_phase1_gates` 要求 `probe_exec_attempts > 0`、Controls 与 Canaries 实际触发干预、完整非空基线，以及 `2B-Wrong` 与 `2C-Deadlock` 严格分轨验收。

### 1.2 Hard-250 双口径重评与标签争议审计

在 `DeepSeek-v4.1-flash Hard-250 (N=250, k0=4)` 上严格分报告 **原始 Benchmark 口径** 与 **独立数学复核口径**（不通过修改 Benchmark 标签过线）：

| 评估阶段 / 口径 | `SC_K4` 正确数 / 准确率 | Post-Norm 区域分布 (`clean / 2A / 2B / 2C`) |
| --- | --- | --- |
| 修复前（Pre-Norm Benchmark） | `179 / 250 (71.60%)` | 71 错（含 24 `Clean-Wrong`） |
| 修复后（**Benchmark 原始口径**） | **`194 / 250 (77.60%)`** | `clean=187 / 2A=53 / 2B=10 / 2C=0` |
| 修复后（**独立数学复核口径**） | **`200 / 250 (80.00%)`** | 6 题存在标注争议（见下表） |

**6 题已建档标签争议（`label_disputes`）**：
- `omnimath__test_03759`：Benchmark `2`，数学真实值为 `\min(n, 2)`（`n=1` 时秩为 `1`）。
- `omnimath__test_02640`：Benchmark `3`，数学真实值为分段 `0 (n=1), 2 (n=2), 3 (n>=3)`。
- `omnimath__test_03751`：Benchmark `\frac{1}{99}`，正系数二次方程全实根为负，最大有理根为 `-\frac{1}{99}`。
- `omnimath__test_01447`：Benchmark `2009`，精确求和推导为 `-2009`（符号错误）。
- `omnimath__test_01066`：Benchmark `2^{32}`，最大可读出尺规可作数 `< 4.3e9` 为 `2^{16}\cdot F_4 = 4295032832 > 2^{32}`。
- `omnimath__test_03540`：Benchmark `Player 0 wins`，模型输出等效简记 `"0"`。

在原有 **N=52 Phase 1 开发切片**上按工程修复规则重评（[`artifacts/ricl_v06/deepseek-v4_1-flash/stage_a_audit.json`](../artifacts/ricl_v06/deepseek-v4_1-flash/stage_a_audit.json)）：
- Benchmark 口径：`21 / 52 (40.38%), R->W = 0`（prior RiCL 跑在修复评分器下也为 `21/52 (40.38%), W->R=0, R->W=0`, `exec_ok = 33/56 = 58.93%`）；Strict `Resample_Matched` 为 `21 / 52 (40.38%)`（消耗 `147,046` 额外 tokens = `0.441×` RiCL）；所有 4 个 Phase 1 门禁均未通过（`all_gates_green = false`）。
- 独立数学复核口径：`25 / 52 (48.08%), R->W = 0`。

### 1.3 Clean-Wrong 盲区剖析

初始 `24` 道 Pre-Norm `Clean-Wrong` 在统一答案规范化后的真实构成：
- **`9` 题伪错误恢复**：仅因格式/等价化差异（`04226, 03640, 03907, 03234, 02649, 00076, 01364, 03906, 00102`）实为正确。
- **`2` 题 Benchmark 标签误判**：`omnimath__test_01447` 与 `03540`。
- **`3` 题从 `2B-Wrong` 聚类合并进 `Clean`**：其中 `00181` 为真错题，`02640 / 03751` 为标签争议题。
- **Post-Norm `Clean-Wrong` 总数 `18` 题**，剥除 `4` 题标签争议后，仍有 **`14` 题纯正数学性 Clean-Wrong 盲区**（占数学真错题 `50` 题的 `28.0%`），典型特征为 4 条独立长推理一致收敛到同一错误结论（如 `beyondaime__000/008/009/011/016/055/066/070`, `omnimath__test_00045/00214/03699/03870/03992/00181`，初始总耗常达 `106k–147k` tokens），Clean Gate 对此类一致误判完全失明。

### 1.4 CARE 研究主张修订（保留负结果）

按修复后统一规范化评分器重新评估 CARE 全矩阵，**不再主张“全场景全面改善”**，完整保留负结果：
- **正向/强改善队列**：
  - `Hard-250 (K=4, post-norm)`: AURC `0.11569 -> 0.10715`（**`+7.38%`** 相对降幅），AUROC `0.7421 -> 0.7627`
  - `care_study DS SC (K=4, N=117)`: `+24.88%`（`0.03491 -> 0.02623`，AUROC `0.8623 -> 0.9032`）
  - `care_study DS Cross-RISC (K=4, N=88)`: `+37.76%`（`0.02827 -> 0.01760`，AUROC `0.4833 -> 0.6724`）
  - `historical/ds_v41_beyondaime100_tir (K=8, N=98)`: `+54.65%`
  - `historical/qwen3_14b_frozen200_sc (K=3, N=200)`: `+42.67%`
  - **去泄漏 `CARE-Scale-Fixed (K=2..4, Hard-250)`**：与 `Naive-EarlyStop` 准确率同为 `194/250 (77.60%)`、token 基本持平（`41,252.5` vs `41,035.9`），风险排序继续改善（AURC **`0.13494` vs `0.14369`**，AUROC **`0.7395` vs `0.7173`**）。
- **负结果队列（强制保留）**：
  - **`care_study/DS Self-RISC (K=4, N=84)`**：**`-4.21%`**（AURC `0.01482 -> 0.01544`, AUROC `0.7556 -> 0.7454`）
  - **`historical/ds_v41_beyondaime100_sc (K=8, N=100)`**：**`-0.88%`**（AURC `0.05764 -> 0.05815`, AUROC `0.8536 -> 0.8499`）

---

## 2. Stage B：2A 机制隔离与受控预算对比实验

遵循方案聚焦 `2A`、冻结 `2B/2C` 与多级失败升级链，在 Post-Norm 全量 **`2A` 切片（`N=53`）** 上展开对照。

> **重要数据集结构说明**：`all2a53` 共 53 题由 `15` 题 `2A-MinRight` + `19` 题 `2A-Control` + `19` 题 `2A-AllWrong` 构成；其中全部 `15` 道 `2A-MinRight`（存在正确少数派可供仲裁救回）**全部位于 `dev34 (N=34)`**，`unseen_2a (N=19)` 仅含 `10 2A-AllWrong + 9 2A-Control`（`2A-MinRight = 0`）。因此任意干预在 `unseen_2a` 上的理想上限仅是不发生 `R->W` 误伤（`9/19 = 47.37%`），纠错能力集中检验于 `dev34` 与全量 `N=53`。

### 2.1 Step B.0：Provider 契约测试（Contract-6, `contract_test.json`）

在 `eo.aigcpro.org`（`deepseek-v4.1-flash`）的 6 道高分歧 `2A` 题（`039, 074, 081, 026, 03929, 012`）实测：

| 契约配置 | `stop_rate` | 代码提取率 | `exec_ok_rate` | `W->R / R->W` | `final_acc` | `reas_tok (min/med/max)` | `mean_tot_tok` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `disabled_3072`（关闭 Thinking） | `100%` | `100%` | **`100% (6/6)`** | **`1 / 0`** | `2/6 (33.33%)` | `0 / 0 / 0` | **`1,585.8`** |
| `think_2k` (`max_tokens=2048`) | `100%` | `100%` | `66.67% (4/6)` | `0 / 0` | `1/6 (16.67%)` | `2048 / 2048 / 4097` | `4,192.2` |
| `think_4k` (`max_tokens=4096`) | `83.33%` | `100%` | `33.33% (2/6)` | `0 / 0` | `1/6 (16.67%)` | `3827 / 4097 / 4098` | `6,661.8` |

**实测预算行为结论**：Provider 忽略显式 `thinking_budget` 参数，仅把 `max_tokens` 粗略当作推理上限并允许补全 token 溢出叠加（`think_2k` 在 `beyondaime__026` 溢出至 `reas=4097 + comp=3218 = 7971` total）；且强行限流 Thinking 会在中途切断思路，反而导致代码执行率从 `100%` 暴跌至 `66.7% -> 33.3%`。

### 2.2 Step B.1：N=53 全量 2A 主实验矩阵与全链条 Token 账本

| 实验臂 | 模式 / 配置 | 总准确率 (`N=53`) | 净增益 | `dev34` | `unseen19` | `W->R / R->W` | 执行/解析率 | 额外总均值 (中位) | 账本细分 (`ext / in / reas / comp / fix`) | `AURC / AUROC` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`B0`** | No Intervention | `19/53 (35.85%)` | `+0.00pp` | `10/34 (29.41%)` | `9/19 (47.37%)` | `0 / 0` | `-` | `0.0 (0)` | `0 / 0 / 0 / 0 / 0` | `0.43071 / 0.8289` |
| **`B1_4k`** | Budget-SC (`algo 1.5k`) | `21/53 (39.62%)` | `+3.77pp` | `12/34 (35.29%)` | `9/19 (47.37%)` | `2 / 0` | `-` | `4,856.2 (3,262)` | `0 / 401.7 / 2351.0 / 2103.6 / 0` | `0.41814 / 0.7775` |
| **`B1_8k`** | Budget-SC (`algo 4k`) | `20/53 (37.74%)` | `+1.89pp` | `11/34 (32.35%)` | `9/19 (47.37%)` | `1 / 0` | `-` | `6,948.8 (7,579)` | `0 / 166.2 / 3760.3 / 3022.3 / 0` | `0.42843 / 0.7902` |
| **`B2_fast`** | 纯文本 Critic（无上下文, `fast`） | `16/53 (30.19%)` | `-5.66pp` | `9/34 (26.47%)` | `7/19 (36.84%)` | `1 / 4` | `79.25%` | `1,506.5 (774)` | `0 / 389.3 / 0 / 1117.2 / 0` | `0.54434 / 0.7534` |
| **`B2_think2k`** | 纯文本 Critic（无上下文, `algo 2k`） | `14/53 (26.42%)` | `-9.43pp` | `9/34 (26.47%)` | `5/19 (26.32%)` | `1 / 6` | `81.13%` | `4,070.5 (3,207)` | `0 / 628.3 / 2460.9 / 981.2 / 0` | `0.63968 / 0.6804` |
| **`B2_summary`** | **纯文本 Critic + B5 摘要**（`fast`, 无代码） | **`26/53 (49.06%)`** | **`+13.21pp`** | **`17/34 (50.00%)`** | `9/19 (47.37%)` | **`7 / 0`** | **`96.23%`** | `3,494.6 (3,466)` | `2450.2 / 684.1 / 0 / 360.4 / 0` | `0.39871 / 0.6389` |
| **`B3`** | 原始盲探针 (`fast 3k`) | `20/53 (37.74%)` | `+1.89pp` | `11/34 (32.35%)` | `9/19 (47.37%)` | `1 / 0` | `66.04%` | `2,903.7 (2,082)` | `0 / 1341.1 / 0 / 1562.6 / 859.0` | `0.42042 / 0.8144` |
| **`B4`** | +关键表达式探针 (`fast 3k`) | `19/53 (35.85%)` | `+0.00pp` | `11/34 (32.35%)` | `8/19 (42.11%)` | `1 / 1` | `79.25%` | `2,777.1 (2,115)` | `0 / 1650.2 / 0 / 1126.9 / 451.5` | `0.46363 / 0.7724` |
| **`B5`** | +推理摘要探针 (`fast 3k`) | `22/53 (41.51%)` | `+5.66pp` | `13/34 (38.24%)` | `9/19 (47.37%)` | `3 / 0` | `77.36%` | `5,145.5 (4,470)` | `2454.0 / 1353.0 / 0 / 1338.5 / 651.9` | `0.39093 / 0.7727` |

*(注：`B1_pool_global` 在 `dev34` 零 API 全局重配缓存余下 `k=5,6` 轨迹于等效总预算下达到 `11/34 = 32.35%`, `W->R=1, R->W=0`。)*

**关键配对统计检验（`question_group_id` 分组 Bootstrap B=2000 + McNemar 精确检验）**：

| 配对比较 | 准确率差 (`diff_pp`) | 95% CI | Bootstrap `p` | McNemar `(n10, n01, p)` | Token 差 (`A - B`) |
| --- | --- | --- | --- | --- | --- |
| `B5` vs `B0` | `+5.66 pp` | `[+0.00, +13.21]` | `0.0930` | `(3, 0, p=0.2500)` | `+5,145.5` |
| **`B5` vs `B1_4k`** | **`+1.89 pp`** | `[−5.66, +9.43]` | **`0.8120`** | `(3, 2, p=1.0000)` | `+289.3` |
| `B5` vs `B1_8k` | `+3.77 pp` | `[−3.77, +11.32]` | `0.4490` | `(3, 1, p=0.6250)` | `−1,803.3` |
| **`B5` vs `B2_summary`** | **`−7.55 pp`** | `[−16.98, +1.89]` | `0.1230` | `(1, 5, p=0.2188)` | **`+1,650.9`**（更贵更弱） |
| **`B2_summary` vs `B0`** | **`+13.21 pp`** | `[+5.66, +22.64]` | **`0.0010`** | `(7, 0, p=0.0156)` | `+3,494.6` |
| **`B2_summary` vs `B1_8k`** | **`+11.32 pp`** | `[+1.89, +20.75]` | **`0.0300`** | `(7, 1, p=0.0703)` | `−3,454.2` |
| **`B2_summary` vs `B2_think2k`** | **`+22.64 pp`** | `[+11.32, +33.96]` | **`0.0000`** | `(12, 0, p=0.0005)` | `−575.9` |
| `B3` vs `B1_4k` | `−1.89 pp` | `[−9.43, +3.77]` | `0.7390` | `(1, 2, p=1.0000)` | `−1,952.5` |
| `B4` vs `B1_4k` | `−3.77 pp` | `[−11.32, +3.77]` | `0.4300` | `(1, 3, p=0.6250)` | `−2,079.2` |

### 2.3 数学证据真实性与跨家族盲检消融审计

对 `B3 / B4 / B5` 在 `N=53` 中生成的每一份 `VERIFIED` 代码证据及 `glm-5.3-flash` 跨家族盲检结果逐一审计：

| 审计维度 | `B3`（盲探针） | `B4`（+表达式） | `B5`（+推理摘要） | `B2_summary`（纯文本对比） |
| --- | --- | --- | --- | --- |
| 有效执行 / 解析率 | `35/53 (66.04%)`（超时 13 次） | `42/53 (79.25%)`（超时 8 次） | `41/53 (77.36%)`（超时 7 次） | **`51/53 (96.23%)`** |
| 真实候选召回 (`true_cand_recall`) | `20.59%` | `38.24%` | `29.41%` | **`55.88%`** |
| 错解淘汰精度 (`wrong_elim_prec`) | `72.22%` | `81.40%` | `73.81%` | **`88.24%`** |
| 对真实候选误拒数 (`false_alarm`) | `10` | `8` | `11` | **`6`** |
| 产 `>=1 VERIFIED` 题数 | `14 / 53` | `26 / 53` | `23 / 53` | `23 / 53` |
| 定向 `VERIFIED` **正确 vs 错误** | `5 真 vs 6 错`（+3 全通） | `9 真 vs 12 错`（+5 全通） | `8 真 vs 12 错`（+3 全通） | — |
| 含硬编码 / 套公式 / `return None` 占位 | `4 / 14` | **`14 / 26 (53.8%)`** | **`10 / 23 (43.5%)`** | — |

**具体作弊/失效证据实锤（代码级取证）**：
1. **`B5 beyondaime__081` (`W->R`)**：脚本写了 `def max_zerofree_small(p, r, limit): ... return None`，完全未执行求解，直接硬编码 `computed_val = 606 * 606`（照抄 `B5` 推理摘要中的结论公式）。
2. **`B5 beyondaime__084` (`W->R`)**：在定义几何辅助函数前已直接硬编码 `computed_val = mn - ((m-1)*(n-1)+1)//2`（照抄 `c2` 摘要中的公式）。
3. **`B4 beyondaime__074` (`W->R`)**：函数 `max_points_small(n)` 注释写明暴力搜索太大，直接 `return (n + 1) // 2 + 2 * (n - 1)` 返回 `c1` 公式。
4. **`B4 beyondaime__002` (`R->W`)**：符号推导逻辑错误把 `c0='9'` 标 `REFUTED` 而把 `c1='98/11'` 标 `VERIFIED`。
5. **跨家族盲检消融（`blind_abl_glm53`, `N=10` 切换热点题）**：当 `glm-5.3-flash` 对所有切换提案（`002, 074, 084, 04061` 等）执行隔离盲检时，**`6 / 6` 全部被盲检拒绝（`blind_passed = 0%`）**；它虽拦下了 `B4 beyondaime__002 (R->W)`，也同步否决了全部 `W->R`，使 `B3/B4/B5` 在该子集全面归零至 **`W->R = 0/10, R->W = 0/10`**（各自耗费 `3,306 / 5,367.8 / 7,175.0` tokens）。

**为何 `B2_summary` 大幅战胜 `B5` 而 `B2_think2k` 崩溃？**
- `B2_think2k` 不读候选推导、只靠受限 Thinking 盲评答案数字，产生大量“幻觉反例”（`R->W = 6`）。
- `B2_summary` 读取 `EXTRACT_REASONING_SUMMARY_PROMPT` 提取的各候选证明核心与假设并交叉比对，直接指出构造缺陷或界不紧，**零 `R->W` 救回 `7/15` 道 `2A-MinRight` 题（`49.06%`）**。
- 当 `B5` 使用完全相同的提取摘要再强行要求写 `<65 行 / <5s` Python 探针时，**恢复题数反而从 `7` 跌至 `3` 且额外成本上涨 47%** —— 说明计算价值来源于**推理摘要与证明逻辑交叉比对**，而非可执行代码探针。

---

## 3. Stage B Token 总消耗明细与核心问题回答

**Stage B 全程 API Token 消耗汇总（`2,132,768 tokens`）**：
- `contract_test.json`: `74,639`
- `contract6_probe_run` / `b1b2_check` / `b2_iso`: `114,879 + 39,439 + 65,067 = 219,385`
- `tier_4k (B0..B5)`: `911,022`
- `tier_4k_b2summary`: `185,213`
- `tier_5k_b2think`: `215,734`
- `tier_8k_b1`: `368,287`
- `blind_abl_glm53`: `158,488`

**逐项回答 Stage B 检验清单**：
1. **探针有效执行率 >= 85%、中位探针成本 <= 3k？** **未达标**。`B3=66.04%`, `B4=79.25%`, `B5=77.36%`（均 <85%，主因是 Hard-250 竞赛组合/数论题 5s 沙盒超时）；`B5` 计入摘要提取后中位额外成本为 `4,470` tokens（>3k）。
2. **生成的数学证据是否真实有效？** **否**。`B4` 53.8%、`B5` 43.5% 的 `VERIFIED` 探针存在硬编码候选公式/占位 `return None` 行为；且定向 `VERIFIED` 错误候选多于正确候选（`B4: 12 vs 9`, `B5: 12 vs 8`）；跨家族盲检全拒（`0/6`）。
3. **可执行裁决能否在同预算下超过文本 Critic 与 Budget-SC？** **不能**。`B5 (41.51%, 5,146 tok)` 与 `Budget-SC B1_4k (39.62%, 4,856 tok)` 无显著差异（`+1.89pp, p=0.812`），且低于零执行、同上下文、更省钱的纯文本 `B2_summary (49.06%, 3,495 tok, p=0.001 vs B0)` `7.55 pp`；故未再追加耗资 `+16k/+32k` 档位。
4. **引入已有推理信息是正收益还是重新引入错误锚定？** **在纯文本对比上产生强正收益，在可执行探针上诱发“照抄公式作弊+错误锚定”**（错解 `VERIFIED` 假阳性由 `B3=6` 翻倍至 `B4=12, B5=12`）。

---

## 4. Stage C 结论与止损执行

1. **最终裁决：`NO-GO`**。已彻底隔离并修复工程问题后，受控实验明确证明：**对 Hard-250 级奥数题，将“受限 Python 探针执行”作为核心仲裁机制并不具备超越同预算纯文本摘要对比 (`B2_summary`) 与 `Budget-SC` 的可验证计算优势。**
2. **止损落地**：
   - 正式放弃可执行数学探针及 `2A/2B/2C` 多级探测升级链作为后续核心创新；
   - **Phase 2 锁定**，`unseen` 验证不进入大规模探针采样；
   - **Qwen3.8 剩余 196 条轨迹暂停采集**，保留现有 `804` 条作纯评估资产；
   - **主线科研重心回归**：`CARE`（删失感知测试时可靠性/早停评估 + 对偶负结果的严谨边界刻画）及“结构化推理摘要交叉对比（`B2_summary` 机制）”的轻量化后继探索。

---

## 5. 可复现产物与测试验证清单

- **Stage A 修复与评估源码**：[`grading.py`](../src/ricl_experiment/motivation_v5/grading.py), [`qwen_tir.py`](../src/ricl_experiment/baselines/qwen_tir.py), [`sandbox.py`](../src/ricl_experiment/ricl_v06/sandbox.py), [`prompts.py`](../src/ricl_experiment/ricl_v06/prompts.py), [`core.py`](../src/ricl_experiment/ricl_v06/core.py), [`baselines.py`](../src/ricl_experiment/ricl_v06/baselines.py), [`metrics.py`](../src/ricl_experiment/ricl_v06/metrics.py), [`care_metrics.py`](../src/ricl_experiment/care_study/care_metrics.py), [`care_scale.py`](../src/ricl_experiment/care_study/care_scale.py)
- **Stage B 框架与运行脚本**：[`stage_b.py`](../src/ricl_experiment/ricl_v06/stage_b.py), [`run_ricl_v06_stage_b.py`](../scripts/run_ricl_v06_stage_b.py), [`audit_ricl_v06_stage_a.py`](../scripts/audit_ricl_v06_stage_a.py)
- **单元测试（55 passed in 22.13s，含新增 `test_stage_b_arms_and_ledger`）**：[`test_ricl_v06.py`](../tests/test_ricl_v06.py)
- **本地审计与实验 JSON 产物（`.gitignore` 忽略，留存本地复核）**：
  - `artifacts/ricl_v06/deepseek-v4_1-flash/stage_a_audit.json`
  - `artifacts/ricl_v06/deepseek-v4_1-flash/stage_b/contract_test.json`
  - `artifacts/ricl_v06/deepseek-v4_1-flash/stage_b/tier_4k/stage_b_summary.json`
  - `artifacts/ricl_v06/deepseek-v4_1-flash/stage_b/tier_4k_b2summary/stage_b_summary.json`
  - `artifacts/ricl_v06/deepseek-v4_1-flash/stage_b/tier_5k_b2think/stage_b_summary.json`
  - `artifacts/ricl_v06/deepseek-v4_1-flash/stage_b/tier_8k_b1/stage_b_summary.json`
  - `artifacts/ricl_v06/deepseek-v4_1-flash/stage_b/blind_abl_glm53/stage_b_summary.json`
  - `artifacts/ricl_v06/deepseek-v4_1-flash/stage_b/final_verdict_summary.json`
