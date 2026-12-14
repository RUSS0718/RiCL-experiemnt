# PACT · WP-17 阶段正式结题报告与全部科学假设判定总账

2026-12-14 · 关联 [PR #82](https://github.com/RUSS0718/RiCL-experiemnt/pull/82) 与 [Issue #83](https://github.com/RUSS0718/RiCL-experiemnt/issues/83) · 前序 [PR80_AUDIT_PACT.md](PR80_AUDIT_PACT.md) · [PAPER_STORY_PACT.md](PAPER_STORY_PACT.md) · [METHOD_ALIGNMENT_PACT.md](METHOD_ALIGNMENT_PACT.md)

**核心研究问题（#83）**：在给定已答错误率上限与平均推理预算时，模型能否根据前几条推理轨迹，把新增计算分给真正受益的题目？

本报告基于无泄漏、全去重的 **Track 1（1,109 题源池 + 42 题后缀重采 + 60 题在线并发交叉）** 与 **Track 2 / T9（1,300 题全新冻结盲测 + K=32 外推，六个 Batch 共 11,840 条有效推理轨迹）**，给出 WP-17 的完整结题台账——包括口径与工程缺陷修复记录、方向 A–E 与 Batch 1–6 全量实证、全部负结果与强基线反例，以及逐条科学假设的最终判定。

---

## 1. 评测口径、MDE、阈值与检查点一致性修复清单

在 Round 2/3 审视与 Stage 2 执行过程中发现并彻底修复了以下 7 项口径及实现问题（`results/track2-frozen200/` 全程保持零修改只读）：

| 编号 | 发现问题 | 修复实现与审计核验 | 涉及文件 |
| :---: | :--- | :--- | :--- |
| **F1** | **HotpotQA 裁判提示词截断导致题目丢失**（仅截前 4,000 字符，而 Question 位于 10 段材料末尾；200 题中 189 题片段缺失完整问题） | 新增 [`build_qa_verifier_excerpt`](../scripts/run_wp17_stage2_collect.py#L278-L293) 将完整 Question 置顶、最多保留 16,000 字符上下文；保留已有轨迹不变，独立重新评分全量 1,600 条（100% `ok=True`，移除失效 `.pre_fix1.bak.jsonl`） | [run_wp17_stage2_collect.py](../scripts/run_wp17_stage2_collect.py) |
| **F2** | **Random-K 校准独立性缺口**（校准集前半选权重后在完整校准集认证，破坏 LTT M=12 有限样本独立性） | `evaluate_confirmatory_cohort` 将 `cal_pos` 严格二分互斥为前半 `pilot_idx` 选权重与后半 `rk_cal_idx` (`N/2`) 做 Clopper–Pearson 认证，并单列零调参固定权重全样本 `Random-K (Uniform Full-N_cal)` 对照 | [run_wp17_stage2_eval.py](../scripts/run_wp17_stage2_eval.py) |
| **F3** | **K32 `raw_maj_acc_pct` 混入门控**（此前等价于 `full_k_c100`，无法区分追加推理改变答案还是改变作答门槛） | 新增 [`_compute_raw_majority_stats`](../scripts/run_wp17_stage2_eval.py#L168-L187) 严格脱离 `tau` 门槛统计无门控 Raw Maj Acc / HasAns，与有门控 `Full-K Gate Acc / Full-K C100` 解耦，配单测 `test_k32_raw_maj_acc_decoupled_from_gate` | [run_wp17_stage2_eval.py](../scripts/run_wp17_stage2_eval.py) · [test_wp17_stage2_eval.py](../tests/test_wp17_stage2_eval.py) |
| **F4** | **Colab `transformers 5.24.1` 静默 `NaN -> 1.0` 畸变**（Batch 1/2/3/4/5/B3D3 全量非空分数出现 `ep1_margin=NaN` 被 `min(40.0, nan)` 钳位成 `1.0`） | 在 [`colab_l4_prm_service.py`](../scripts/colab_l4_prm_service.py) 增加严格 `math.isfinite` 断言、区分性启动自检（`good_m > bad_m`）与 `--stage2b-only`；在 AutoDL `A100-PCIE-40GB`（`transformers==4.51.3`, Pure BF16）全量重评 Qwen-PRM (`9,403 + 332` 条) 与 Alt-Llama-PRM (`3,519` 条)，100% 有限非退化输出 | [colab_l4_prm_service.py](../scripts/colab_l4_prm_service.py) |
| **F5** | **MDE 口径与过小 N_eval 下过度判定不一致**（报告头硬编码旧扩样 `4.49 / 3.58pp`，且单队列 `N=250/100` 对照 `3.00pp` 实用阈值标出 `PACT_SUPERIOR_MDE`；同时将 `BOTH_INFEASIBLE` 与 `PACT_POSITIVE_SMALL` 混作 `INCONCLUSIVE`） | 在 [`run_wp17_t5_decision.py`](../scripts/run_wp17_t5_decision.py) 补入 `N_eval=650 -> 4.66pp`；在 [`run_wp17_stage2_eval.py`](../scripts/run_wp17_stage2_eval.py) 动态读取 T5 协议（实用 `3.00pp @ N=1568`，80% 功效 `Batch5=7.51pp / 副队列=11.88pp / Pooled=4.66pp`），引入 [`_classify_verdict`](../scripts/run_wp17_stage2_eval.py#L96-L119) 与 [`_arm_status_reason`](../scripts/run_wp17_stage2_eval.py#L67-L93) 显式区分 8 类判定及 5 类失败/可行状态，对齐 `dir_b` 与 #83 | [run_wp17_stage2_eval.py](../scripts/run_wp17_stage2_eval.py) · [run_wp17_t5_decision.py](../scripts/run_wp17_t5_decision.py) |
| **F6** | **分层打乱检查点与同构门控不一致**（Stage 2 使用 `(2,4,6,8)` 及 `het_flag=False`，而 `_run_within_stratum_shuffle` 硬编码 `(2,4,8)` 且 `het_tier1_agree=True` 并在循环中漏掉 `k=6`） | 将 [`_run_within_stratum_shuffle`](../scripts/run_wp17_dir_b.py#L270-L347) 参数化接收 `checkpoints` 与 `het_tier1_agree` 并按完整检查点重配；显式传 `het_tier1_agree` 至 `_evaluate_per_k_exact_tensors`；在 JSON/Markdown 中明确区分 Table 1 (`2→4→6→8`)、Table 2 K32 二进检查点 (`2→4→8→16→32`) 与 Table 3 队列重放 (`2→4→8, τ=0.6368`) | [run_wp17_dir_b.py](../scripts/run_wp17_dir_b.py) · [run_wp17_stage2_eval.py](../scripts/run_wp17_stage2_eval.py) |
| **F7** | **单测本机路径硬编码与产物审计** | 修复 [`test_b3d3_targets_and_cache_integrity`](../tests/test_wp17_live_b3d3_resample.py#L16-L28) 使 PRM 端点测试无本机 `scratch` 依赖；清理 `8` 份失效临时 `.bak/.partial_api_bak` 产物；全库 102 项单测、WP-17 `ruff` 与密钥零泄漏扫描全绿 | [test_wp17_live_b3d3_resample.py](../tests/test_wp17_live_b3d3_resample.py) |

---

## 2. Track 1 结果汇总（Round 0 + Directions A–E + 补充实测）

| 模块 | 实验范围与配置 | 核心实证结果 | 对应报告 / 图 |
| :--- | :--- | :--- | :--- |
| **Round 0 基础核对** | WP-16 全量 8 源池 1,109 题（1,109 GID, 0 重叠）+ B3 v3 180 行 | `Exact-Stop` vs `VoteLock` (`2→4→6→8, τ=0.6368`): `GPQA` **+32.60pp**, `fresh2025` **-13.57pp**, `Pooled-Math-911` **+7.42pp**（全部 0 决策失配）；`Pooled-Math-911` (`0.65x, α=0.10, M=80`): `Full-PACT` `70.18` vs 超支 `Exact-Stop` `51.54` (**+18.64**), vs 事后包络 `72.72` (**-2.55**) | [ROUND0_BASELINE_AUDIT.md](../results/pact_wp17/round0/ROUND0_BASELINE_AUDIT.md) |
| **Direction A 停止机制** | 16,640 次逐段公式检验 + 第 6 层边际价值 + 覆盖率匹配 (50% Pilot→50% Eval) + LODO 零交点预报 (60 格点) | 逐段差分解最大误差 **`0.0` token**；加 `K=6` 使 `fresh2025` 从 `+2.10` 翻负至 **`-13.57pp`**；匹配终层覆盖率 (`q≈0.70/0.85`) 后各任务正负分化依旧显著 (`GPQA -3.77/-1.70`, `fresh2025 -16.55/-11.46`, `DS_GLM +24.74/+14.32`)；LODO `Prefix_Decomp_K4` 符号命中 **`79.66%` / MAE `5.03pp`**（优于 `Cov_Only` `72.88% / 7.71pp`）；`T=2.7` 等 4 项结构反例全部实证通过 | [DIR_A_REPORT.md](../results/pact_wp17/dir_a/DIR_A_REPORT.md) · [figA](../results/pact_wp17/dir_a/figA_stopping_mechanism.png) |
| **Direction B 分配价值** | 冻结 Random-K 混合对照 (`20` 种子) + `PrefixAlloc` / `PromptRouter` / `ReASC_LTT` + 分层打乱 + 前缀分位转移 | 仅基于 `K4` 前缀分位，Q4 高分歧池 `K4→K8` 净增 `+13.33` 至 `+58.00pp`（Q1/Q2 约 `-2.86..+0.00pp`）；层内打乱匹配价值在 `Math-710 @ 0.65x, α=0.10` 达 **`+13.96pp`**、`GPQA` **`+16.03pp`**；头对头在 `GPQA @ 0.85x, α=0.15` 显著胜出 (`+7.07 [+2.0,+13.1]`)，**但**在同域窄难度数学反例上 `Random-K` 与 `ReASC_LTT` 追平或领先（详见 §4） | [DIR_B_REPORT.md](../results/pact_wp17/dir_b/DIR_B_REPORT.md) · [figB](../results/pact_wp17/dir_b/figB_allocation_value.png) |
| **Direction C 风险认证** | 理论二项通过率 + `Math-710`/`GPQA` 重采样 (`N=50..1600`) + 三因素剥离 (`M`, 曲线形状, `FST`) | `Hard-201` 理论模型精确预示留出 `Math-710` 认证曲线，解释 `N=50→400` 排名翻转（`0.65x, α=0.10` 下 `Full-PACT` 通过率 `0.0%→10.0%→55.8%→100.0%`, C100 `0.00→6.65→35.57→69.30`）；`GPQA α=0.15` 将 `M=40→220` 导致 C100 `89.90→76.77`；`T5` 据此分层规划 `Math_Omni_Disjoint (N_cal=250)` 与合并检验 (`N_eval=650`) | [DIR_C_REPORT.md](../results/pact_wp17/dir_c/DIR_C_REPORT.md) · [figC](../results/pact_wp17/dir_c/figC_certification_phase.png) |
| **Direction D 前缀预测** | `LODO/LOGO/LOVO` 逐项特征消融 (`12` 域) + 13 对相似前缀分化导出 + 等总 Pilot 预算悔值曲线 (`N_trace=64..256`) | 全因果分解+前缀 `S4` 取得最低 OOD **MAE `6.48pp`**（科学任务由 `21.42→9.90pp`, Conformal 90%-PI `81.2%`）；但仅 `N_trace=64` 时 `K4 Selector` 悔值 `0.54pp` 低于等成本 Direct K=8 (`2.55pp`)，当 **`N_trace>=128` 时反超失利**（详见 §4） | [DIR_D_REPORT.md](../results/pact_wp17/dir_d/DIR_D_REPORT.md) · [figD](../results/pact_wp17/dir_d/figD_prefix_prediction.png) |
| **Direction E 吞吐与调度** | `B3 v3` 36 题全真延迟重放 + `N×C` 网格扫掠 (`100%` 无损一致) + **`B1_New140` 剩余 `36` 题全新随机在线交叉 (`C∈{4,8}`)** | 精准复现 `B3 v3` 在 `C=8` 从 `+60.03%` 逆转至 `-13.36%` 的同步屏障效应；新时段实机验证 **`ProblemAsync_SlotSteal`** 在保持完全相同决策流下将 **`C=8` 加速由 `TierSync_Block6` 的 `-42.97%`（利用率 `24.4%`）逆转为 `+52.10%`（利用率 `78.5%`, `31.82` vs `20.92` prob/h, 省 `34.0%` token）**，`C=4` 达 `+54.74%`（省 `75.7%` token） | [DIR_E_REPORT.md](../results/pact_wp17/dir_e/DIR_E_REPORT.md) · [DIR_E_LIVE_CROSSOVER.md](../results/pact_wp17/dir_e/DIR_E_LIVE_CROSSOVER.md) · [figE](../results/pact_wp17/dir_e/figE_throughput_crossover.png) |
| **B3+D3 补充在线重采** | `42` 道边界与匹配对题 (`B3=30, D3=13对`) 固定 `K=4` 前缀 + `2` 次全新在线后缀 (`K=4..8`) + BF16 PRM 重算 | **B3**: 高分歧续算真增益 **`+6.67pp`** (`95% CI [+0.00, +15.00]`, 缓存单次 `+10.00pp`, 拒答转对 `6.67%` vs 转错 `13.33%`)；**D3 ANOVA**: 同题后缀随机噪声占 **`28.0%`** (`Y_K8`) / **`28.6%`** (`S8_shr`)，题间可复现信号占 **`72.0%` / `71.4%`**；13 对相似前缀分化对在未见新后缀中仍复现 **`+57.69pp`** (`73.1%` vs `15.4%`) 稳定差 | [B3D3_RESAMPLE_REPORT.md](../results/pact_wp17/live_b3d3_resample/B3D3_RESAMPLE_REPORT.md) · [figB3D3](../results/pact_wp17/live_b3d3_resample/fig_b3d3_suffix_variance.png) |

---

## 3. Track 2 / T9 六个 Batch 冻结独立验证总账（M=12, δ=0.10, 已全部清理重算）

> **T5 协议变更与执行环境透明记录**：[wp17_t5_protocol_lock.json](../results/pact_wp17/wp17_t5_protocol_lock.json) 于 `2026-12-13T14:34Z` 锁定后未经任何目标集调参或事后校准；因服务商配额耗尽及 Colab `transformers 5.24.1` 兼容性故障，在零改变超参/网格的前提下作了三项工程等价替代并如实存档：(1) Batch 5/6 在采前将 `Qwen3.6-35B-A3B` 替换为 `glm-5.3-flash` 并由 T5 重锁确认（Batch 5 `250/250/500`, `K32` `30+30` 题）；(2) Batch 6 (`K32_Extension`) 在 Sophnet `SO_1..11` 用尽后于最后 175/1,440 条切换 TokenRhythm `JIYUAN` 同款 `glm-5.3`；(3) 全量双 PRM 评分迁至 AutoDL `A100-PCIE-40GB` 纯 BF16 (`transformers==4.51.3`) 完成。

### 3.1 Batch 1–5 跨领域/跨模型/同构/跨验证器对照 (`0.75x` 预算, `α=0.15`, 检查点 `2→4→6→8`)

| Batch | 队列 & 验证器 | 模型组合 | `N_cal (RK独立) / N_eval` | Raw Acc (%) | Full-PACT / RK(独立) / RK(均权全Cal) | Δ vs RK(独立) [95% CI] | 分层打乱 Δ | 判定 | `C_V−C_S` 停机差 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B5** | `Math_Omni_Disjoint_QwenPRM` | `DS-V4.1 + glm-5.3` | `250 (125) / 250` | `79.60` | **78.00** / 75.60 / 74.40 | `+2.40 [+0.4,+4.8]` (`p=0.043`) | `+3.00` | `PACT_POSITIVE_SMALL` | `+14.12pp` |
| **B5-Alt** | `Math_Omni_Disjoint_AltLlamaPRM` | 同上 (Llama3.1-8B-PRM) | `250 (125) / 250` | `79.20` | **72.00** / 39.60 / 68.00 | **`+32.40 [+26.8,+38.0]`** | `+6.84` | **`PACT_SUPERIOR_MDE`** | `+22.01pp` |
| **B4** | `Homogeneous_Qwen36_35B` | `Qwen3.6-35B` 同构 `8x` | `100 (50) / 100` | `86.00` | `0.00` / `0.00` / `0.00` (`UNCERTIFIED_RISK`) | `+0.00 [+0.0,+0.0]` | `None` | `BOTH_INFEASIBLE` | `+3.82pp` |
| **B3** | `CrossModel_GLM53_MiniMaxM31` | `glm-5.3 + MiniMax-M3.1` | `100 (50) / 100` | `81.00` | **76.00** / 63.00 / 70.00 | **`+13.00 [+7.0,+20.0]`** | `+11.25` | **`PACT_SUPERIOR_MDE`** | `+11.72pp` |
| **B1** | `Open_MultiHop_QA_Hotpot` | `DS-V4.1 + Qwen3.6` + GenVer | `100 (50) / 100` | `68.00` | `0.00` / `0.00` / `0.00` (`UNCERTIFIED_RISK`) | `+0.00 [+0.0,+0.0]` | `None` | `BOTH_INFEASIBLE` | **`-1.61pp`** |
| **B2** | `Science_MCQ_MMLU_Pro` | `DS-V4.1 + Qwen3.6` + QwenPRM | `100 (50) / 100` | `95.00` | **79.00** / `0.00` / `72.00` | **`+79.00 [+71.0,+87.0]`** | `+8.90` | `ONLY_PACT_FEASIBLE` | `+2.03pp` |
| **Meta** | **`Pooled_5Cohorts_Meta`** | 5 独立队列合并 | `total eval=650` | - | **53.85** / 38.77 / 50.46 | **`+15.08 [+12.2,+18.0]`** | - | **`PACT_SUPERIOR_MDE`** (`MDE80=4.66`) | - |

- **严格档 (`α=0.10`, 5 队列合并 `N_eval=650`)**：在 `0.55x / 0.65x / 0.75x / 0.85x / unconstrained` 全档下，互斥 `Random-K (独立)` 与 `均权全 Cal` 均因小样本认证界几乎崩溃（`0.00 / 6.92`），而 `Full-PACT` 在 `0.65x..unconstrained` 均达成 **`27.54` C100**（`ONLY_PACT_FEASIBLE`, `Δ vs RK_indep = +27.54 [+24.3,+30.9]`, `vs RK_unif = +20.62 [+17.7,+23.8]`；`0.55x` `19.08` vs `0.00`）。
- **合并 vs `均权全 Cal` (`0.65x / 0.75x / 0.85x, α=0.15`, `N_eval=650`)**：`Full-PACT` (`53.85`) 仍以 **`+3.38 pp [+2.0, +4.8]` (`p<0.001998`)** 显著高于零调参全校准量 `Random-K (Uniform)` (`50.46`)，同时在 `Math_Omni_Disjoint_QwenPRM @ 0.65x` 测得 `78.00 vs 74.80` (`+3.20 [+0.8,+6.0], p=0.0070`, 超实用 `3.00pp` 但低于 80% 功效 `7.51pp` -> `PACT_POSITIVE_SMALL`)，而在 `CrossModel @ 0.55x/0.65x`（`+11.00 / +7.00`, `p<0.003`）、`CrossModel @ ≥0.75x`（`+13.00 >= 11.88pp`）与 `Science_MCQ @ 0.55x/0.85x`（`+22.00 / +17.00 >= 11.88pp`）均显著占优。
- **`C=8` 队列重放验证（Stage 2 全 6 组真实轨迹延迟）**：`TierSync_Block6` 在全部 6 组加速均为负（`-1.42%` 至 `-48.32%`），而 `ProblemAsync_SlotSteal` 全部逆转为正加速（**`+23.27%` 至 `+99.55%`**，槽利用率 **`94.32%–98.14%`**）。

### 3.2 Batch 6 (`K32_Extension`: `K=2 → 4 → 8 → 16 → 32`, 二进检查点)

| 组别 (`N=30/组`) | `K` | Raw Maj Acc (%) | Raw HasAns (%) | Full-K Gate Acc (%) | Full-K C100 | Full-PACT C100 | Exact-Stop Tok / Full Tok | `(C_V - C_S)/C_H` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `High_ROI_HardMath` | `2 → 4 → 8 → 16 → 32` | `63.3 → 70.0 → 70.0 → 73.3 → 76.7` | `76.7 → 100.0` | `16.7 → 40.0 → 36.7 → 46.7 → 50.0` | `16.7 → 36.7 → 33.3 → 40.0 → 43.3` | **`16.7 → 36.7 → 40.0 → 43.3 → 46.7`** | `26k/26k → 321k/415k` (`PACT: 225k`) | `+0.0 → +33.0 → +23.8 → +20.5 → +22.8pp` |
| `Low_ROI_EasyMath` | `2 → 4 → 8 → 16 → 32` | `86.7 → 86.7 → 86.7 → 90.0 → 90.0` | `100.0` | `13.3 → 56.7 → 66.7 → 70.0 → 73.3` | `13.3 → 56.7 → 63.3 → 66.7 → 70.0` | **`13.3 → 56.7 → 63.3 → 70.0 → 73.3`** | `3.9k/3.9k → 60.9k/61.2k` (`PACT: 34.4k`) | `+0.0 → +18.9 → +12.1 → +0.47 → +0.51pp` |

机制解耦清晰：在 `High-ROI HardMath` 上，追加推理不仅持续提高无门控 `Raw Maj Acc`（`+13.34pp`）与回答覆盖率（`76.7%→100%`），且即使到 `K=32` 高等待停机差（`+22.76pp`）与 `Full-PACT` 领先优势（`46.67` vs `43.33`, 省 `45.8%` token）仍未退化；而在 `Low-ROI EasyMath` 上，`Raw Maj Acc` 自 `K=2`（`86.7%`）即已基本饱和，后续主要推高收缩信心分跨过门槛（`Full-K C100 13.3→70.0%`），`K>=16` 后 `C_V − C_S` 趋近于零（`+0.47 / +0.51pp`）。详见 [STAGE2_CONFIRMATORY_REPORT.md](../results/pact_wp17/stage2_confirmatory/STAGE2_CONFIRMATORY_REPORT.md)。

---

## 4. 明确保留的负结果、未决假设与强基线反例

WP-17 不隐瞒任何不利于主推方案的证据，全部保留如下：

1. **窄难度/同域静态数学上的 `Random-K Mixture` 与 `ReASC_LTT` 强基线反例（Dir B）**：在 `Math-710_DevHard201` 与 `Pooled-Math-911` 上，若采用独立优化的固定随机 K 混合策略，于 `0.55x/0.65x @ α=0.10` 反胜或平于 `Full-PACT`（`72.96 vs 0.00`, `77.18 vs 72.96 [-6.5,-2.3]`, `64.25 vs 33.11 [-35.5,-26.8]`）；在 `α=0.15` 宽松档，`ReASC_LTT` (`83.94 / 82.68`) 略高于 `Full-PACT` (`82.82 / 80.70`)。
2. **`Math_Omni_Disjoint_AltLlamaPRM @ 0.55x` 反例（Stage 2）**：在极紧 `0.55x` 预算下，`Full-PACT` 于校准集无法压进上限（`CAL_BUDGET_INFEASIBLE` -> `0.00`），而 `Random-K (独立)` 通过先验混用 `K=2, 4` 保持认证可行并取得 **`61.60` (`α=0.10`) / `70.00` (`α=0.15`)**（`ONLY_RANDOM_FEASIBLE`）；在 `0.65x / 0.85x @ α=0.15` 两者落入预设等效区间 `[-2.0,+2.0]`（`72.00 vs 71.20/71.60`, `EQUIVALENT_IN_BAND`）。
3. **宽松预算高严风险下无约束 `Exact-Stop` 精度占优反例（Stage 2 Batch 5 & Batch 2）**：在 `Math_Omni_Disjoint_QwenPRM @ ≥0.75x, α=0.10`，允许更多预算后 `Exact-Stop`（`66.00 @ 0.75x`, `74.80 @ ≥0.85x`）明显高于激进早答 `Full-PACT`（`49.60`）；在 `Science_MCQ @ unconstrained, α=0.10` 同见 `62.00 vs 55.00`。
4. **开放域多跳问答通用校验器失效（Batch 1, `Open_MultiHop_QA_Hotpot`）**：修正提示词完整问题后，`DeepSeek-V4.1` 通用评分器仍缺乏区分错题的能力（对题均值 `0.8836` vs 错题 `0.8561`，错题 `>=0.85` 高达 `75.5%`），导致最小 `UCB=0.299 > 0.15`、三臂全拒答（`0.00`, `BOTH_INFEASIBLE`）且 `C_V − C_S = -1.61pp`（证明多跳非数值问答上直接套用通用 LLM 置信打分无法满足选择性风险认证）。
5. **小样本同构 `N_cal=100` 认证卡死边界（Batch 4, `Homogeneous_Qwen36_35B`）**：尽管 Qwen-PRM 对正确与错误轨迹有清晰分离（`0.7043` vs `0.5284`），且原始正确率达 `86.0%`，但在 `N_cal=100` 下 `Full-PACT` 最小 `UCB=0.168 > 0.15` 无法认证（`0.00`），`Exact-Stop` 亦仅在无预算上限 (`0.86x`) 勉强认证 (`47.00`)，所有 `<=0.85x` 档全军覆没，实证印证了 Direction C 预测的 `N<=200` 有限样本峭壁。
6. **`K<=4` 策略选择器中等样本量反超失败（Dir D）**：当 Pilot 总轨迹预算 `>=128`（即 `N_k4>=32` 对 `N_k8>=16`）时，LODO 训练的 `K4_Forecast_Selector` 不仅策略悔值（`1.89 / 3.23 / 1.54pp`）与预算超支率（`8.3%–11.9%`）均劣于等成本 `Direct K=8`（`0.54 / 0.73 / 0.82pp`）和静态 `Always_Full_PACT`（`0.49pp`），表明由于约 `28%` 不可约后缀方差存在，线性前缀预测尚不足以替代直接全长小样本 Pilot 选优（除非预算极紧如 `N_trace=64`）。
7. **极高并发或极小批下异步加速衰减（Dir E）**：当 `C=16, N=36` 时，即便完全移除同步屏障的 `ProblemAsync_SlotSteal` 吞吐仍落至 `-7.0%`（利用率 `41.3%`），因批判路径上少数最慢题目的串行 `K` 步长尾延迟限制了槽位并行度（除非批大小 `N` 随 `C` 同步扩大）。

---

## 5. 科学假设逐项结题判定总表

| 假设编号 | 原始科学假设 | 结题状态 | 判定依据与界定条件 |
| :--- | :--- | :---: | :--- |
| **H-A1** | 选择门与赢家锁定时刻分离，且 `Exact-Stop` 与 `C_V−C_S` 逐段分解恒等式严格无失配 | **Supported** | Round 0 + WP-16 110,240 组 + Dir A 16,640 组误差严格 `0.0`；低门槛/平局/重聚类/分数更新 4 类边界反例全验通过 |
| **H-A2** | 匹配终层覆盖率 `q` 后，净节省差 `C_V−C_S` 仍由前缀锁定/门槛状态决定正负分化，并非仅由 `q` 决定 | **Supported** | Dir A 控制 `q≈0.70/0.85` 仍保持正负分离；LODO `Prefix_Decomp_K4` 命中 `79.66%` / MAE `5.03pp` 均优于 `Cov_Only`（极高/极低覆盖极端区 `Cov_Only` 已占主，中高覆盖区 `0.65–0.90` 必须用前缀结构解释） |
| **H-B1** | 预算/风险约束下，按前缀自适应分配 `K` (`Full-PACT`) 稳定优于预冻结随机 `Random-K` 混合 | **Conditioned / Partially Supported** | **支持面**：跨任务/跨模型/合并盲测与紧风险下成立（Stage 2 五队列合并 `+15.08 [+12.2,+18.0]` @ `0.75x α=0.15`、相对零调参均匀 `Random-K` 仍 `+3.38 [+2.0,+4.8]`、`α=0.10` `+27.54`；`AltLlamaPRM +32.40`, `CrossModel +13.00`, `GPQA +7.07`）。**受挑战面**：窄难度同域数学（Dir B `-4.23 / -31.14`）及 Alt-PRM 极紧 `0.55x` (`ONLY_RANDOM_FEASIBLE`) 下不成立。**未决面**：`Math_Omni_Disjoint_QwenPRM @ 0.75x/0.65x` 虽显著正 (`+2.40/+3.20, p<=0.043`)，但在 `N_eval=250` (`MDE80=7.51pp`) 下属单队列功效不足 (`PACT_POSITIVE_SMALL`) |
| **H-B2** | 保持层内预算分布不变，打乱“题目-算力匹配关系”会导致 C100 显著下降 | **Supported** | Dir B 层内打乱损失 `Math-710 +13.96pp`, `GPQA +16.03pp`, `Pooled-Math +6.02pp`；Stage 2 修复检查点一致性后仍全为正降幅：`QwenPRM 0.65x +3.00pp` (`0.10` 档 `+14.50pp`), `AltLlamaPRM +6.84pp`, `CrossModel +11.25pp`, `Science +8.90pp` |
| **H-B3** | 高分歧 `K=4` 前缀真实存在正向续算边际收益，非纯事后挑选偏差 | **Supported (Attenuated)** | `B3` 全新独立后缀实测净增益 **`+6.67pp [0.00, +15.00]`**（较缓存 `+10.00pp` 有温和回归，证实存在正边际价值的同时拒答转错 `13.33%` 限制了净幅度） |
| **H-C1** | 有限样本 Clopper–Pearson 认证边界可由 `(N, q, r, M, δ)` 理论预测并解释策略排名翻转 | **Supported** | Dir C 开发集 `Hard-201` 参数准确预报留出 `Math-710` 扩样解锁斜率及 `Full-PACT / ReASC / DualThr` 排名演化；Stage 2 中 `N=50` 互斥 `Random-K`、`N=100` `Homogeneous` 崩塌均精确落入理论阈值临界区 |
| **H-D1** | 仅凭 `K<=4` 富特征分解模型可零样本/OOD 预测未见域停止成本与科学正负转向 | **Supported** | Dir D `S4` 取得 `12` 个 LODO/LOGO/LOVO 域最低 MAE (`6.48pp`)，科学任务 `GPQA` MAE 由 `21.42→9.90pp` |
| **H-D2** | 基于 `K<=4` 预测的选策器能以更低等总 Pilot 成本降低策略悔值 | **Challenged (N≥128)** | 仅 `64` 条极端小预算下略优（`0.54 vs 2.55pp`），一旦 `N_trace>=128` 即败给等成本 `Direct K=8` 与 `Always_Full_PACT`（`1.54–3.23pp` vs `0.49–0.82pp`）且超支率 `8.3%–11.9%` |
| **H-D3** | 同前缀下后续分化可拆分为可复现题目隐因子与不可约后缀随机性 | **Supported** | ANOVA 与配对重采将 `28.0%–28.6%` 归因于不可约后缀随机性，而 **`71.4%–72.0%`** 为稳定可复现题间因子，未见独立后缀复现 `+57.69pp` 差距 |
| **H-E1** | `TierSync` 同步屏障是高并发吞吐逆转主因，`ProblemAsync_SlotSteal` 异步改造可将 `C=8` 从负加速翻正 | **Supported** | 队列回放与独立盲时在线交叉均实证：`C=8` 从 **`-42.97%`（Block-6, 24.4% util）** 逆转为 **`+52.10%`（Async, 78.5% util）**；Stage 2 6 组重放全线从 `-1.4%..-48.3%` 翻正至 **`+23.3%..+99.6%`** |
| **H-E2** | 只要批大小随并发不足，极大并发 `C>=16` 下异步调度仍受长尾串行约束 | **Supported** | `N=36, C=16` 下所有调度器加速皆负（`-7.0%..-60.8%`），`N=72` 扩批可推高 `C=8` 异步吞吐至 `+58.7%–+73.2%` |
| **H-S2-QA** | 开放域多跳问答（HotpotQA）在补充全文上下文后通用校验器可支撑选择性认证 | **Challenged / Refuted** | 修正题目丢失后全量重评验证：通用 LLM Judge 错对分数高度重叠（`0.8836 vs 0.8561`），无法控制选择性风险（最小 `UCB=29.9%`），全策略触发安全全拒答 (`0.00`) |

---

## 6. 离线复现、代码检查与产物完整性声明

1. **全量离线零外部依赖复现入口**（在 `D:\project\RiCL-woDAG-v2` 根目录执行，`0` API / `0` GPU）：
   - `.\.venv\Scripts\python.exe -B scripts\run_wp17_round0.py`
   - `.\.venv\Scripts\python.exe -B scripts\run_wp17_dir_a.py`
   - `.\.venv\Scripts\python.exe -B scripts\run_wp17_dir_b.py`
   - `.\.venv\Scripts\python.exe -B scripts\run_wp17_dir_c.py`
   - `.\.venv\Scripts\python.exe -B scripts\run_wp17_dir_d.py`
   - `.\.venv\Scripts\python.exe -B scripts\run_wp17_dir_e.py`
   - `.\.venv\Scripts\python.exe -B scripts\run_wp17_stage2_eval.py`
   - `.\.venv\Scripts\python.exe -B scripts\colab_l4_prm_service.py --self-test`
2. **完整校验记录（已全部通过）**：
   - 全库单元测试：`.\.venv\Scripts\python.exe -B -m pytest -q` -> **`102 passed, 7 warnings in 24.09s`**（含全部 WP-17 离线与边界单测，0 failed / 0 skipped）。
   - 代码风格：`.\.venv\Scripts\python.exe -m ruff check scripts\wp17_common.py scripts\run_wp17_*.py scripts\build_wp17_stage2_datasets.py tests\test_wp17_*.py scripts\colab_l4_prm_service.py` -> **`All checks passed!`**。
   - 保护与安全审计：`results/track2-frozen200/` `git status` 为空（严格只读未动）；已删除 8 份中间态 `.bak/.partial_api_bak` 冗余文件；全仓密钥/口令正则扫描 `0` 命中；Colab 运行时已释放、AutoDL 临时 SSH 密钥已清理。
