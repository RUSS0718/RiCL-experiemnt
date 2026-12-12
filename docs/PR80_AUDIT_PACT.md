# PACT · PR #80 → WP-16 完整审计闭环与确认性复验总账

2026-12-12 · 依据仓库基线 [PR #80 · f7b2e6e](https://github.com/RUSS0718/RiCL-experiemnt/pull/80) 与 [Issue #81](https://github.com/RUSS0718/RiCL-experiemnt/issues/81) · WP-16 全量复现报告 [PACT_WP16_REPORT.md](../results/pact_wp16/PACT_WP16_REPORT.md) · [论文主张](PAPER_STORY_PACT.md) · [方法与证明](METHOD_ALIGNMENT_PACT.md)

---

## 1. 审计闭环总表（Issue #81 → WP-16 逐项落实）

WP-16 已将 PR #80 审视提出的全部统计协议、预注册锁与对比公平性问题逐一在代码、不可变锁文件与全量确认性套件中落实闭环：

| 科学 / 审计议题 | PR #80 审查发现与风险点 | WP-16 代码与协议级落实 | 验证后最终实证结论 |
| :--- | :--- | :--- | :--- |
| **1. 预注册锁防覆写与口径统一** | `run_pact_p0_frontier.py` 可重覆写锁；`eval_pact_p1_blind120.py` 表头硬编码 `Tri248_m1.0` | 新建不可变锁 [wp16_protocol_lock.json](../results/pact_wp16/wp16_protocol_lock.json)（`WP-16-v1`）；`run_pact_p0_frontier.py` 新增默认防覆写保护（需显式 `--overwrite-lock`）；`eval_pact_p1_blind120.py` 改为动态 `{locked}` 表头 | `Pooled-Math-911` 与全部源池均按统一锁定主次配对、网格与回退策略一次执行 |
| **2. 数据独立性与匿名可复现缓存** | 跨池拼接存在共用题目与 `Hard-201` 本机绝对路径依赖 | 新建跨 8 源池 **1,109 题** SHA-256 指纹去重清单 [cohort_dedup_manifest.json](../results/pact_wp16/cohort_dedup_manifest.json)；随仓打包匿名化缓存 [hard201_oof_cache/](../results/pact_wp16/hard201_oof_cache/SHA256SUMS.json) 及便携解析逻辑 | 8 源池 **`1,109` 题实现 `0` GID 重合、`0` 完全重复、`0` 近重复（`>=0.97`）**；`audit_pact_pr80.py --hard201` 零外部路径直接通过 |
| **3. 终层精确停止通用性与净收益** | 需要跨拓扑、跨模型与真实验证开销的全面精确性与净节省检验 | [wp16_evaluators.py](../scripts/wp16_evaluators.py) 实现 `Exact-Stop` 与 `Corollary 1c/1d` 审计；纳入 RTX 4080S `187.5 ms/trace` 实测 PRM 延迟 | `110,240` 组检验 **`0` 失配**；`Exact-Stop` 节省 **`24.93%`**（Math）与 **`43.74%`**（GPQA），计入验证器延迟仍净省 **`22.57%–43.61%`** |
| **4. 对称风险认证与自适应早答净值** | 对照臂此前未同等解锁早拒，无证偶见继续跑流且 `1.01` 阈值/零接受处理不统一 | 联合 `M=80` Bonferroni、`Bonf_Fixed40` 固定网格、双方自由零成本回退、`n_acc=0` 严格记 `NA`，并头对头接入 `ESC/ASC/ReASC/DualThr` LTT 版本 | **无约束 $\alpha=0.10$** `Exact-Stop` `77.63` vs `Full-PACT` `70.18` C100；**预算受限 `0.65x`** `Full-PACT` 领先 **`+18.64/+27.41/+30.70` C100（$p<0.001$）**；`GPQA` 胜过所有现代基线 |
| **5. 三轴功效分解与跨域部署可预测性** | 收缩超参优势受多重检验与网格密度耦合影响；缺未见域预先抉择依据 | `P0-C` 三轴正交消融 + `P2-A` `K<=4` 因果分解预测 `2→4→6→8` 成本 + `P2-B` `378` LODO 情景三选一结构化选择器 | 正交拆解出 `Shrink_m1` 形状红利与 `Split_FST_Fixed40` 功效恢复；`P2-A` MAE **`7.85 pp`** 最优；`P2-B` 将静态策略 `44–47 pp` 后悔降至 **`0.71 pp`**（加 pilot **`0.49 pp`**） |

---

## 2. PR #80 历史快照与实验承诺还原

为保障完整审计可追溯性，以下保留对基准分支 [PR #80 · f7b2e6e](https://github.com/RUSS0718/RiCL-experiemnt/commit/f7b2e6e08e97b4da6e1a40ac050d8e6f80be11c4) 原始文件的核查记录与 WP-16 修复对照：

1. **原始锁与配置谱系**：PR #80 锁文件 [preregistration_lock_certified_pact.json](../results/pact_p0_frontier/preregistration_lock_certified_pact.json) 记录 `CertPACT_Tri2468_m0.5`（主端点 `0.05/0.10/0.15`；60/60 分池下 `P1` 三档全拒答，`B1` 改报 `Tri248_m1.0`，`B3 v2` 使用运行点 `τ=0.6368, m=1.0`）。WP-16 已新增显式 `--overwrite-lock` 守卫修复 [run_pact_p0_frontier.py](../scripts/run_pact_p0_frontier.py) 的覆写隐患，并修复 [eval_pact_p1_blind120.py](../scripts/eval_pact_p1_blind120.py#L347) 的动态表头；同时在 WP-16 中改用严格静态锁定的 `WP-16-v1` 进行确认性全量检验。
2. **题池谱系依赖显式建图**：历史拼接池（如 `BeyondAIME-100 ⊂ Hard-201`、`BlindMath-220 = BlindDeepMath-100 ∪ P1_Blind120`、`BlindOmniCert-260 = P1_Blind120 ∪ B1_New140`、`B3_v2_Live30 ⊂ P1_Blind120` 及共享题目更换生成器/验证器的 `DS_GLM_frozen200` / `Llama_frozen200`）已在 [cohort_dedup_manifest.json](../results/pact_wp16/cohort_dedup_manifest.json) 中显式声明全部 `known_cohort_dependency_edges`；8 个源池在去重后合并成无泄漏主数学汇总池 `Pooled-Math-911` 与独立科学验证集 `GPQA-Diamond (198)`。
3. **Hard-201 便携化闭环**：早期依赖绝对本地路径的元数据和 OOF 分数已脱敏提取至 [hard201_oof_cache/](../results/pact_wp16/hard201_oof_cache/SHA256SUMS.json)（不含原始题目文本，另配 [hard201_prompt_fingerprints_sha256.json](../results/pact_wp16/hard201_oof_cache/hard201_prompt_fingerprints_sha256.json) 供跨池近重审计），[run_pact_upgrade_suite.py](../scripts/run_pact_upgrade_suite.py) 优先读取环境变量与仓库内便携缓存。

---

## 3. PR #80 历史套件全表复核台账

下表为 PR #80 各遗留报告全量格点的方向统计汇总（`pp` 为百分点；完整描述含失败与全拒答格点）：

| 历史比较套件 | 格数 | 正 / 平 / 负 | 中位数 pp | 最小到最大 pp | 审计注记与后续修正 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `E1` 收缩对未收缩 (`m=1 vs m=0`) | 21 | 19 / 2 / 0 | +20.38 | 0 到 +78.88 | WP-16 `P0-C` 在严格固定 `M=40` 终层门槛下完成正交复验 |
| `E1` 收缩对 `Mono10` (`M=220`) | 21 | 15 / 1 / 5 | +3.48 | −5.09 到 +85.46 | 分离了自由度增大带来的 $\delta/220$ Bonferroni 惩罚 |
| `E1` 收缩对加法惩罚 (`Add_SqrtK`) | 21 | 15 / 1 / 5 | +1.26 | −23.77 到 +34.98 | `Pooled-Math-911` 上 `Shrink_m1` 在 $\alpha=0.08/0.10$ 优于 `Add_SqrtK` (`+14.70/+9.43` C100) |
| `Tier A` 主表 `248 TPCS` 对同评分器 | 55 | 17 / 26 / 12 | 0 | −22.91 到 +4.91 | WP-16 修复空集回退与对称早拒后按联合 `M=80` 重建相图 |
| `B2` 同构 `Add` 对同评分器 | 26 | 19 / 2 / 5 | +3.08 | −3.95 到 +16.43 | `P1` 统一在 `Homo DS/Q38/GLM 1→2→4` 下扩展对现代停止器对比 |
| `B2` 同构 `TPCS` 对同评分器 | 26 | 12 / 3 / 11 | 0 | −7.05 到 +31.81 | 验证跨尺度收缩机制超越异构双模型组合的普适性 |

---

## 4. 历史运行点机制回放与 B3 v2 实证对账

以下三项可通过 [audit_pact_pr80.py](../scripts/audit_pact_pr80.py) 离线零成本一键复现，用于解析固定运行点下的逐路径微观机制：

### 4.1 固定 B3 运行点 (`τ=0.6368, m=1`) 四臂与四检查点回放（P1 120 题 & 140-New 140 题）

| 回放维度 | 池 & 调度 | `Terminal` / `VoteLock` | `Exact-Stop` 节省 | `Full-PACT` 节省 | `Terminal → PACT` 风险 / 新增(错) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 原序三层 (`2→4→8`) | `P1_Blind120` | 74 / 11 (169,160 tok) | **24.45%** (仅早拒) | **49.23%** (两者并用) | 14.86% → 17.11% / +2 (2) |
| 原序三层 (`2→4→8`) | `B1_New140` | 111 / 6 (108,878 tok) | **15.51%** (仅早拒) | **51.96%** (两者并用) | 5.41% → 7.83% / +4 (3) |
| 原序四层 (`2→4→6→8`) | `P1_Blind120` | `VoteLock` 15.96% | **30.79%** (48满跑/25+13拒/34答) | **51.69%** | 14.86% → 17.95% / +4 (3) |
| 原序四层 (`2→4→6→8`) | `B1_New140` | `VoteLock` 18.71% | **22.74%** (56满跑/14+5拒/65答) | **54.46%** | 5.41% → 9.40% / +6 (5) |

在共同接受题上，上述两组均保持 **0 题对错翻转**；组内 `100` 次顺序随机排列亦维持 **0 决策失配**（详见 [pact_terminal_audit.py](../scripts/pact_terminal_audit.py)）。

### 4.2 Hard-201 机制敏感性（100 cal / 101 eval, 100 perms, `audit_pact_pr80.py --hard201`）
在 `Hard-201` 上将无证设为空费用零生成且对称放开对照臂早拒后，$\alpha=0.10$ 相对 `Exact-Stop` 前沿的包络差从 `+4.91` 收窄至 `+1.26 pp`（95% CI `[−0.12, +2.93]`），PACT 内部剪枝单算节省 `17.58%`（`73,774 → 60,807` tok）；而将同 40 点检验阈值从 $\delta/40$ 收紧到 $\delta/220$ 会直接使 $\alpha=0.10$ 覆盖率由 `49.40%` 归零，精确定位了自由度与功效之间的张力。

### 4.3 B3 v2 线上三臂并发实录对账（30 题, 8 并发槽, `τ=0.6368, m=1`）
来自 [pact_b3_v2_report.json](../results/pact_b3_v2_batch_throughput/pact_b3_v2_report.json) 与 WP-16 `p1_b3v2_live_reconciliation` 的精准核算：
- **请求与 token**：`Fixed-K8` `240` 次调用 / `4,479,790` tok；`CertPACT` `114` 次调用（13 题 K2 早答、8 题 K4 早答、4 题 K4 早拒、5 题 K8 拒答，`logged_trace_retries=0`）/ `2,295,934` tok（比 `K8` 省 **`48.75%`**、比 `K4` `2,146,813` tok 高 `+6.95%`）。
- **时延与吞吐**：`CertPACT` P50 延迟较 `K4` 降 **`30.0%`**（`730.81s` vs `1,043.55s` vs `K8 2,488.25s`），总 makespan `4,112.12s`（vs `K8 4,660.32s` / `K4 2,480.23s`），P95 延迟 `2,044.32s`；PRM HTTP 累计 `161.771s`、GPU 耗时 `88.922s`。
- **等覆盖事后质量对齐**：三臂均取 TPCS 最高 21 题（70% 覆盖）对比时，`CertPACT` 与 `Fixed-K8` 同为 `17/21` 正确（`19.05%` 风险），`Fixed-K4` 为 `16/21`（`23.81%` 风险）。

---

## 5. WP-16 确认性实验总汇与在线规模扩展设计

WP-16 全部五阶段（`P0-A / P0-B / P0-C / P1 / P2`）已在隔离协议锁下全量跑通并持久化于 [PACT_WP16_REPORT.md](../results/pact_wp16/PACT_WP16_REPORT.md) 与 [pact_wp16_report.json](../results/pact_wp16/pact_wp16_report.json)：

1. **`P0-A`（防泄漏防线）**：`8` 源池 **`1,109`** 题 GID 与 SHA-256 指纹审计全部 `0` 冲突；不可变 `WP-16-v1` 锁冻结。
2. **`P0-B`（精确停止与命题验证）**：`110,240` 次路径-阈值核对 **`0` 失配**，`m=1.0` `2→4→8` 可加性 **`0` 违背**，`m=0.5` 反例实证成立（单独节省和 `1000` vs 实测 `600`）；`RISC-Add` 跨 10 组安全界 **`0` 违背**；`Pooled-Math-911` 与 `GPQA-Diamond` 实测 `Exact-Stop` 节省 **`24.93%` / `43.74%`**，计入 GPU PRM 开销后仍净省 **`22.57%–43.61%`**。
3. **`P0-C`（对称联合认证 `M=80` + 正交控制）**：清晰测出 `Pooled-Math-911` 上的自由预算相态（`Exact-Stop` `77.63` vs `Full-PACT` `70.18` C100 @ `0.10`）与有限预算相态（`0.65x Full` 预算下 `Full-PACT` **+18.64 / +27.41 / +30.70 C100, $p<0.001$**）；正交剥离出 `Shrink_m1` 形状优势、多重惩罚敏感性与 `Split_FST_Fixed40` 功效恢复（$\alpha=0.08$ 下 `Full-PACT` `70.18` / `Exact-Stop` `78.73`）。
4. **`P1`（统一 LTT `M=40` 跨科学/模型/现代停止器 + `0.55x–0.85x` 预算约束）**：在未见科学集 `GPQA-Diamond`（`72.73 / 89.90` C100 @ `0.10/0.15`）及切换 `RF_7B / RF_1.5B` PRM 时，`Full-PACT` 与 `Exact-Stop` 稳定通过认证并战胜 `ESC_LTT / ASC_LTT / ReASC_LTT / DualThr_LTT`；进一步施加 `0.55x–0.85x Full` 预算上限后（[PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md](../results/pact_wp16/PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md)），唯有 `Full-PACT` 在跨任务（`GPQA @ 0.15` `89.90 OK`）、换验证器（`RF_7B @ 0.10, 0.65x` `85.00 OK`）与同构迁移（`Homo DS @ 0.65x` `68.20 / 75.22 OK`）下全面保持认证可行并领先。
5. **`P2`（跨域预测与部署决策）**：仅观测 `K<=4` 预测未见 `2→4→6→8` 符号成本差 `Decomp_LODO_Calib` 取得最低 **MAE `7.85 pp`**（识别 `GPQA +32.01% vs +32.50%` 与 `fresh2025 -0.68% vs -13.31%`）；`378` 情景 LODO 三选一结构化选择器 `PACT_StructuredSelector` 取得 **`0.71 pp`** 可行 C100 后悔（`Direct_Pilot_Winner` **`0.49 pp`**），大幅优于静态默认策略（`44.04–46.95 pp`）。

### 5.1 B3 v3 双拉丁方全随机五臂实机并发实测与同步屏障队列消融（已完赛 `36 × 5 = 180` 组实采）

通过 [run_pact_b3_v3_randomized_live.py](../scripts/run_pact_b3_v3_randomized_live.py) 与 [run_pact_b3_v3_modern_arms.py](../scripts/run_pact_b3_v3_modern_arms.py) 在与 B3 v2 完全隔离的 36 道全新 `B1_New140` 题目（6 块、每块按 `45_50/50_55/60_65` 分层、跨 `C∈{4,8}` 配对双 3×3 拉丁方、锁定 `τ=0.6368, m=1.0`、Colab L4 BF16 LoRA-PRM `lora_sha256=af8239b2ecc6...`）上完成全部 5 臂在线实测（`task_errors=0`，详见 [PACT_B3_V3_5ARM_REPORT.md](../results/pact_b3_v3_randomized_live/PACT_B3_V3_5ARM_REPORT.md)）：

| 在线策略臂 (`36` 题) | Makespan ↓ | 吞吐 (题/h) ↑ | Avg K (`调用`) | 计费总 Token (`含废料`) ↓ | 净省 vs `K8` | P50 / P95 | 覆盖 / 已答正确率 / 风险 / C100 | 失败 / 超时 / PRM GPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Full-PACT (2→4→8)`** | **5,438.7s** | **23.83** | 3.39 (`122`) | **1,621,507** (`waste=0`) | **+51.30%** | **190.0s** / 1,080.8s | 80.6% / 89.66% / 10.34% / 72.22 | 0 / 0 / 41.43s |
| **`Exact-Stop (2→4→6→8)`** | 7,796.4s | 16.62 | 6.44 (`232`) | 2,758,337 (`waste=12,438`) | +17.16% | 445.1s / 1,600.8s | 80.6% / 89.66% / 10.34% / 72.22 | 2 / 2 / 71.67s |
| **`ReASC_LTT (2→4→8)`** | **4,327.9s** | **29.94** | 3.06 (`110`) | 1,498,755 (`waste=0`) | +54.99% | 240.9s / 931.4s | 83.3% / **90.00%** / 10.00% / **75.00** | 5 / 4 / 35.38s |
| **`DualThr_LTT (2→4→8)`** | 4,484.6s | 28.90 | 2.94 (`106`) | 1,475,750 (`waste=0`) | +55.68% | 193.8s / **811.1s** | 83.3% / 86.67% / **13.33%** / 72.22 | 0 / 0 / 35.41s |
| **`Fixed-K8 (Selective)`** | 6,666.7s | 19.44 | 8.00 (`288`) | 3,329,779 (`waste=0`) | +0.00% | 556.0s / 1,908.0s | 80.6% / 89.66% / 10.34% / 72.22 | 1 / 1 / 91.08s |

注：`Fixed-K8` 不带选择门时的原始全答正确率（Raw Majority Acc）为 **`80.56%`**（选择门后已答正确率提升至 `89.66%`）。同步屏障离线队列消融（[PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md](../results/pact_wp16/PACT_WP16_MODERN_BUDGET_QUEUE_REPORT.md#part-b-synchronization-barrier-queue-ablation-over-recorded-live-b3-v3-k8-latencies)）进一步复盘了这 `36` 题真实 `K=8` 轨迹在 `C∈{2,4,8,16}` 下的排队演化：`Exact_Stop_2468`（`Avg K=6.17`）在 `C=2/4/8` 满批下均快于 `Fixed-K8`，而小批高频同步屏障推高尾部等待，说明 `Full-PACT` 的首层快速决议才是同时实现高吞吐与省费用的关键。

### 5.2 确认性大样本容量规划表
针对外部新采集更大规模独立验证集的样本规划，严格二项单点功效公式给出如下参考（$q=0.70, r=0.05, \alpha=\delta=0.10$）：

| 独立校准题组数 $N$ | `M=40` 通过率 | `M=80` 通过率 | `M=220` 通过率 |
| :---: | :---: | :---: | :---: |
| `600` | 82.78% | 76.04% | 64.73% |
| `750` | 92.71% | 88.70% | 81.17% |
| `900` | 97.21% | 95.20% | 90.92% |

---

## 6. 核验入口

```powershell
Set-Location 'D:\project\RiCL-woDAG-v2'
.\.venv\Scripts\ruff.exe check scripts/wp16_evaluators.py scripts/wp16_experiments.py scripts/run_pact_wp16_suite.py scripts/run_pact_b3_v3_randomized_live.py scripts/run_pact_b3_v3_modern_arms.py scripts/run_pact_wp16_modern_budget_and_queue.py tests/test_pact_wp16.py
.\.venv\Scripts\python.exe -B -m pytest -q
.\.venv\Scripts\python.exe -B scripts\run_pact_wp16_suite.py --self-test
.\.venv\Scripts\python.exe -B -W ignore::SyntaxWarning scripts\run_pact_wp16_modern_budget_and_queue.py
.\.venv\Scripts\python.exe -B scripts\run_pact_b3_v3_randomized_live.py --dry-run-mock
.\.venv\Scripts\python.exe -B scripts\run_pact_b3_v3_modern_arms.py --dry-run-mock
.\.venv\Scripts\python.exe -B scripts\audit_pact_pr80.py
.\.venv\Scripts\python.exe -B -W ignore::SyntaxWarning scripts\audit_pact_pr80.py --hard201
```
