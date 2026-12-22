[English](README.md) | [简体中文](README_zh.md)

# SharpPar：面向选择性大模型推理的零过冲并行调度

*How much parallelism does early stopping actually allow?*

> **We derive a sharp bound on how many reasoning trajectories can be sampled in parallel without overshooting the serial stopping point. We introduce SharpPar, a prefix-adaptive scheduler that attains this bound at every active prefix.**

自适应与选择性测试时扩展常通过早停规则节省计算——例如等轨迹达成一致（`VoteLock`、`ASC`、`ESC`、`ReASC`、`CISC`），或等选择性拒答门槛判定完成（`Exact-Select`、`Seq-Select`、`Dyadic-Select`）。但把它们直接并行部署会陷入尖锐两难：

- **`Serial-Exact`（逐条串行，`B=1`）：** 零浪费，但墙钟等待极慢（吞吐模型估算下白盒 `AIME 2024–2025` 单组 60 题串行耗时超过 **1 小时**）。
- **`Naive-Batch`（固定批并行，`B=8`）：** 快，但不可撤回的并发请求会越过串行停机点——在 `AIME-Frontier-80` 上导致 **78/80 题（97.5%）过冲、多发 +425 条**；在 `AIME-Frontier-60` 上导致 **57/60 题（95.0%）过冲、多发 +312 条**。

**`SharpPar`** 在每个活跃前缀 $h_k$ 用 **`0.057–0.143 ms`**（`H=8..128` 中位 CPU 耗时）精确求出最大安全并行批大小 `Maximum Safe Batch Size` $b^*(h_k)$，保证：
- 相对 `Serial-Exact` 严格 **`0` 过冲调用、`0` 决策失配**；
- **紧致（Sharp）：** 当 $b^*(h_k) < \min(B, H-k)$ 时，凡多发 **`1`** 条，即存在显式合法后续必然过冲；
- 在所有零过冲在线调度器中精确达到 **动态规划（DP）最少同步轮次**。

---

## 30 秒直觉：为什么能既快又不浪费？

假设每题最多采样 `H = 8` 条轨迹、并发上限 `B = 4`，采用带门槛的选择性多数投票规则 **`Exact-Select`**：领先答案达到 **`T = 5`** 票则提前接受，一旦无人能凑够 `5` 票则提前拒答。

| 当前已观测前缀（深度 `k`） | `Serial-Exact` (`B=1`) | `Naive-Batch` (`B=4`) | **`SharpPar`** (`b* = min(B, d*)`) | 为什么刚好是这个并发数 |
| :--- | :---: | :---: | :---: | :--- |
| 开局空前缀（`k=0`） | 发 `1` 条 | 发 `4` 条 | **发 `4` 条** (`t_min=4, d*=4`) | 哪怕后面 4 条全无效，最早也到 `k=4` 才会早拒。 |
| `A, A, A, A`（`k=4`） | 发 `1` 条 | 发 `4` 条（下条为 `A` 则**过冲 +3**） | **发 `1` 条** (`t_min=5, d*=1`) | 只要再多 1 票 `A` 就凑够 `T=5` 在 `k=5` 接受。 |
| `A, A, B, B`（`k=4`） | 发 `1` 条 | 发 `4` 条（后续 2 条无效则**过冲 +2**） | **发 `2` 条** (`t_min=6, d*=2`) | 哪怕后 2 条全无效，最早在 `k=6` 就会早拒（早于 `k=7` 早答）。 |

---

## 核心思想：极值后缀覆盖与消融层次

在任意活跃前缀 $h_k$ 处，安全前瞻半径 `Safe Lookahead Radius` $d^*(h_k)$ 与最大安全批大小 `Maximum Safe Batch Size` $b^*(h_k)$ 为：

$$d^*(h_k) := \min_{z \in \mathcal Z_{H-k}} \big[T_D(h_k \oplus z) - k\big], \qquad b^*(h_k) := \min\!\big(B,\; d^*(h_k)\big).$$

**Sharp Bound on Overshoot-Free Parallelism** 最非平凡的核心是**极值后缀覆盖（Extremal-Suffix Coverage）**：**SharpPar 将精确零过冲并行调度统一归约为极值停机查询（shared reduction）**，使指数级未来后缀树坍缩为按检查点 $t \in D \cap (k, H]$ 执行统一常数规模 $O(1)$ 的极值探测（总复杂度 $O(|D|)$；累积支持度 $(W_1, W_2)$ 规则族共用同一对闭式探针），并刻画它在何处失效：
1. **极值拒绝探测 $R_{\text{rej}}$：** 虚拟追加 $t - k$ 条零权无效轨迹 $(\text{None}, 0.0)$，探测最早早拒深度；
2. **极值接受探测 $R_{\text{acc}}$：** 虚拟追加 $t - k$ 条领先簇满分轨迹 $(c^*, 1.0)$，探测最早早答/锁赢家深度；
3. **三条失效/零空间边界：** 次席触发规则（单簇单调 $\not\Rightarrow$ 极值覆盖）、非因果全局 `min-max` 归一化（破坏前缀单调性）与块对齐规则（如原版 `ESC-Block` 自适应增益为 `0.0`，而 `ESC-Sliding` 为 `6.20` 轮）。

在选择性累积支持度策略族内，赢家锁定（$D_t$）与选择性达标（$J_t$）解耦，使单步读出最小状态从一维票差 $(k, W_1 - W_2)$ 跃迁为不可约二维统计量 $(k, W_1, W_2)$。但*单步精确并行所需的充分信息，可能不足以支撑跨步精确状态维护*：任意正整数 $L \ge 1$ 的带标签伏击构造证明固定 Top-$L$ 截断与匿名排序直方图均**不充分**，而完整带标签候选权重映射 $\{c \mapsto S_c\}$（平局敏感时附首次出现次序）是一个**充分**右同余实现（不排除剪枝死簇等其它等价无损压缩表示）。由此形成三层因果信息格与消融阶梯：

$$\underbrace{\text{Static-Safe}}_{\text{Depth}} \;\leq\; \underbrace{\text{Leader-Safe}}_{\text{Depth + Leader}} \;\leq\; \underbrace{\mathbf{SharpPar}}_{\text{Sharp Bound}}.$$

---

## 核心实验结果

### 1. 实机在线旗舰盲测（`AIME-Frontier-80`, `H=32, B=8`, `Seq-Select τ=0.45`）

| 调度器 | 均派发调用（均多发） | 过冲题数 / 串行失配 | 同步轮次 ↓ | 实机单题墙钟等待 Mean / P50 / P95 (s) ↓ | 计费总 Token | 实际账单 (USD) ↓ | 覆盖 / 风险 / C100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full-Horizon (8×4)` | 32.00 (0.00) | 0/80 / 0 | 4.00 | 1218.6 / 1147.3 / 2572.4 | 27.54M | \$40.30 | 87.5% / 11.43% / 77.5 |
| `Naive-Batch (B=8)` | 11.80 (**+5.31**) | **78/80 (97.5%, +425)** / — | 1.48 | 542.3 / 314.0 / 2129.3 | 13.79M | \$21.04 | 87.5% / 11.43% / 77.5 |
| `Static-Safe` ($\mathcal L_0$) | 7.49 (0.00) | 0/80 / 0 | 5.51 | 1426.5 / 139.0 / 6965.8 | 10.79M | \$17.17 | 88.8% / 11.27% / 78.8 |
| **`SharpPar` ($\mathcal L_2$, Ours)** | **6.53 (0.00)** | **0/80 / 0** | **2.55** | **900.3 / 128.7 / 3851.6** | **9.82M** | **\$15.24** | 88.8% / 12.68% / 77.5 |

相对 `Static-Safe`，**`SharpPar`** 将同步轮次降低 **53.7%**（`-2.96`，`p=1.3e-5`）、实机墙钟等待降低 **526.2s（-36.9%，`p=0.0026`）**；相对 `Naive-Batch`，节省 **28.8%** 计费 Token 与 **27.6%** 实际 USD 账单（相对 `Full-Horizon` 省 **62.2%** USD）。在此单边截断主导设定（`Seq-Select τ=0.45`）下，`Leader-Safe` 与 `SharpPar` 在**实机执行（`0/204` 分歧，`2.55` 轮，`900.3s`）**与**完整轨迹回放（`0/199` 分歧，`2.488` 轮，`796.9s`）**上均一致（而另一条简易二元计数启发式 `Naive-Count` 与 `SharpPar` 有 `181/204 = 88.7%` 批大小不同）。`AIME-Frontier-60` 独立复现集上 `Naive-Batch` 为 `57/60 (95.0%, +312)`，**`SharpPar`** 省 `-1.95` 轮、`-512.8s (-41.0%)`、省 Token **`29.9%`**。

### 2. 外部停止规则对照（显式标注原版忠实度与适配范围）

| 外部停止规则 | 忠实度 | 基准（`H, B`） | `Naive-Batch` 过冲题率（均多发） | `Static-Safe` | `Leader-Safe` | **`SharpPar`** | 相对 $\mathcal L_0$ 省时 | 过冲 / 失配 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `VoteLock` (Li & Li, 2026, `PRM-7B`) | `Native` | `AIME-Frontier-80` (`32, 8`) | 92.5% (+4.19) | 7.313 | 4.313 | **4.100** | **-436.3s** | **0 / 0** |
| `ASC` (`Beta(1,1), D=1..H, p=0.95`, EMNLP'23) | `Native` | `Omni-Horizon-60` (`32, 8`) | — | 7.183 | 4.717 | **3.083** | **-594.5s**（vs $\mathcal L_1$: **-1.633 轮**） | **0 / 0** |
| `ASC` (`Beta(1,1), D=1..H, p=0.95`, EMNLP'23) | `Native` | `MathMix-300` (`8, 4`) | — | 1.983 | 1.597 | **1.343** | **-49.9s**（vs $\mathcal L_1$: **-0.253 轮**） | **0 / 0** |
| `ESC-Block` (`w=4`, Li 等, ICLR'24, Alg. 1) | `Native` | `AIME-Frontier-80` (`32, 8`) | 62.5% (+2.50) | 3.475 | — | **3.475** | `0.0s`（块对齐无额外空间） | **0 / 0** |
| `ESC-Sliding` (`w=4`, Li 等, ICLR'24 变体) | `Adapted` | `AIME-Frontier-80` (`32, 8`) | 70.0% (+2.86) | 9.638 | — | **3.438** | **-1037.1s**（`-6.200` 轮） | **0 / 0** |
| `ReASC-Monotone` (`LTT`, `B=4`, `PRM-7B`) | `Adapted` | `AIME-Frontier-80` (`32, 4`) | **67.5% (+1.30)** | 11.300 | 7.525 | **4.538** | **-746.7s**（`-2.988` 源于 `W_tot, n_valid`） | **0 / 0** |
| `ReASC-Monotone` (`LTT`, `B=8`, `PRM-7B`) | `Adapted` | `AIME-Frontier-80` (`32, 8`) | 70.0% (+3.70) | 11.300 | 7.250 | **3.938** | **-925.7s**（`-3.313` 源于 `W_tot, n_valid`） | **0 / 0** |
| `Causal-CISC` (`τ=0.75, D=2..32`, 零填充) | `Adapted` | `AIME-Frontier-80` (`32, 8`) | **96.3% (+5.43)** | 2.475 | — | **1.763** | **-29.3s**（`-0.713` 轮） | **0 / 0** |

### 3. 白盒轨内剪枝正交复合（`Qwen3-8B-FP8 × DeepConf`, 统一 `H=32, B=8`）

> *说明：* 下表耗时为基于单流 L4 吞吐率（`effective_output_tokens / stream_tok_s`）的**估算墙钟时间**，区别于表 1 的实机在线墙钟等待。

| 白盒基准与轨内模式（`H=32, B=8`） | 母停止策略 | `Naive-Batch` 过冲（Token 浪费） | `Serial-Exact` 轮次 / 估算耗时 | **`SharpPar` 轮次 / 估算耗时（加速比）** | 相对 `Full-32` 总 Token 节省 | 过冲 / 失配 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `MATH-500 L5`（Unpruned） | `Seq-Select(0.45)` | 88.3% (+47.5%) | 6.13 / 2156.8s | **1.82 / 608.6s (`3.54×`)** | **70.71%**（`DeepConf`：`0.0%`） | **0 / 0** |
| `MATH-500 L5`（`DeepConf w8, η=0.9`） | `Seq-Select(0.45)` | 88.3% (+49.6%) | 6.00 / 2061.9s | **1.80 / 600.6s (`3.43×`)** | **72.00%**（`DeepConf`：`3.68%`） | **0 / 0** |
| `MATH-500 L5`（`DeepConf w8, η=0.9`） | `Seq-Select(0.35)` | 93.3% (+68.7%) | 4.60 / 1529.6s | **1.58 / 503.8s (`3.04×`)** | **79.23%**（`DeepConf`：`3.68%`） | **0 / 0** |
| `MATH-500 L5`（`DeepConf w8, η=0.9`） | `Exact-Select(0.35)` | 80.0% (+18.2%) | 19.20 / 4564.5s | **3.38 / 961.9s (`4.75×`)** | **38.01%** | **0 / 0** |
| `AIME 2024–2025`（Unpruned） | `Seq-Select(0.45)` | 83.3% (+29.4%) | 15.90 / 3654.4s | **3.62 / 831.6s (`4.40×`)** | **48.20%** | **0 / 0** |
| `AIME 2024–2025`（`DeepConf w8, η=0.9`） | `Seq-Select(0.45)` | 83.3% (+29.5%) | 15.77 / 3459.6s | **3.60 / 827.7s (`4.18×`)** | **50.97%**（`DeepConf`：`5.16%`） | **0 / 0** |
| `AIME 2024–2025`（Unpruned） | `Exact-Select(0.35)` | 88.3% (+14.2%) | 20.78 / 4615.1s | **3.17 / 721.7s (`6.40×`)** | **34.59%** | **0 / 0** |

完整论文主表（含三层信息格相变消融、带符号等待成本分解、与 Li & Li 2026 / ReASC 的 Related Work 切分及 `840,280` 格跨学科泛化）见 [docs/PAPER_STORY_SHARPPAR.md](docs/PAPER_STORY_SHARPPAR.md)。

---

## 极简代码示例

```python
from sharppar import DecisionConfig, PolicySpec, compute_max_safe_batch_size

# Selective majority rule: H=8, m=1, tau=5/9 => terminal threshold T = (8+1)*(5/9) = 5 votes.
policy = PolicySpec("Exact_Stop", checkpoints=(8,), horizon=8, het_tier1_agree=False, shrink_m=1.0)
config = DecisionConfig(tau=5.0 / 9.0, prune_eps=0.0, gap_eps=0.0, denom_eps=0.0)

for label, answers in [
    ("empty (k=0)", []),
    ("4-0 lead (k=4)", ["A", "A", "A", "A"]),
    ("2-2 tie (k=4)", ["A", "A", "B", "B"]),
]:
    traces = [{"extracted_answer": a, "is_length_truncated": False} for a in answers]
    out = compute_max_safe_batch_size(
        traces, [1.0] * len(answers),
        horizon=8, parent_policy=policy, config=config,
        checkable_depths=tuple(range(1, 9)), max_batch_size=4,
        slot2_distinct_family=False, exact_tie_aware=True,
    )
    print(f"{label:16s} -> b*={out['b_star']}, t_min={out['t_min']}, d*={out['t_min'] - len(answers)}")
# empty (k=0)      -> b*=4, t_min=4, d*=4
# 4-0 lead (k=4)   -> b*=1, t_min=5, d*=1
# 2-2 tie (k=4)    -> b*=2, t_min=6, d*=2
```

---

## 离线复现与校验（`0` API / `0` GPU）

```powershell
# 1. 安装锁定依赖并运行离线单测与 lint
uv sync --frozen
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -B -m pytest -q
.\.venv\Scripts\python.exe -B -m ruff check src/sharppar/__init__.py src/sharppar/parallel/__init__.py src/sharppar/parallel/sharp_parallel.py src/sharppar/parallel/external_parallel.py src/sharppar/parallel/wp21_theory_unification.py tests/test_repo_guardrails.py

# 2. 离线复现主线结果表与审计
.\.venv\Scripts\python.exe -B scripts\run_wp17_dir_a.py
.\.venv\Scripts\python.exe -B scripts\run_wp21_theory_unification.py
.\.venv\Scripts\python.exe -B scripts\run_wp21_stage4_5_suite.py
.\.venv\Scripts\python.exe -B scripts\run_wp21_stage4_reserve80.py --dry-run-mock
.\.venv\Scripts\python.exe -B scripts\run_wp21_whitebox_deepconf_eval.py
```

---

## 仓库结构与核心文档

```text
SharpPar/
├── src/sharppar/parallel/        # SharpPar 核心算法、外部停止规则归约与信息格理论
│   ├── sharp_parallel.py         # 闭式 b*(h_k)、紧致见证与 DP 轮次最优校验
│   ├── external_parallel.py      # VoteLock、ESC-Block/Sliding、F2R、ReASC 极值停机归约
│   ├── formal_theory_wp21.py     # ASC（含 Beta(1,1)）、CISC、RASC、DeepConf 与解析相变
│   ├── information_lattice.py    # Static-Safe (L0)、Leader-Safe (L1)、SharpPar (L2)
│   └── wp21_theory_unification.py# 单步读出最小性与 Myhill-Nerode 右同余审计
├── scripts/                      # 离线复现、在线评估与 PRM 服务脚本
├── tests/                        # 单元测试、穷举 Oracle、理论与仓库护栏测试
├── results/                      # 冻结基准产物与 SHA-256 锁（track2-frozen200/ 只读）
└── docs/
    ├── PAPER_STORY_SHARPPAR.md   # ACL 叙事主线、正式图表与 Limitations 边界
    ├── METHOD_ALIGNMENT_SHARPPAR.md # 形式定理与论文-代码字段映射表（§5）
    └── ACL_REVIEW_SHARPPAR.md    # ARR 评审标尺与 Related Work 防线
```

- **代表性产物：** [`AIME-Frontier-80` 在线实测](results/pact_wp21/stage4_reserve80/wp21_stage4_master_summary.json) · [信息格最小性与相变](results/pact_wp21/stage4_8_theory_unification/wp21_theory_unification_summary.json) · [外部停止规则（含原生 `ASC Beta(1,1)`）](results/pact_wp21/stage4_5_offline/wp21_stage4_5_baselines.tsv) · [白盒 `MATH-500 L5`（`H=32`）](results/pact_wp21/whitebox_aime/qwen3_8b_fp8_math500_l5_16k/wp21_whitebox_deepconf_summary.json) · [白盒 `AIME 2024–2025`（`H=32`）](results/pact_wp21/whitebox_aime/qwen3_8b_fp8/wp21_whitebox_deepconf_summary.json) · [`AIME-Frontier-60` 复现](results/pact_wp20/wp20_phase3_master_summary.json) · [带符号等待成本分解](results/pact_wp17/dir_a/DIR_A_REPORT.md)。
- **安全与卫生：** 在线脚本仅从环境变量读取密钥（`API_KEY_GUO`、`SO_1`..`SO_11`、`JIYUAN_1..2`、`PRM_AUTH_TOKEN`）。`results/track2-frozen200/` 为严格只读基线，受 CI 与 pre-commit 强制保护。
