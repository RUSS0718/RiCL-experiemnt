[English](README.md) | [简体中文](README_zh.md)

# SharpPar：面向选择性大模型推理的零过冲并行调度

> **We derive a sharp bound on how many reasoning trajectories can be sampled in parallel without overshooting the serial stopping point. We introduce SharpPar, a prefix-adaptive scheduler that attains this bound at every active prefix.**

大模型测试时扩展（Test-Time Scaling）常通过早停规则节省推理开销——例如等足够多轨迹达成一致（`VoteLock`、`ASC`、`ESC`、`ReASC`、`CISC`），或等选择性拒答门槛判定完成（`Exact-Select`、`Seq-Select`、`Dyadic-Select`）。但把这些串行早停规则直接并行部署时，会陷入尖锐两难：

- **`Serial-Exact`（逐条串行，`B=1`）：** 零浪费，但墙钟等待极慢（白盒 `AIME 2024–2025` 单组 60 题串行耗时超过 **1 小时**）。
- **`Naive-Batch`（固定批并行，`B` 固定）：** 快，但不可撤回的并发请求会越过串行停机点——导致 **70%–95%** 的题目发生过冲浪费，并改变高达 **88.7%** 的批决策结果。

**`SharpPar`** 在**不改动任何原停止规则数学定义**的前提下，于每个活跃前缀 $h_k$ 用 **`0.04–0.26 ms`**（CPU）精确求出最大安全并行批大小 `Maximum Safe Batch Size` $b^*(h_k)$，同时保证：
- 相对 `Serial-Exact` 严格 **`0` 过冲调用、`0` 决策失配**；
- **紧致（Sharp）：** 凡比 $b^*(h_k)$ 多发哪怕 **`1`** 条，即存在显式合法后续必然过冲；
- 在所有零过冲在线调度器中精确达到 **动态规划（DP）最少同步轮次**。

---

## 30 秒直觉：为什么能既快又不浪费？

假设每题最多采样 `H = 8` 条轨迹、单轮并发上限 `B = 4`，采用带门槛的选择性多数投票规则 **`Exact-Select`**：领先答案达到 **`T = 5`** 票则提前接受，一旦无人能凑够 `5` 票则提前拒答。

| 当前已观测前缀（深度 `k`） | `Serial-Exact` (`B=1`) | `Naive-Batch` (`B=4`) | **`SharpPar`** (`b* = min(B, d*)`) | 为什么刚好是这个并发数 |
| :--- | :---: | :---: | :---: | :--- |
| 开局空前缀（`k=0`） | 发 `1` 条 | 发 `4` 条 | **发 `4` 条** (`t_min=4, d*=4`) | 哪怕后面 4 条全无效，最早也到 `k=4` 才会早拒。 |
| `A, A, A, A`（`k=4`） | 发 `1` 条 | 发 `4` 条（下条为 `A` 则**过冲 +3**） | **发 `1` 条** (`t_min=5, d*=1`) | 只要再多 1 票 `A` 就凑够 `T=5` 在 `k=5` 接受。 |
| `A, A, B, B`（`k=4`） | 发 `1` 条 | 发 `4` 条（后续 2 条无效则**过冲 +2**） | **发 `2` 条** (`t_min=6, d*=2`) | 哪怕后 2 条全无效，最早在 `k=6` 就会早拒（早于 `k=7` 早答）。 |

> 这也解释了**“等待成本”与“安全并发空间”的区别**：在 `A, A, A, A` 之后，若连续遭遇坏轨迹可能被迫多等 3 轮，但只要下一条是有效 `A` 就能立刻停机——因此 `SharpPar` 只敢发 `b* = 1`，绝不盲发 `4`。

---

## 核心方法与消融层次

在任意活跃前缀 $h_k$ 处，**Sharp Bound on Overshoot-Free Parallelism** 由安全前瞻半径 `Safe Lookahead Radius` $d^*(h_k)$ 与最大安全批大小 `Maximum Safe Batch Size` $b^*(h_k)$ 给出：

$$d^*(h_k) := \min_{z \in \mathcal Z_{H-k}} \big[T_D(h_k \oplus z) - k\big], \qquad b^*(h_k) := \min\!\big(B,\; d^*(h_k)\big).$$

`SharpPar` 无需枚举指数级未来后缀树，仅按深度扫描检查点 $t \in D \cap (k, H]$ 并于每步执行两次 $O(1)$ 极值探测（总复杂度 $O(|D|)$）：
1. **极值拒绝探测 $R_{\text{rej}}$：** 虚拟追加 $t - k$ 条零权无效轨迹 $(\text{None}, 0.0)$，探测最早早拒深度；
2. **极值接受探测 $R_{\text{acc}}$：** 虚拟追加 $t - k$ 条领先簇满分轨迹 $(c^*, 1.0)$，探测最早早答/锁赢家深度。

在选择性累积支持度策略族内，赢家锁定（$D_t$）与选择性达标（$J_t$）在时间轴上解耦，不仅产生沿实际路径的带符号等待税 $C_V - C_S$，还使单步读出最小状态从一维票差 $(k, W_1 - W_2)$ 跃迁为不可约二维统计量 $(k, W_1, W_2)$（跨步递推若只保留固定 Top-$L$ 簇则会遭受潜伏簇反超伏击）。由此自然导出三层因果信息格与消融阶梯：

$$\underbrace{\text{Static-Safe}}_{\text{Depth}} \;\leq\; \underbrace{\text{Leader-Safe}}_{\text{Depth + Leader}} \;\leq\; \underbrace{\mathbf{SharpPar}}_{\text{Sharp Bound}}.$$

---

## 核心实验结果

### 1. 在线旗舰盲测（`AIME-Frontier-80`, `H=32, B=8`, `Seq-Select τ=0.45`）

| 调度器 | 均派发调用（过冲） | 过冲 / 串行失配 | 同步轮次 ↓ | 单题墙钟等待 Mean / P50 / P95 (s) ↓ | 计费总 Token | 实际账单 (USD) ↓ | 覆盖 / 风险 / C100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full-Horizon (8×4)` | 32.00 (0.00) | 0 / 0 | 4.00 | 1218.6 / 1147.3 / 2572.4 | 27.54M | \$40.30 | 87.5% / 11.43% / 77.5 |
| `Naive-Batch (B=8)` | 11.80 (**+5.31**) | **71 题过冲** / **88.7% 批失配** | 1.48 | 542.3 / 314.0 / 2129.3 | 13.79M | \$21.04 | 87.5% / 11.43% / 77.5 |
| `Static-Safe` ($\mathcal L_0$) | 7.49 (0.00) | 0 / 0 | 5.51 | 1426.5 / 139.0 / 6965.8 | 10.79M | \$17.17 | 88.8% / 11.27% / 78.8 |
| **`SharpPar` ($\mathcal L_2$, Ours)** | **6.53 (0.00)** | **0 / 0** | **2.55** | **900.3 / 128.7 / 3851.6** | **9.82M** | **\$15.24** | 88.8% / 12.68% / 77.5 |

相对 `Static-Safe`，**`SharpPar`** 将同步轮次降低 **53.7%**（`-2.96`，`p=1.3e-5`）、单题墙钟等待降低 **526.2s（-36.9%，`p=0.0026`）**；相对 `Naive-Batch`，节省 **28.8%** 计费 Token 与 **27.6%** 实际 USD 账单（相对 `Full-Horizon` 省 **62.2%** USD）。在 `AIME-Frontier-60` 独立复现集上同样成立（`-1.95` 轮，`-512.8s` / `-41.0%`，省 Token **29.9%**）。

### 2. 即插即用编译主流外部停止规则（零改动原准则）

| 外部停止规则 | 基准（`H, B`） | `Naive-Batch` 过冲题率（均多发） | `Static-Safe` 轮次 | **`SharpPar` 轮次** | 省时 | 过冲 / 失配 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `VoteLock` (Li & Li, 2026, `Qwen2.5-PRM-7B`) | `AIME-Frontier-80` (`32, 8`) | 92.5% (+4.19) | 7.313 | **4.100** | **-436.3s** | **0 / 0** |
| `ASC` (Aggarwal 等, EMNLP'23, `p=0.95`) | `Omni-Horizon-60` (`32, 8`) | — | 2.183 | **2.000** | **-49.1s** | **0 / 0** |
| `ESC-Sliding` (Li 等, ICLR'24, `w=3`) | `AIME-Frontier-80` (`32, 8`) | 85.0% (+3.93) | 6.675 | **3.400** | **-491.0s** | **0 / 0** |
| `ESC-Sliding` (Li 等, ICLR'24, `w=4`) | `AIME-Frontier-80` (`32, 8`) | 70.0% (+2.86) | 9.638 | **3.438** | **-1037.1s** | **0 / 0** |
| `ReASC` (Kim 等, ACL'26 Findings, `PRM-7B`) | `AIME-Frontier-80` (`32, 8`) | 70.0% (+3.70) | 11.300 | **3.938** | **-925.7s** | **0 / 0** |
| `CISC` (Taubenfeld 等, ACL'25 Findings, Causal) | `Olympiad-100` (`32, 8`) | — | 1.440 | **1.370** | — | **0 / 0** |

### 3. 白盒轨内剪枝正交复合（`Qwen3-8B-FP8 × DeepConf`, `B=8`）

`DeepConf` 缩短单条低质轨迹，**`SharpPar`** 消除轨间多余并发波次与过冲：

| 白盒基准与轨内模式 | 母停止策略 | `Naive-Batch` 过冲（Token 浪费） | `Serial-Exact` 轮次 / 耗时 | **`SharpPar` 轮次 / 耗时（加速比）** | 相对 `Full-H` 总 Token 节省 | 过冲 / 失配 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `MATH-500 L5` (`H=16`, `DeepConf η=0.9`) | `Seq-Select(0.45)` | 91.7% (+80.6%) | 4.20 / 1263.6s | **1.62 / 497.3s (`2.54×`)** | **65.25%** | **0 / 0** |
| `MATH-500 L5` (`H=16`, `DeepConf η=0.9`) | `Seq-Select(0.35)` | 95.0% (+92.2%) | 3.63 / 1093.4s | **1.48 / 447.0s (`2.45×`)** | **69.93%** | **0 / 0** |
| `MATH-500 L5` (`H=16`, `DeepConf η=0.9`) | `Exact-Select(0.35)` | 60.0% (+31.2%) | 9.90 / 2262.8s | **2.22 / 591.2s (`3.83×`)** | **37.77%** | **0 / 0** |
| `AIME 2024–2025` (`H=32`, Unpruned) | `Seq-Select(0.45)` | 83.3% (+29.4%) | 15.90 / 3654.4s | **3.62 / 831.6s (`4.40×`)** | **48.20%** | **0 / 0** |
| `AIME 2024–2025` (`H=32`, Unpruned) | `Exact-Select(0.35)` | 88.3% (+14.2%) | 20.78 / 4615.1s | **3.17 / 721.7s (`6.40×`)** | **34.59%** | **0 / 0** |

完整论文主表（含三层信息格相变消融、带符号等待成本分解以及 `840,280` 格跨学科零失配泛化）见 [docs/PAPER_STORY_SHARPPAR.md](docs/PAPER_STORY_SHARPPAR.md)。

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
├── src/sharppar/parallel/        # SharpPar 核心算法、外部停止器编译器与信息格理论
│   ├── sharp_parallel.py         # 闭式 b*(h_k)、紧致见证与 DP 轮次最优校验
│   ├── external_parallel.py      # VoteLock、ESC-Sliding、F2R、ReASC 安全并行编译器
│   ├── formal_theory_wp21.py     # ASC、CISC、RASC、DeepConf 与解析相变判据
│   ├── information_lattice.py    # Static-Safe (L0)、Leader-Safe (L1)、SharpPar (L2)
│   └── wp21_theory_unification.py# 单步读出最小性与 Myhill-Nerode 右同余审计
├── scripts/                      # 离线复现、在线评估与 PRM 服务脚本
├── tests/                        # 单元测试、穷举 Oracle、理论与仓库护栏测试
├── results/                      # 冻结基准产物与 SHA-256 锁（track2-frozen200/ 只读）
└── docs/
    ├── PAPER_STORY_SHARPPAR.md   # ACL 叙事主线、正式图表与 Limitations 边界
    ├── METHOD_ALIGNMENT_SHARPPAR.md # 形式定理与论文-代码字段映射表（§5）
    └── ACL_REVIEW_SHARPPAR.md    # ARR 评审标尺与写作纪律
```

- **代表性产物：** [`AIME-Frontier-80` 在线实测](results/pact_wp21/stage4_reserve80/wp21_stage4_master_summary.json) · [信息格最小性与相变](results/pact_wp21/stage4_8_theory_unification/wp21_theory_unification_summary.json) · [外部停止规则汇总](results/pact_wp21/stage4_5_offline/wp21_stage4_5_summary.json) · [白盒 `DeepConf × SharpPar`](results/pact_wp21/whitebox_aime/qwen3_8b_fp8/wp21_whitebox_deepconf_summary.json) · [`AIME-Frontier-60` 复现](results/pact_wp20/wp20_phase3_master_summary.json) · [带符号等待成本分解](results/pact_wp17/dir_a/DIR_A_REPORT.md)。
- **安全与卫生：** 在线脚本仅从环境变量读取密钥（`API_KEY_GUO`、`SO_1`..`SO_11`、`JIYUAN_1..2`、`PRM_AUTH_TOKEN`）。`results/track2-frozen200/` 为严格只读基线，受 CI 与 pre-commit 强制保护。
