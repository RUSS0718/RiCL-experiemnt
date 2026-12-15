# WP19（GitHub Issue #87）离线实验、理论验证与开发门禁总报告

> **重要执行边界与科学裁决**
>
> - **执行状态**：已完成 `E0–E8` 全部离线理论/实证研究、5 套配图生成与目视审校、以及 `G3` 前置 10,000 次联合功效模拟和 `E9` 备选池只读盘点（**0 API / 0 GPU**）。只读目录 `results/track2-frozen200/`、`results/pact_wp18/pilot300/` 与 `results/pact_wp17/` 保持未修改。
> - **G3 开发门禁最终裁决**：**`STOP_AT_OFFLINE_STAGE`**（**严禁**未经批准启动 `T5` / 独立 `Cal` / `T9` 新采集与在线计费）。
> - **核心原因**：在严格对齐执行粒度与元数据隔离后，按 Issue #87 §4 确定性选出的强无元数据对照 `K2_then_Exact8_Odd`（与含学习版本 `K2_Exact8_Odd_Joint_lin_OOF`）在 `S0 M=320` 下的均费比分别为 `ρ = 0.9408`（`S_Odd8`）、`0.8891`（`S_Odd8_Q_lin_OOF`）与 `0.8701`（`S_Odd8_Joint_lin_OOF`），95% Bootstrap 均费比上界 `< 0.90` 的无条件主检验功效分别为 **0.0% / 11.6% / 32.9%**（远低于 `80%` 硬门槛）；与此同时，PACT 对固定终点基线 `K6_Odd`（主功效 **90.9% / 93.2%**）以及弱/欠适配评分器 `p_zs` 下的**可行域显著扩张与预算防超标挽救**（`9/20 -> 17/20`，挽救组全流增益 `+66.04 pp`）获得了清晰、可复现、机制完备的实证支撑。

---

## 一、冻结基准与交付索引（`E0`）

- **基线快照锁**（详见 [wp19_e0_manifest.json](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e0_manifest/wp19_e0_manifest.json)）：P0 `fdd6874`、Layer 2 `20e93c5`、Layer 3 `a549a44`、Layer 4 `5b23f49`，沿用 `P0.3` 单人两轮人工复核结论（`SIGNED_OFF_SINGLE_REVIEWER`），复用严格输入校验加载器与 215 项已有自动化单测。
- **子报告目录**：
  - `G1` 理论与奇数停机证书：[WP19_E1_THEORY_PROOFS_AND_VERIFICATION.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e1_theory/WP19_E1_THEORY_PROOFS_AND_VERIFICATION.md) · [e1_theory_verification.json](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e1_theory/e1_theory_verification.json)
  - `E2` 全矩阵与 `E4` 公平性：[E2_E4_FAIRNESS_REPORT.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e2_e4_fairness/E2_E4_FAIRNESS_REPORT.md) · [e2_e4_fairness_and_matrix.json](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e2_e4_fairness/e2_e4_fairness_and_matrix.json)
  - `E3` 无元数据 4 路学习：[E3_METADATA_FREE_LEARN_REPORT.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e3_learn_nofeatures/E3_METADATA_FREE_LEARN_REPORT.md) · [e3_metadata_free_learn.json](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e3_learn_nofeatures/e3_metadata_free_learn.json)
  - `E5` 最低可行预算相图：[E5_PHASE_DIAGRAM_REPORT.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e5_phase_diagram/E5_PHASE_DIAGRAM_REPORT.md) · [e5_phase_diagram.json](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e5_phase_diagram/e5_phase_diagram.json)
  - `E6` 配对 571 `p_adapt` vs `p_zs`：[E6_PZS_PAIRED_REPORT.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e6_pzs_paired/E6_PZS_PAIRED_REPORT.md) · [e6_pzs_paired.json](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e6_pzs_paired/e6_pzs_paired.json)
  - `E7` 四格与 K4 反事实：[E7_COUNTERFACTUALS_REPORT.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e7_counterfactuals/E7_COUNTERFACTUALS_REPORT.md) · [e7_counterfactuals.json](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e7_counterfactuals/e7_counterfactuals.json)
  - `E8` LOSO 与 WP17/Pilot-300 复核：[E8_HISTORICAL_CHECK_REPORT.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e8_historical_check/E8_HISTORICAL_CHECK_REPORT.md) · [e8_historical_check.json](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e8_historical_check/e8_historical_check.json)
  - `G3` 独立预注册草案与选型日志：[WP19_PREREGISTRATION_DRAFT.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/g3_dev_power_gate/WP19_PREREGISTRATION_DRAFT.md) · [wp19_selection_log.json](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/g3_dev_power_gate/wp19_selection_log.json) · [g3_dev_power_gate_10k.json](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/g3_dev_power_gate/g3_dev_power_gate_10k.json)

---

## 二、`G1` 理论与无损停止验证（`E1`）

详见配图 [fig_wp19_1_e1_theory_and_e4_fairness.png](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/figures/fig_wp19_1_e1_theory_and_e4_fairness.png) Panel a。

1. **命题 `P1`（一步稳定性）**：在 `48` 组离散/边界格点上全部 `0` 失配；明确构造了 `w1 - w2 = 1.2 > 1` 且支持度在 `k+1` 仍过线但不再满足 `S` 次步领先差判据的见证（`k=4, gap_k5=0.2`），以及最小两步翻盘反例（`k=2, A=1.8 -> 两步 B=+2.0 -> B=2.0 > 1.8`）。
2. **定理 `T1` / `T2`（决策等价与最早安全停机）**：
   - `H=2/4/6` 离散轨迹穷举 `14` 种可达配置（共 `756` 条合法后缀），`certify_prefix_stopping` 与暴力全后缀 Oracle **0 失配**。
   - `H=2/4/6/8` 扩展随机与边界回归测试共 `1,450` 组可达前缀（已正确跳过 `556` 个母策略早停后不可达用例，验证 `903` 个非停止前缀的 `T2` 歧义后缀双见证），**0 失配**；覆盖零权重有效答案、未见答案、平局插入顺序、浮点边界、`skip_prm` 与截断槽。
3. **定理 `T3` 与 `P2`（可行域包含与严格扩张）**：构造并验证了 LTT 有限样本可行域包含反例（过高验证开销打破可行性）及 `P2-A`（节流不增 `C100`: `6000 -> 5200 tok, C100=48.0 -> 48.0`）与 `P2-B`（重选门槛反向恶化反例：`C100 76.0 -> 70.0`, `tok 6400 -> 7100`）。
4. **DevMath-711 全量奇数证书审计（0 失配）**：所有 7 个奇数无损策略在 `28,440` 个 `(problem, tau)` 对上对其母策略保持提交状态、规范答案、正误 **0 失配**：
   - `S_Odd8` vs `S`：`4,156` 次提前退出（`781` accept / `3,375` reject），均省 `0.1461` 次调用（`4,040` tok），并集覆盖 `711/711 (100%)` 题目。
   - `Odd8` vs `P`：`3,646` 次提前退出，均省 `0.1282` 次调用（`3,846` tok），并集 `575/711`。
   - `K2_then_Exact8_Odd` vs `K2_then_Exact8`：`5,863` 次提前退出，均省 **`0.2062`** 次调用（`5,089` tok），并集 `710/711`。
   - `K6_Odd` vs `K6`：`7,279` 次提前退出，均省 `0.2559` 次调用（`6,088` tok），并集 `711/711`。

---

## 三、`G2` 离线实证发现（`E2–E8`）

### 1. 执行粒度公平性与独立贡献（`E2` / `E4`）
详见 [fig_wp19_1_e1_theory_and_e4_fairness.png](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/figures/fig_wp19_1_e1_theory_and_e4_fairness.png) Panel b–c 与 [E2_E4_FAIRNESS_REPORT.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e2_e4_fairness/E2_E4_FAIRNESS_REPORT.md)。
- **关键去幻觉结论**：给偶检查点强对照开放等价奇数证书后，`K2_then_Exact8 -> K2_then_Exact8_Odd` 省流 `4.4%` (`M=80`) / `5.0%` (`M=320`)、`K6 -> K6_Odd` 省流 `6.5%` / `7.0%`、`F2R3` 逐条结算 (`batch=1`) 相对两条一批 (`batch=2`) 省流 `16.9%`。
- **净贡献重算**：在 `M=80` 下，`S_Odd8` 相对原始 `K2_then_Exact8` 的 `8.11%` 节流中，**`51.9%` 来自执行粒度不对称**；同粒度下 `S_Odd8` 对 `K2_then_Exact8_Odd` 仅余 **`3.90%`**（`M=320` 为 **`2.47%`**），对 `F2R3_LTT_per_trace` 仅余 **`4.43%`**，而对 `K6_Odd` 仍保有 **`15.49%`**（`M=80`） / **`12.77%`**（`M=320`）实质节流及 `+0.94 / +0.86 pp C100`。
- **代理费用口径边界**：`5-cohort USD (/1k 题)`（如 `S_Odd8` \$67.480 vs `K2_then_Exact8_Odd` \$70.414 vs `K6_Odd` \$79.939）排除缺输入/输出切分的 `Hard-201 (n=201)`，明确标为 510 题部分代理指标。`CASE` 因日志缺 `logprobs` 不可直接运行。

### 2. 无元数据严格 4 路 GID 隔离学习（`E3`）
详见 [fig_wp19_2_e3_metadata_free_learn.png](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/figures/fig_wp19_2_e3_metadata_free_learn.png) 与 [E3_METADATA_FREE_LEARN_REPORT.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e3_learn_nofeatures/E3_METADATA_FREE_LEARN_REPORT.md)。
- **零泄漏 4 路隔离**：恢复全部 `711/711` 题面纯文本构造 14 维纯题面特征（禁止难度标签/题源/答案/通过率），与 14 维因果 K4 前缀特征组成 28 维无元数据特征，在严格零交集的 `Eval (30%) / Cal (56% of non-eval) / Train+Tune (44% of non-eval)` 上重训并在 5 种子下检验稳定度。
- **晋级审慎裁决**：虽然 `S_Odd8_Q_lin` 在 `M=320` 汇总结算时因 1 个划分可行性挽救按字面规则通过（`96/100` 可行、全流 `C100 76.21 >= 75.94`、均值 `54,174 < 56,644 tok`），但其 `5`-种子标准差达 `±1.52 pp`，且在 **`M=80`**（`80.61 vs 81.29`）与 **`LOSO M=320`**（`81.72 vs 82.33`）上均未能稳定超越零训练锚点 `PACT_Free_S_Odd8`。`S_Odd8_Joint_lin` 在 `M=320` 进一步降耗至 `52,118 tok`（但 `C100=75.31`）。相比之下，读难度/题源元数据的 `B2_DifficultyOnly_Odd8_extraMeta` 在 4 路 `M=320` 上达到 `76.31 / 48,160 tok`，说明题库分布标签确有额外预测力但不得带入主线。

### 3. 最低可行预算相图 `B*(Π, α, γ)` 与样本量缩放（`E5`）
详见 [fig_wp19_3_e5_min_budget_phase_diagram.png](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/figures/fig_wp19_3_e5_min_budget_phase_diagram.png) 与 [E5_PHASE_DIAGRAM_REPORT.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e5_phase_diagram/E5_PHASE_DIAGRAM_REPORT.md)。
- 在 `alpha=15%, gamma=80, M=320` 下，中位最低可行预算占 `Full-K8` 比例为：`S_Odd8_Q_lin_OOF` `0.452× (13/20)`、`S_Odd8` `0.471× (12/20)`、`K2_then_Exact8_Odd` `0.488× (9/20)`、`K6_Odd` `0.564× (8/20)`。严风险档 `alpha=10%, gamma=80` 下 `K6_Odd` 与 `F2R3` 全部 `0/20 risk_uncertified`。
- `500` 次重采显示，`N_cal` 从 `355` 增至 `600` 可把 `S_Odd8`（`gamma=80, M=320`）可行率从 **`61.4%` 提升至 `87.4%`**，而同条件下无稳定性约束的 `Odd8 (P)` 仅到 **`68.4%`**。

### 4. 配对 571 `p_adapt` vs `p_zs`、可控扰动与机制归因（`E6` / `E7`）
详见 [fig_wp19_4_e6_pzs_and_e7_four_cell.png](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/figures/fig_wp19_4_e6_pzs_and_e7_four_cell.png) 与 [E6](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e6_pzs_paired/E6_PZS_PAIRED_REPORT.md) / [E7](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e7_counterfactuals/E7_COUNTERFACTUALS_REPORT.md) 报告。
- **`p_zs 571, M=320` 全流差异物理拆解（`Stable -> S_Odd8`）**：
  - `8/20` 划分从 `S:cal_over_budget` 转变为 `SOdd:feasible`（**全流净增益 `+66.04 pp`**）；
  - `9/20` 共同可行划分上 `S_Odd8` 在保持固定门槛 `|dC100| = 0.0000` 的前提下因重新选阈值仍额外高出 **`+3.73 pp`**（`76.96 vs 73.23`）且省流 `4.8%`；
  - 可控压缩模拟验证了交叉边界：轻中度压缩（`shrink<=0.4`）与高斯噪声（`gauss 0.20–0.30`）下 `S_Odd8` 保持或领先，而强压缩（`shrink>=0.6`）下多数票机制退化导致 `K2_then_Exact8_Odd` 反超（`77.20 vs 58.37`）。
- **K4 缓存前缀反事实（`DevMath-711`）**：`711/711` 题均具备 K4 可执行领先者。若在 K4 强行全部立即提交（`SubmitNow`），`C100 = 84.81` 但错误提交 `W100 = 15.19`；继续按 `S_Odd8` 运行至终局（`tau=0.35..0.45`）虽使 `C100` 下降 `-6.33..-10.41 pp`（因部分正确题被安全拒答拦截），却将 `W100` 大幅压低 **`-9.28..-11.11 pp`** 至 `4.08..5.91`，揭示了连续采样在风险控制上的真实权衡边界。

### 5. DevMath-711 LOSO 最差组、WP17 历史队列与 Pilot-300 实际美元复核（`E8`）
详见 [fig_wp19_5_e8_loso_and_g3_power_gate.png](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/figures/fig_wp19_5_e8_loso_and_g3_power_gate.png) Panel a 与 [E8_HISTORICAL_CHECK_REPORT.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/e8_historical_check/E8_HISTORICAL_CHECK_REPORT.md)。
- **DevMath-711 6-Fold LOSO（`M=320`）**：`K6` 在 `BlindDeepMath-100` 触发 `eval_over_budget`（`5/6` 可行，均 `C100=71.43`），而 **`K6_Odd`（`6/6`, `83.60`）、`S_Odd8`（`6/6`, `84.74`, 最差组 `73.33`）与 `K2_then_Exact8_Odd`（`6/6`, `84.64`, 最差组 `73.33`）均全部可行**。
- **WP17 全队列 P0 严格重装（0.5 回填禁用，H=8/16/32）**：所有 `12` 个队列切片上，全部奇数无损证书均达到 **`0` 输出失配**：
  - 在 `Math_Omni_Disjoint_AltLlamaPRM`、`DS_GLM_frozen200_p_adapt` 及只读 `Pilot-300 Actual USD Lower/RetryMid` 上，奇数检查大幅挽救 `Stable` 可行性或节流（例如 `AltLlama`：`26.68 -> 74.04`，`DS_GLM`：`87.00 -> 91.45`）；在 `CrossModel_GLM53_MiniMaxM31`、`Homogeneous_Qwen36_35B`（极低可行）、`K32_Extension`（`n=60`, `H=8/16/32` 下样本量过小无法获证）、`BeyondAIME-100` 上清晰记录了样本量或强异构边界与失效清单（已严格排除 `Open_MultiHop_QA_Hotpot` 与 `Science_MCQ_MMLU_Pro`）。
  - 在只读 `Pilot-300 Actual USD` 下，`S_Odd8` vs `K2_then_Exact8_Odd` 均费比均约为 **`0.971×`**（原 WP18 预注册筛查 verdict 仍保持 **FAIL**）。

---

## 四、`G3` 开发功效门禁与 `E9` 题池库存核验

详见 [fig_wp19_5_e8_loso_and_g3_power_gate.png](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/figures/fig_wp19_5_e8_loso_and_g3_power_gate.png) Panel b 与 [WP19_PREREGISTRATION_DRAFT.md](file:///D:/project/RiCL-woDAG-v2/results/pact_wp19/g3_dev_power_gate/WP19_PREREGISTRATION_DRAFT.md)。

1. **向量化 LTT 严密校验**：在 `n_cal=600, alpha=0.15, budget_frac=0.65, M=320` 上对 `S_Odd8` 与 `K2_then_Exact8_Odd` 各自通过 20 轮零失配校验后运行 10,000 次蒙特卡洛模拟。
2. **客观预锁对照排序（Pool 2, `M=320`）**：Pool 1（零训练）第 1 名为 **`K2_then_Exact8_Odd`**（`8/20` 达 `gamma=80`, 达标均费 `62,156 tok`, `C100=79.86`），Pool 2（含无元数据学习）第 1 名为 **`K2_Exact8_Odd_Joint_lin_OOF`**（`8/20`, `58,818 tok`, `79.86`）。
3. **10,000 次 `600 Cal + 1,100 Eval` 联合功效摘要 (`M=320`)**：
   - `S0 :: S_Odd8 vs K2_then_Exact8_Odd`：联合可行 `100.0%`、Tango 非劣 `97.3%`、均值比 `ρ = 0.9408`、`95% 上界 < 0.90` 占比 **`0.0%`** -> 无条件主功效 **`0.0%`** (**FAIL**)。
   - `S0 :: S_Odd8_Q_lin_OOF vs K2_then_Exact8_Odd`：均值 `ρ = 0.8891`、主功效 **`11.6%`** (**FAIL**)。
   - `S0 :: S_Odd8_Joint_lin_OOF vs K2_then_Exact8_Odd`：均值 `ρ = 0.8701`、主功效 **`32.9%`** (**FAIL**)；且对同学习对照 `K2_Exact8_Odd_Joint_lin_OOF` 时 `ρ = 0.9306`、主功效仅 **`0.4%`** (**FAIL**)。
   - `S0 :: S_Odd8 vs K6_Odd`（固定终点无损参照）：主功效 **`90.9%`** (`ρ = 0.8007`)、`S_Odd8_Joint_lin_OOF vs K6_Odd` 达 **`93.2%`** (`ρ = 0.7405`)、`S1_Tail (σ=0.8288)` 达 **`83.4%`**，但在 `S2a` 20% 衰减（`71.2%`）、`S3 p_zs`（`56.9%`）与 `S4 Pilot-300 USD`（`0.0%`, `ρ = 0.9354`）下回落。
4. **`E9` 备选池只读库存核验**：[pilot300_reserve_1996.jsonl](file:///D:/project/RiCL-woDAG-v2/results/pact_wp18/pilot300/dataset/pilot300_reserve_1996.jsonl) 共 `1,996` 题（唯一 GID `1,996`），与 `pilot300_problems.jsonl` 的 GID 重叠 = **`0`**、题面指纹重叠 = **`0`**；按题源 `omni_short` `1,375` (`+39`)、`olympiadbench` `335` (`+9`)、`math500` `286` (`+8`)，合计较 E9 目标 `1,940` 题余量 **`+56`** 题，库存充足但按 G3 门禁规则**保持未启用**。

---

## 五、下一步行动建议

1. **遵守 `STOP_AT_OFFLINE_STAGE`**：当前不启动任何在线 API 采集或 GPU PRM 推理（不花费额外预算）。
2. **科学结论定位**：Issue #87（E1–E8 + G3）已给出完整且自洽的学术叙事边界——`Decision-Preserving Odd Stopping` 是一条可证无损、可在多模型多队列零失配兑现的普遍加速机理（解释了此前与强基线表面差距的半数以上），而 `Stable` 结构在紧预算或欠适配评分器下通过避免过早伪停显著扩大了风险校准可行域；仅当后续在**严格对齐执行粒度和实际美元计费**前提下研发出能将均费比稳定压低至 `< 0.85× K2_then_Exact8_Odd`（或明确与项目负责人重新定义非 <0.90 节费为主假设的预注册目标）时，才值得评估重新打开在线 `T5` 验证。
