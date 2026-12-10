# PACT · 方法对齐与算法规格书（终稿）

**版本**：`PACT`（Prefix-Causal Adaptive Cross-Family Test-Time Scaling · WP-1–14 审稿与预注册盲测终版，2026-12-10）  
**实现真源**：[`src/ricl_experiment/pact/`](../src/ricl_experiment/pact/__init__.py)（保留 [`src/ricl_experiment/wodag_v2/`](../src/ricl_experiment/wodag_v2/__init__.py) 兼容层）  
**论文蓝图**：[PAPER_STORY_PACT.md](PAPER_STORY_PACT.md)  
**实测报告真源**：[`PACT_UPGRADE_REPORT.md`](../results/pact_upgrade/PACT_UPGRADE_REPORT.md) · [`PACT_PHASE2_REPORT.md`](../results/pact_phase2/PACT_PHASE2_REPORT.md) · [`PACT_PHASE3_REPORT.md`](../results/pact_phase3/PACT_PHASE3_REPORT.md) · [`WP14_BLIND_REPORT.md`](../results/pact_wp14_deepmath100/WP14_BLIND_REPORT.md)  
**权重清单**：[`results/wodag_v2_checkpoints/CHECKPOINTS_MANIFEST.json`](../results/wodag_v2_checkpoints/CHECKPOINTS_MANIFEST.json)

---

## 1. 黑盒 API 信息条件与输入表示

本框架面向**仅观测自然语言推理文本、Token 统计、`latency_s` 与结束原因（`finish_reason`）的黑盒强推理 API**。给定问题 $x$ 与两个异构模型家族 $\mathcal{M}_A, \mathcal{M}_B$（上限各 $K_{\max}=4$ 条轨迹，联合上限 $K=8$）：
- 每条轨迹 $\tau_i$ 包含：提取的规范化答案 $\hat{y}(\tau_i)$（严格前缀等价聚类）、长度截断标记 `is_length_truncated`、跳过验证标记 `skip_prm`、Token 开销 `total_tokens`（及可选 `latency_s`）。
- 若轨迹触发长度截断或未提取出有效答案，`skip_prm = True`，验证权重置 `0.0`。
- **严格前缀因果不变性**：所有等价答案聚类、验证器打分与早停门控仅访问当前已生成的轨迹前缀（$K=2$、$K=4$ 或 $K=8$），严禁读取未揭示轨迹或跨题统计量（`tests/test_pact.py::test_pact_causal_prefix_invariance` 保障）。

---

## 2. 单一默认主方法锁定：`PACT-1Pass`（`verifier.py`）

1. **论文默认主方法 `PACT-1Pass`**（单前向 $v(\tau_i) = p_{\mathrm{adapt}}(\tau_i)$）：
   - 基于 PRM 初始化的 `1-epoch` LoRA 适配器（`Qwen2.5-Math-PRM-7B` 仅训 `0.7458%` 参数，`53,225,986 / 7,136,700,932`，BF16 `1750.51s` / 约 `\$0.17`；跨架构 `RLHFlow/Llama3.1-8B-PRM-Deepseek-Data` 仅训 `0.5196%` 参数，`41,943,040 / 8,072,204,288`，`1191.26s`），联合类别平衡结果 BCE 与题内成对排序损失（$\lambda_{\text{pair}}=1.0$）。
   - 单次前向即可同时提供选答权重与早停门控信号（`frozen200` 未合并权重均值 `140.58 ms/trace`，占并行端到端总延迟仅 `0.14%–0.18%`、`\$0.0330–\$0.0796 / 1k queries`）。
2. **明确降格分工（非主方法，仅作变体/消融对照）**：
   - **`PACT-Dual`**：$v_{\mathrm{dual}}(\tau_i) = \frac{1}{2}\big(p_{\mathrm{zs}}(\tau_i) + p_{\mathrm{adapt}}(\tau_i)\big)$（双前向高精度变体）；
   - **`Tri-View Hybrid Verifier`**：$v_{\mathrm{tri}} = \frac{1}{3}(p_{\mathrm{zs}} + p_{\mathrm{stat}} + p_{\mathrm{adapt}})$（完整三视图历史消融对照）；
   - **`Global Platt` 辅助后校准**：仅作为可选概率校准辅助实现（`Hard-201` 拟合迁移 `frozen200` 使 `PACT-1Pass` 题级 `ECE` 从 `0.06511 -> 0.03063` 且排序指标完全不变；**正式移除 `Tier-Conditioned Platt` 作为独立贡献**，因其在 `PACT-1Pass` 上 `ECE` 退化至 `0.04739`）。

---

## 3. 截断处理与 TPCS 支持度（`support.py`）

过滤长度截断与空答案有效轨迹集合 $\mathcal{V}$，按验证器权重聚合等价答案簇选出胜出答案 $\hat{y}^*$：
$$\hat{y}^* = \arg\max_{c} \sum_{i \in \mathcal{V},\; \hat{y}(\tau_i) = c} v(\tau_i)$$
风险排序分数支持全池分母 `full_tpcs`（默认，$\mathrm{TPCS}_K(x) = \frac{1}{K}\sum_{i \in \mathcal{W}_{\mathrm{valid}}} v(\tau_i)$）与有效池分母 `filter_only_kvalid`（$\frac{1}{|\mathcal{V}|}\sum_{i \in \mathcal{W}_{\mathrm{valid}}} v(\tau_i)$）。

---

## 4. Prefix-Causal Tiered Router 与错误早停归因（`router.py` & `evaluation.py`）

1. **三层因果路由（`PactRoutingConfig`）**：默认锁定 `mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3`（成本-风险敏感场景可选 `tau=0.30`）：
   - **Tier 1（$K=2$：1 $\mathcal{M}_A$ + 1 $\mathcal{M}_B$）**：均有效、答案一致且 $\min(v(\tau_A^{(1)}), v(\tau_B^{(1)})) \ge \tau_1$ 时早停；
   - **Tier 2（$K=4$：扩至各 2 条）**：最高有效票 $\ge 3$ 且胜者均值 $\ge \tau_2$ 时早停；
   - **Tier 3（$K=8$：全量各 4 条）**：在完整池聚合输出。
2. **三分错误早停归因与额外 Token 守恒审计（`analyze_early_stop_mechanism`）**：
   - 将无门控错误早停严格 MECE 拆解为 `selection_error` / `recoverable_error` / `unrecoverable_error`；
   - 量化门控拦截率、拦截后真实翻盘率、正确共识误拦截率（`false_interception_rate`）以及额外生成 Token 在四类决策上的 `100%` 守恒分配；
   - 通过 `Tier-1 / Tier-2 Consensus AUROC` 单独衡量验证器在前缀达成共识子集上的判别能力。

---

## 5. 忠实 `ModelSwitch` 复现、统一前沿与端到端成本口径（`baselines.py` & `evaluation.py`）

1. **忠实 `ModelSwitch`（AAAI 2026 `arXiv:2504.00762`, `evaluate_modelswitch`）**：
   - 实现 `aggregation="weighted_ms"`：按各阶段内部归一化熵计算 $W_\alpha = \max(10^{-3}, 1 - H_{\mathrm{norm}})$，并乘以严格在 `Hard-201` 拟合的外部模型单轨能力权重 $W_\beta$（`W_beta(DS)=0.7861`, `W_beta(Q38)=0.7973`）；
   - 同时支持 `score_fn`（`VoteOnly`）与 `verifier_gate_tau`（`GateVote`），以及正/反两种模型接入顺序。
2. **统一等风险成本前沿与端到端分解（`compute_cost_at_matched_risk`）**：
   - 在 `avg_tok`、`e2e_cost_usd_per_1k`（生成 API 参考费率 `\$0.50/1M tok` + RTX 4080 SUPER GPU `\$0.35/h`，并附 `\$0.15/1M` 与 `\$2.00/1M` 灵敏度对照）与 `e2e_parallel_s`（分层并行关键路径生成的墙钟延迟 + 实测/标定验证 GPU 耗时）三种口径下统一求解可行最小成本。
3. **端到端复现脚本**：
   - Phase 1（WP-2–5）：`scripts/run_pact_upgrade_suite.py --n-perms 100 --n-boot 2000`
   - Phase 2（WP-6–9）：`scripts/run_pact_phase2_suite.py --n-perms 100 --n-boot 2000`
   - Phase 3（WP-11–13）：`scripts/run_pact_phase3_suite.py --n-perms 100 --n-boot 2000`
   - AutoDL `ReasonFlux-PRM-1.5B/7B` 同硬件打分：`scripts/autodl_score_reasonflux_prm.py`
   - WP-14 预注册盲测流水线：`scripts/prepare_wp14_deepmath100.py` -> `scripts/collect_wp14_deepmath100.py` -> `scripts/autodl_score_wp14_blind.py` -> `scripts/eval_wp14_blind.py --n-perms 100 --n-boot 2000`（锁定 [`preregistration_lock.json`](../results/pact_wp14_deepmath100/preregistration_lock.json)，零后验调参）。
