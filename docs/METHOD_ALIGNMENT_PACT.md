# PACT · 方法对齐与算法规格书（终稿）

**版本**：`PACT`（Prefix-Causal Adaptive Cross-Family Test-Time Scaling · WP-1–10 终版，2026-12-09）  
**实现真源**：[`src/ricl_experiment/pact/`](../src/ricl_experiment/pact/__init__.py)（保留 [`src/ricl_experiment/wodag_v2/`](../src/ricl_experiment/wodag_v2/__init__.py) 兼容层）  
**论文蓝图**：[PAPER_STORY_PACT.md](PAPER_STORY_PACT.md)  
**实测报告真源**：[`PACT_UPGRADE_REPORT.md`](../results/pact_upgrade/PACT_UPGRADE_REPORT.md) · [`PACT_PHASE2_REPORT.md`](../results/pact_phase2/PACT_PHASE2_REPORT.md)  
**权重清单**：[`results/wodag_v2_checkpoints/CHECKPOINTS_MANIFEST.json`](../results/wodag_v2_checkpoints/CHECKPOINTS_MANIFEST.json)

---

## 1. 黑盒 API 信息条件与输入表示

本框架严格面向**无法访问生成器 Token Logits 或内部隐状态、仅观测自然语言推理文本、Token 统计与结束原因（`finish_reason`）的黑盒强推理 API**。给定问题 $x$ 与两个异构模型家族 $\mathcal{M}_A, \mathcal{M}_B$（上限各 $K_{\max}=4$ 条轨迹，联合上限 $K=8$）：
- 每条轨迹 $\tau_i$ 包含：提取的规范化答案 $\hat{y}(\tau_i)$（严格前缀等价聚类）、长度截断标记 `is_length_truncated`、跳过验证标记 `skip_prm`、Token 开销 `total_tokens`。
- 若轨迹触发长度截断或未提取出有效答案，`skip_prm = True`，验证权重置 `0.0`。
- **严格前缀因果不变性**：所有等价答案聚类、验证器打分与早停门控仅访问当前已生成的轨迹前缀（$K=2$、$K=4$ 或 $K=8$），严禁读取未揭示轨迹或跨题统计量（`tests/test_pact.py::test_pact_causal_prefix_invariance` 保障）。

---

## 2. 轻量验证器与开发集锁定的 `PACT-Lite` 选型（`verifier.py`）

1. **`Outcome-Adapted PRM Head` ($p_{\mathrm{adapt}}$)**：基于 PRM 初始化的 `1-epoch` LoRA 适配器（`Qwen2.5-Math-PRM-7B` 仅训 `0.7458%` 参数，`53,225,986 / 7,136,700,932`，BF16 `1750.51s` / 约 `\$0.17`；跨架构 `RLHFlow/Llama3.1-8B-PRM-Deepseek-Data` 仅训 `0.5196%` 参数，`41,943,040 / 8,072,204,288`，`1191.26s`），联合类别平衡结果 BCE 与题内成对排序损失（$\lambda_{\text{pair}}=1.0$），单次前向均值延迟约 `140.6 ms/trace`。
2. **`Zero-Shot Terminal Prior` ($p_{\mathrm{zs}}$)**：取底座 PRM 末步 `<extra_0>` 正类概率（`69.46–103.46 ms/trace`）。
3. **开发集锁定的两种 `PACT-Lite` 推荐配置**（依据 `Hard-201` 开发集结果锁定，均已删去发生简单集退化且与路由效用失配的 16 维逻辑回归 `p_stat`）：
   - **`PACT-1Pass`（单前向极简主选）**：$v(\tau_i) = p_{\mathrm{adapt}}(\tau_i)$，单次 PRM 前向即可同时完成打分与选答/门控；
   - **`PACT-Dual`（双前向均衡版）**：$v_{\mathrm{dual}}(\tau_i) = \frac{1}{2}\big(p_{\mathrm{zs}}(\tau_i) + p_{\mathrm{adapt}}(\tau_i)\big)$，零融合超参。
   - *对照基线*：`Tri-View Hybrid Verifier` $v_{\mathrm{tri}} = \frac{1}{3}(p_{\mathrm{zs}} + p_{\mathrm{stat}} + p_{\mathrm{adapt}})$ 与单前向步级特征派生 `OnePass_S2B_Tri`。

---

## 3. 截断处理、加权选答与支持度（`support.py`）

过滤长度截断与空答案有效轨迹集合 $\mathcal{V}$，按验证器权重聚合等价答案簇选出胜出答案 $\hat{y}^*$：
$$\hat{y}^* = \arg\max_{c} \sum_{i \in \mathcal{V},\; \hat{y}(\tau_i) = c} v(\tau_i)$$
风险排序分数支持两种规范化分母选项（已通过四路正交消融量化权衡）：
- **全池分母 `full_tpcs`**：$\mathrm{TPCS}_K(x) = \frac{1}{K}\sum_{i \in \mathcal{W}_{\mathrm{valid}}} v(\tau_i)$（显式惩罚池内截断率）；
- **有效池分母 `filter_only_kvalid`**：$\frac{1}{|\mathcal{V}|}\sum_{i \in \mathcal{W}_{\mathrm{valid}}} v(\tau_i)$（在极少部分截断仍答对的高正确率池中可获得略低点估计 `AURC`）。

---

## 4. Prefix-Causal Tiered Router 与 2×2 解耦（`router.py`）

默认锁定参数 `PactRoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3)`：
1. **Tier 1（$K=2$：1 条 $\mathcal{M}_A$ + 1 条 $\mathcal{M}_B$）**：若均有效、规范答案一致 **且** $\min(v(\tau_A^{(1)}), v(\tau_B^{(1)})) \ge \tau_1$，早停返回；拦截不满足验证器下限的错误共识。
2. **Tier 2（$K=4$：扩至各 2 条）**：若最高票有效票数 $\ge 3$ **且**胜者均值 $\ge \tau_2$，早停返回。
3. **Tier 3（$K=8$：全量各 4 条）**：在完整异构池执行加权投票与风险评分输出。
- `route_2x2_ablation` 控制 `use_verifier_gate`（是否启用 $\tau_1/\tau_2$ 验证器门控）与 `use_verifier_vote`（是否启用验证器加权选答）四个正交格子。

---

## 5. 统一评测规范、修复后 LTT 与可复现入口

1. **主评测指标（`evaluation.py`）**：
   - `Cost-at-Matched-Risk`（`compute_cost_at_matched_risk`）：在相同覆盖率目标风险 $\mathrm{Risk}@80\% \le \alpha$（及可选准确率下限）下的最小期望 Token 成本；
   - `FC-ESR`（`compute_false_consensus_early_stop_metrics`）：早期一致错误停止占比；
   - `AURC`、`E-AURC`、`Risk@Coverage` 与 `question_group_id` 簇 Bootstrap（`n_boot=2000`）。
2. **修复后逐排列独立题组 LTT（`baselines.py::evaluate_per_draw_split_conformal_risk_control`）**：严格按单排列内独立 `question_group_id`（`N_cal=100`）执行 Clopper–Pearson 域内认证，严禁跨排列拼接样本产生伪重复。
3. **保序后校准（`calibration_posthoc.py`）**：提供全局正斜率 `PlattCalibrator`、`IsotonicCalibrator` 与分层 `TierConditionedPlattCalibrator`，严格仅在开发集拟合后零调参迁移。
4. **端到端复现脚本**：
   - Phase 1（WP-2–5）：`scripts/run_pact_upgrade_suite.py --n-perms 100 --n-boot 2000`
   - Phase 2（WP-6–9）：`scripts/run_pact_phase2_suite.py --n-perms 100 --n-boot 2000`
   - AutoDL 同硬件 `ReasonFlux-PRM-1.5B/7B` 打分：`scripts/autodl_score_reasonflux_prm.py`
