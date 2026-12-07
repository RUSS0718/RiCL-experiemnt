# RiCL-woDAG v2 · 方法对齐与算法规格书

**版本**：`RiCL-woDAG v2`（2026-12-07）  
**实现真源**：[`src/ricl_experiment/wodag_v2/`](../src/ricl_experiment/wodag_v2/__init__.py)  
**论文蓝图**：[PAPER_STORY_WODAG_V2.md](PAPER_STORY_WODAG_V2.md)

---

## 1. 问题设定与输入表示

给定数学竞赛题 $x$ 与两个异构强推理模型家族 $\mathcal{M}_A$、$\mathcal{M}_B$（默认最高各采样 $K_{\max}=4$ 条轨迹，联合上限 $K=8$）：
- 每条生成轨迹 $t$ 包含：规范化提取答案 $\hat{y}(t)$（由 `_cluster_equivalent_answers` 等价聚类得到）、截断标记 `is_length_truncated`、跳过验证标记 `skip_prm`、Token 开销 `total_tokens`，以及按步骤切分送入过程奖励模型 `Qwen2.5-Math-PRM-7B` 得到的步级正例概率序列 $s(t) = (s_1, \dots, s_L)$。
- 若轨迹触发截断或未提取出有效答案，`skip_prm = True`，验证权重固定记为 $w(t) = 0$。

---

## 2. 混合过程验证器规格（Hybrid Verifier）

### 2.1 Stage 0（零样本基线特征）
- 取最后一个分隔符 `<extra_0>` 的正类概率 $p_0(t) = s_L$（记为 `Stage0_last`）。

### 2.2 Stage 2A（18 维步级轨迹统计校准，不微调 7B 权重）
从每条有效轨迹的 $s(t)$ 提取 16 维步级特征与 2 维题内相对特征（严格仅在当前题的候选集合内归一化，无跨题泄漏）：
1. 基础聚合：`prm_last`, `prm_min`, `prm_geo`, `prm_mean`, `prm_prod`
2. 局部趋势与尾部：`tail3_mean`, `tail3_min`, `head3_mean`, `tail_slope`（末至多 4 步斜率）
3. 异常波动与结构：`max_drop`（最大单步跌落）、`min_pos_frac`、`frac_low_03`（$<0.3$ 步占比）、`frac_high_08`（$\ge 0.8$ 步占比）、`step_std`、`log1p(n_steps)`、`log1p(n_tokens)`
4. 题内相对位置：`z_prm_last_within_prob`、`z_prm_geo_within_prob`

经训练折标准化与类别平衡 L2 逻辑回归（`C=0.2`，L-BFGS-B）输出 $p_{2A}(t) \in (0, 1)$。

### 2.3 Stage 2B（`1-epoch` LoRA 领域适配 PRM）
- 底座：`Qwen2.5-Math-PRM-7B`（BF16，`max_len=4096` 保留头 `512` + 尾 `3584` Token 与末尾 `<extra_0>`）。
- 可训练参数：LoRA `r=16, alpha=32` 挂于 `q/k/v/o/gate/up/down_proj`，联合解冻奖励头 `score`（可训练参数 `53,225,986 / 7,136,700,932 = 0.7458%`）。
- 损失函数：类别平衡结果 BCE + 题内混杂样本对 Pairwise Ranking（$\lambda_{\text{pair}}=1.0$）；采用 `1 epoch` 早停权重（记为 `Stage2B_ep1`），避免分布内 2 epoch 过拟合尖峰，输出 $p_{2B}^{(1)}(t)$。

### 2.4 锁定三元零参数混合分数（`Hybrid_Tri_0last_2A_2Bep1`）
$$w_{\text{tri}}(t) = \frac{p_0(t) + p_{2A}(t) + p_{2B}^{(1)}(t)}{3}$$
- 备选双元零参数组合：`dual_zero_param`（$0.5 \, p_{2A}(t) + 0.5 \, p_{2B}^{(1)}(t)$），可在追求极限盲测准确率时选用；默认锁定 `tri_zero_param` 以兼顾 `DS-1017` 长截断池与 `unseen405` 的 `AURC` 全局稳健性。

---

## 3. 截断感知与解耦置信度（`CARE` + `WinSum_over_K`）

1. **加权答案选择**：调用 `compute_care_score(traces, weights=w, lam=0.5)`，在忽略截断/空答案的前提下，按总权重聚合等价答案簇选出胜出答案 $\hat{y}^*$。
2. **解耦风险置信度**：
   - `WinSum_over_K`（默认锁定）：
     $$C_{\text{wsk}}(x) = \frac{1}{|T|} \sum_{t \in T,\; \text{valid}(t),\; \hat{y}(t)=\hat{y}^*} w(t)$$
     同时对截断率（有效样本少于 $|T|$）、答案分歧与全票自信算错（低 $w(t)$）保持单调敏感。
   - `CARE_x_WinMeanP`：$C_{\text{care}} \cdot \bar{w}_{\text{win}}$（与 `WinSum_over_K` 在各指标上接近，同样消除全票错下界 `0.50` 盲区）。

---

## 4. 三层验证器门控异构自适应路由（`2 -> 4 -> 8`）

对应实现：[`route_hetero_problem`](../src/ricl_experiment/wodag_v2/router.py)（默认锁定参数 `tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule="WinSum_over_K"`）：

1. **Tier 1（$K=2$：1 条 $\mathcal{M}_A$ + 1 条 $\mathcal{M}_B$）**
   - 若两条轨迹均有效（未截断、答案非空、已打分）、规范化答案一致 **且** $\min(w(t_A^{(1)}), w(t_B^{(1)})) \ge 0.50$，则直接早停于 Tier 1 返回；否则进入 Tier 2。
2. **Tier 2（$K=4$：补充至各 2 条）**
   - 统计有效轨迹中最高票规范化答案的票数 $v_{\text{top}}$ 及其对应轨迹平均验证分 $\bar{w}_{\text{top}}$；若 $v_{\text{top}} \ge 3$ **且** $\bar{w}_{\text{top}} \ge 0.50$，则早停于 Tier 2 返回；否则进入 Tier 3。
3. **Tier 3（$K=8$：全量 4 条 $\mathcal{M}_A$ + 4 条 $\mathcal{M}_B$）**
   - 用完整异构候选池进行验证器加权投票并输出 `WinSum_over_K` 风险分数。

---

## 5. 双轨治理与验证门禁

1. **Track 1 / T5 Pilot 门禁（`check_pilot_gate`）**：
   - 相对同家族强基线 `Homo_Q38_K4_SC`：`Acc` 提升且 `QuestionGroup` 聚类 Bootstrap 双侧 $p < 0.05$；
   - `AURC` 低于 `Homo_Q38_K4_SC`；
   - 平均 Token 开销 $\le 65\%$ `Hetero_SC_K8` 且 $\le 110\%$ `Homo_Q38_K4_SC`。
2. **Track 2 / T9 只读与锁定纪律**：
   - 严禁修改或覆盖 `results/track2-frozen200/`；
   - 运行 [`run_wodag_v2_track2.py`](../scripts/run_wodag_v2_track2.py) 必须使用已锁定的 `LOCKED_VERIFIER` 与 `LOCKED_ROUTING`，不得针对测试集再调阈值。
