# RiCL-woDAG v2 · 方法对齐与算法规格书

**版本**：`RiCL-woDAG v2`（Phase 0–4 全量收官终版，2026-12-09）  
**实现真源**：[`src/ricl_experiment/wodag_v2/`](../src/ricl_experiment/wodag_v2/__init__.py)  
**论文蓝图**：[PAPER_STORY_WODAG_V2.md](PAPER_STORY_WODAG_V2.md)  
**权重清单**：[`results/wodag_v2_checkpoints/CHECKPOINTS_MANIFEST.json`](../results/wodag_v2_checkpoints/CHECKPOINTS_MANIFEST.json)

---

## 1. 黑盒 API 信息条件与输入表示

本方法严格针对**无法访问生成器 Token Logits 或内部隐状态、仅能观测自然语言推理文本、Token 统计与结束原因（`finish_reason`）的黑盒 API 推理模型**。给定题目 $x$ 与两个异构强推理模型家族 $\mathcal{M}_A$、$\mathcal{M}_B$（默认最高各采样 $K_{\max}=4$ 条轨迹，联合上限 $K=8$）：
- 每条生成轨迹 $t$ 包含：提取出的规范化答案 $\hat{y}(t)$（由 `_cluster_equivalent_answers` 等价聚类得到）、长度截断标记 `is_length_truncated`、跳过验证标记 `skip_prm`、Token 开销 `total_tokens`，以及按步骤切分送入过程奖励模型（默认 `Qwen2.5-Math-PRM-7B`）得到的步级正例概率序列 $s(t) = (s_1, \dots, s_L)$。
- 若轨迹触发长度截断或未提取出有效答案，`skip_prm = True`，验证权重固定记为 $w(t) = 0$。
- **因果前缀约束**：所有验证器特征与等价答案聚类严格仅在**当前已观测到的轨迹前缀**（Tier 1 仅 $K=2$、Tier 2 仅 $K=4$、Tier 3 为 $K=8$）内计算，严禁读取任何未揭示轨迹或跨题/跨批次统计量（`tests/test_wodag_v2.py::test_causal_prefix_invariance_router` 强保障）。

---

## 2. 混合过程验证器规格（`Hybrid_Tri_16d`）与跨架构适配

### 2.1 Stage 0（零样本基线特征）
- 取最后一个步骤分隔符的正类概率 $p_0(t) = s_L$（记为 `Stage0_last`）。

### 2.2 Stage 2A（纯单轨迹 16 维步级轨迹校准，不微调验证器权重）
严格仅从单条有效轨迹的 $s(t)$ 提取 **16 维单轨迹统计特征**（彻底消除同题候选池相对分布 `z_prm_*_within_prob`，零跨轨迹前视泄漏）：
1. 基础聚合（5 维）：`prm_last`, `prm_min`, `prm_geo`, `prm_mean`, `prm_prod`
2. 局部趋势与尾部（4 维）：`tail3_mean`, `tail3_min`, `head3_mean`, `tail_slope`（末至多 4 步斜率）
3. 异常波动与结构（7 维）：`max_drop`（最大单步跌落）、`min_pos_frac`、`frac_low_03`（$<0.3$ 步占比）、`frac_high_08`（$\ge 0.8$ 步占比）、`step_std`、`log1p(n_steps)`、`log1p(n_tokens)`

经训练折标准化与类别平衡 L2 逻辑回归（`C=0.2`，L-BFGS-B，17 个可训练标量参数：16 维权重 + 1 维偏置；`apply_prior_shift=False`）得到 $p_{2A}(t) \in (0, 1)$。防污染外推实验（`fresh2025`）严格切换无 `aime_2025` 样本拟合的 `stage2a_16d_no_aime2025_model.json`。

### 2.3 Stage 2B（基于 PRM 初始化的 `1-epoch` 轨迹级结果验证器适配）
- **主底座**：`Qwen2.5-Math-PRM-7B`（BF16，`max_len=4096` 保留头 `512` + 尾 `3584` Token 与末尾 `<extra_0>`，1-pass 多步前向）。LoRA `r=16, alpha=32` 挂于 `q/k/v/o/gate/up/down_proj`，联合解冻奖励头 `score`（`53,225,986 / 7,136,700,932 = 0.7458%` 可训练参数）。
- **损失与早停**：类别平衡结果 BCE + 题内混杂样本对 Pairwise Ranking（$\lambda_{\text{pair}}=1.0$）；采用与 2-epoch 余弦调度对齐的 **`1 epoch` 早停权重**（`Stage2B_ep1`），单次 RTX 4080 SUPER 训练约 `1750.5s`（约 `\$0.144`），输出末步概率 $p_{2B}^{(1)}(t)$。
- **跨架构泛化适配（`RLHFlow/Llama3.1-8B-PRM-Deepseek-Data`）**：将 `<step_i>\n\n` 多轮对话模板与特殊 `+`/`-` token logit 差分封装为单次前向 1-pass（与官方逐轮前向最大概率差实测仅 `0.000157`）；相同 `r=16, alpha=32` LoRA 配置仅微调 `41,943,040 / 8,072,204,288 = 0.5196%` 参数（1-epoch BF16），无需改动路由与融合超参即复现同级别收益。

### 2.4 锁定三元等权混合分数与轻量化 1-pass 变体
- **主锁定版本（`Hybrid_Tri_16d` / `tri_zero_param`）**：
  $$w_{\text{tri}}(t) = \frac{p_0(t) + p_{2A}(t) + p_{2B}^{(1)}(t)}{3}$$
  三元组合层采用零额外超参的等权平均 $(1/3, 1/3, 1/3)$（全局不重拟合堆叠权重）。在 RTX 4080 SUPER 上双前向合计 `0.63s/题`（`Stage0` `103.5ms/trace` + `Stage2B_ep1` `140.6ms/trace`）。
- **单前向轻量化变体（`RiCL_OnePass_S2B_Tri`）**：将 `Stage 2A` 16 维特征直接改从 `Stage2B_ep1` 单次前向步级概率提取（仅需 1 次 7B 推理，**`0.37s/题`**），在 `frozen200` 上取得 `Acc=0.9472, AURC=0.00527, AvgTok=43,035`。

---

## 3. 截断感知过滤、加权投票与归一化获胜支持度（`CARE` + `WinSum_over_K`）

1. **截断感知过滤与验证器加权投票**：调用 `compute_care_score(local_traces, weights=w, lam=0.5)`，将触发长度截断或空答案轨迹权重置零并过滤，仅在有效轨迹上按验证器权重 $w(t)$ 聚合等价答案簇选出胜出答案 $\hat{y}^*$。
2. **归一化获胜支持度置信度（`WinSum_over_K`，默认锁定）**：
   $$C_{\text{wsk}}(x) = \frac{1}{|T|} \sum_{t \in T,\; \text{valid}(t),\; \hat{y}(t)=\hat{y}^*} w(t)$$
   同时融合截断率（分母始终为全池 $|T|$）、答案分歧度与胜出簇验证器绝对质量。

---

## 4. 三层验证器门控异构自适应路由（`2 -> 4 -> 8`）

对应实现：[`route_hetero_problem`](../src/ricl_experiment/wodag_v2/router.py)（默认锁定 `tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, conf_rule="WinSum_over_K", lam=0.5`）：

1. **Tier 1（$K=2$：1 条 $\mathcal{M}_A$ + 1 条 $\mathcal{M}_B$）**：仅在 `[pair[0], pair[1]]` 内聚类；若均有效、答案一致**且** $\min(w(t_A^{(1)}), w(t_B^{(1)})) \ge 0.50$ 则早停返回。
2. **Tier 2（$K=4$：补充至各 2 条）**：仅在 4 条前缀内聚类；若最高票规范化答案有效票数 $v_{\text{top}} \ge 3$ **且**对应平均验证分 $\bar{w}_{\text{top}} \ge 0.50$ 则早停返回。
3. **Tier 3（$K=8$：全量各 4 条）**：在完整异构池执行截断过滤与验证器加权投票，输出最终答案与 `WinSum_over_K` 风险分数。

---

## 5. 统一评估口径、双轨门禁与复现脚本清单

1. **精确 `AURC` 与保守双侧 $p$ 值**（[`evaluation.py`](../src/ricl_experiment/wodag_v2/evaluation.py)）：`n_draws=100` 逐 draw 精确调和数 tie-averaged `AURC`，`n_boot=2000` 个 `question_group_id` 簇自助样本，双侧有限重采样 $p = \min(1,\, (2\min(n_{\le 0}, n_{\ge 0}) + 1)/(B + 1))$。
2. **双轨与防污染纪律**：
   - `results/track2-frozen200/` 保持严格只读（禁止覆盖）；
   - `fresh2025`（`AIME 2025 + HMMT Feb 2025`）必须绑定 `lora_no_a25_ep1` + `stage2a_16d_no_aime2025_model.json`；
   - 大体积 LoRA 二进制权重 `.safetensors` 经 `.gitignore` 隔离于普通 Git 历史，所有 4 套适配器均有 `CHECKPOINTS_MANIFEST.json` SHA-256 记录。
3. **Phase 0–4 端到端脚本索引**（均位于 `scripts/`）：
   - Phase 0（无泄漏审计）：`run_wodag_v2_phase0.py`
   - Phase 1（`frozen200` 锁定盲测 & AutoDL 训练/打分）：`collect_wodag_v2_frozen200.py`, `autodl_train_and_score_phase1.py`, `run_wodag_v2_track2.py`
   - Phase 2（解耦消融 / ESC+ASC / 成本 / 7B & MiMo 裁判）：`run_wodag_v2_phase2.py`, `autodl_gpu_sprint_p2_p4.py`, `eval_phase2_7b_judge_and_alt_prm.py`
   - Phase 3（双数据集深度诊断）：`run_wodag_v2_phase3.py --dataset-mode hard201|frozen200`
   - Phase 4（P1-a/b/c 泛化 + P2 Llama3.1 跨架构）：`prepare_phase4_datasets.py`, `collect_wodag_v2_phase4.py`, `prepare_prm_bundle.py`, `autodl_score_phase4.py`, `run_wodag_v2_phase4.py`
