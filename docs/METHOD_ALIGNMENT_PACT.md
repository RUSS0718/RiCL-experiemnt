# PACT · 方法对齐与算法规格书

**版本**：`PACT`（Prefix-Causal Adaptive Cross-Family Test-Time Scaling，2026-12-09）  
**实现真源**：[`src/ricl_experiment/pact/`](../src/ricl_experiment/pact/__init__.py)（保留 [`src/ricl_experiment/wodag_v2/`](../src/ricl_experiment/wodag_v2/__init__.py) 兼容层）  
**论文蓝图**：[PAPER_STORY_PACT.md](PAPER_STORY_PACT.md)  
**升级评测真源**：[`results/pact_upgrade/PACT_UPGRADE_REPORT.md`](../results/pact_upgrade/PACT_UPGRADE_REPORT.md)  
**权重清单**：[`results/wodag_v2_checkpoints/CHECKPOINTS_MANIFEST.json`](../results/wodag_v2_checkpoints/CHECKPOINTS_MANIFEST.json)

---

## 1. 黑盒 API 信息条件与输入表示

本框架严格面向**无法访问生成器 Token Logits 或内部隐状态、仅观测自然语言推理文本、Token 统计与结束原因（`finish_reason`）的黑盒强推理 API**。给定问题 $x$ 与两个异构模型家族 $\mathcal{M}_A, \mathcal{M}_B$（上限各 $K_{\max}=4$ 条轨迹，联合上限 $K=8$）：
- 每条轨迹 $\tau_i$ 包含：提取的规范化答案 $\hat{y}(\tau_i)$（经严格前缀等价聚类得到）、长度截断标记 `is_length_truncated`、跳过验证标记 `skip_prm`、Token 开销 `total_tokens`、以及过程奖励模型返回的步级正类概率序列 $s(\tau_i) = (s_1, \dots, s_L)$。
- 若轨迹触发长度截断或未提取出有效答案，`skip_prm = True`，验证权重置 `0.0`。
- **严格前缀因果不变性**：所有等价答案聚类、验证器打分与早停门控仅访问当前已生成的轨迹前缀（$K=2$、$K=4$ 或 $K=8$），严禁读取任何未揭示轨迹或跨题统计量（`tests/test_pact.py::test_pact_causal_prefix_invariance` 强保障）。

---

## 2. Tri-View Hybrid Verifier（`src/ricl_experiment/pact/verifier.py`）

### 2.1 三组正交验证信号
1. **`Zero-Shot Terminal Prior` ($p_{\mathrm{zs}}$)**：取底座 PRM 最后一个步骤分隔符的正类概率 $p_{\mathrm{zs}}(\tau_i) = s_L$。
2. **`Trajectory Structural Calibrator` ($p_{\mathrm{stat}}$)**：严格从单条有效轨迹的 $s(\tau_i)$ 提取 16 维无前视泄漏特征（5 维基础聚合、4 维局部尾部趋势、7 维异常波动与长度特征），经训练折标准化和类别平衡 L2 逻辑回归（`C=0.2`，17 个标量参数）输出 $p_{\mathrm{stat}}(\tau_i)$；另提供 14 维去长度诊断变体 `STEP_FEATURE_NAMES_NO_LENGTH` 与先验还原函数 `prior_adjust_prob`。
3. **`Outcome-Adapted PRM Head` ($p_{\mathrm{adapt}}$)**：基于 PRM 初始化的 1-epoch LoRA 适配器（`Qwen2.5-Math-PRM-7B` 仅训 `0.7458%` 参数，`53,225,986 / 7,136,700,932`，BF16 `1750.51s` / 约 `\$0.17`；跨架构 `RLHFlow/Llama3.1-8B-PRM-Deepseek-Data` 仅训 `0.5196%` 参数，`41,943,040 / 8,072,204,288`，`1191.26s`），联合类别平衡结果 BCE 与题内成对排序损失（$\lambda_{\text{pair}}=1.0$）输出 $p_{\mathrm{adapt}}(\tau_i)$。

### 2.2 组合模式与单前向轻量化变体
- **`Tri-View Hybrid Verifier`**（默认等权无额外融合超参）：
  $$v_{\mathrm{tri}}(\tau_i) = \frac{p_{\mathrm{zs}}(\tau_i) + p_{\mathrm{stat}}(\tau_i) + p_{\mathrm{adapt}}(\tau_i)}{3}$$
- **`Outcome-Adapted PRM Head` / `OnePass_S2B_Tri`**（干净集/低延迟推荐变体）：仅单次 7B PRM 前向（`0.37s/题`），直接采用 $p_{\mathrm{adapt}}$ 或从 $p_{\mathrm{adapt}}$ 步级输出派生结构特征后与 $p_{\mathrm{adapt}}$ 等权平均。

---

## 3. Truncation-Penalized Consensus Support（`TPCS`, `src/ricl_experiment/pact/support.py`）

全面移除旧版未参与决策的 `lam` 与 `CARE` 冗余调用，直接在有效非截断轨迹上完成等价答案加权聚类并计算归一化获胜支持度：
$$\hat{y}^* = \arg\max_{c} \sum_{i \in \mathcal{V},\; \hat{y}(\tau_i) = c} v(\tau_i), \qquad \mathrm{TPCS}_K(x) = \frac{1}{K} \sum_{i \in \mathcal{W}_{\mathrm{valid}}} v(\tau_i)$$
其中 $\mathcal{V}$ 为当前池内未截断且成功提取答案的轨迹集合，$\mathcal{W}_{\mathrm{valid}} = \{i \in \mathcal{V} : \hat{y}(\tau_i) = \hat{y}^*\}$，$K = |T|$ 为当前池全量采样数（含被过滤的截断与无答案轨迹）。

为严格检验各机制贡献，`compute_tpcs_support` 支持 4 组正交消融变体：
- `no_filter_no_penalty`（`A0`）：保留含答案的截断轨迹参投，分母为 $K_{\mathrm{ans}}$；
- `filter_only_kvalid`（`A1`）：过滤截断与空答案，分母为 $K_{\mathrm{valid}}$（剥离 $1/K$ 分母惩罚）；
- `filter_unweighted_k`（`A2`）：过滤 + 分母 $1/K$，权重全部置 `1.0`（剥离验证器加权）；
- `full_tpcs`（`A3`，默认）：过滤 + 验证器加权 + 分母 $1/K$。

---

## 4. Prefix-Causal Tiered Router（`src/ricl_experiment/pact/router.py`）

默认锁定参数 `PactRoutingConfig(mode="2to4to8", tier1_tau=0.50, tier2_tau=0.50, tier2_min_votes=3, support_variant="full_tpcs")`：
1. **Tier 1（$K=2$：1 条 $\mathcal{M}_A$ + 1 条 $\mathcal{M}_B$）**：仅在 `[pair[0], pair[1]]` 内聚类；若均非截断且有效、规范答案一致 **且** $\min(v(\tau_A^{(1)}), v(\tau_B^{(1)})) \ge 0.50$，早停返回。
2. **Tier 2（$K=4$：扩至各 2 条）**：仅在 4 条前缀内聚类；若最高票规范答案有效票数 $\ge 3$ **且**对应平均验证分 $\ge 0.50$，早停返回。
3. **Tier 3（$K=8$：全量各 4 条）**：在完整 8 轨异构池上执行 `TPCS` 加权选择与风险评分输出。

---

## 5. 选择性风险评价与单调保序后校准（`evaluation.py` & `calibration_posthoc.py`）

1. **统一评价口径**：以精确 tie-averaged `AURC`、剥离基础准确率差异的 `E-AURC`（$\mathrm{AURC} - \mathrm{AURC}_{\mathrm{opt}}$）与等覆盖率选择性风险 **`Risk@Coverage`**（`50%/70%/80%/90%/95%/100%`）评价风险排序质量，配合按 `question_group_id` 聚簇的配对 Bootstrap（`n_boot=2000`）双侧有限重采样 $p$ 值。
2. **单调保序后校准**：通过正斜率 Platt Scaling（$a > 0$）与加极小严格序破平项（$\epsilon=10^{-9}$）的 PAVA Isotonic 回归，仅在 Track 1 开发集拟合后零调参迁移至目标集，在保持 `AURC / E-AURC / Risk@Coverage` **严格不变**的前提下压低题级 `ECE` 与 `Brier`。
3. **双轨与只读纪律**：严守 `results/track2-frozen200/` 只读不改；`fresh2025` 必须绑定无 `aime_2025` 训练数据的 `lora_no_a25_ep1` 与 `stage2a_16d_no_aime2025_model.json`。
