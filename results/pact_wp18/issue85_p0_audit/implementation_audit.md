# Issue #85 P0 实现审计报告（G0 交付物）

- **基准提交**：`5f3a249` · **当前 HEAD**：`5f3a249645f06c094236d18a537ecb1f5cacaac0` · **UTC**：`2026-12-15T04:01:45.627375+00:00`
- **只读红线**：`results/track2-frozen200/`、历史冻结报告、`wp18_pilot300_protocol_lock.json` 与本机原型 `FullPACT-baselines/` 零修改。

## 1. 历史决策入口清单与统一内核谱系

| 入口位置 | 原语义差异 / 历史行为 | 统一处置 |
| :--- | :--- | :--- |
| `src/ricl_experiment/pact/router.py` | 使用单条 `min(score)` 与票数阈值；存在 Ruff `I001`/`UP035` | 保留兼容接口，已修复 Ruff `I001`/`UP035` |
| `scripts/wp16_evaluators.py` | 累计支持度 `w1/(k+m)` 向量化重放 | 保留兼容历史表；新协议统一转由 `policy_engine.decide` |
| `scripts/run_pact_b3_v3_randomized_live.py` | `2->4->8` 在线硬件评测专有调度分支 | 列入历史版本，后续在线对照接入 `simulate_stream_online` |
| `scripts/run_wp17_stage2_eval.py` | `_load_score_map` 缺分静默填 `0.5`、短路径跳过、截断多余轨迹 | 保留历史兼容；新审计链完全改用 `load_raw_score_jsonl/rows` + `assemble_trace_paths` |
| `src/ricl_experiment/pact/support.py` | `_aggregate_weighted_clusters` 对同簇成员 `correct` 做 OR 合并 | 保留兼容函数；新增无真值 `aggregate_prefix_clusters_causal` 与 `audit_cluster_label_conflicts` |
| **`src/ricl_experiment/pact/policy_engine.py`（新）** | 纯函数 `decide(prefix, policy, config)` 统一离线/在线；显式拆分 K2 3 项条件 (`k2_both_valid & k2_same_answer & k2_distinct_families`) | 冻结容差 `PRUNE_EPS=1e-11`, `STABLE_GAP_EPS=1e-11`（不伪造合成家族标签） |

## 2. 本机历史原型只读哈希校验

- 原型目录存在：`True` · 全部 SHA-256 前缀匹配：`True`

## 3. P0.1 / P0.2 / P0.4 原始输入校验、最小复现与三项回归验收

- **P0.1 最小复现（K8 + K7 题组、空 `score_map`）**：`strict` 阻断并触发 `{'MISSING_SCORE': 15, 'MISSING_SLOT': 1}`；`lenient_frozen` 保留 `2/2` 题且分数全为 `0.0`（无 `0.5` 回填）。
- **现有数据集原始读取与 `strict` 装配**：全量绕过裁剪/回填，`Pilot-300`（300/300）、`Stage 2` 全 5 队列（10,400 条轨迹，异步物理乱序组数 `{'Math_Omni_Disjoint': 962, 'Homogeneous_Qwen36_35B': 200, 'CrossModel_GLM53_MiniMaxM31': 385, 'Open_MultiHop_QA_Hotpot': 386, 'Science_MCQ_MMLU_Pro': 387}`，逻辑槽位完备 0 违例）及 `DevMath-711`（6 源，仅 `Hard-201` 显式放行 `1162` 个已知来源冗余分键：`{'deepseek': 179, 'ds1017': 831, 'glm5_3': 152}`）全部通过。
- **P0.2 & P0.4 统一引擎重放（三项 `(accepted, canonical_answer, correct)` 回归，[`replay_diff.json`](replay_diff.json)）**：
  - `DevMath-711`（`2->4->6->8`, 40 阈值）：`Exact_Stop vs Full` = `0/0/0`、`P vs P_no_early_reject` = `0/0/0`、`A(S)>A(P)` = `0`、离线/在线一致性（40 题）= `0`、簇内正误冲突簇 `0` 个。
  - `Pilot-300`（`2->4->6->8` + 逐轨迹真实美元 `trace_cost_fn`）：全量 300 题 `P`/`S`/`Exact_Stop(K6)` 离线/在线决策失配 = `0/300`、USD 费用失配 = `0/300`；网格 `Exact_Stop vs Full` = `0/0/0`；OR 合并 vs 独立规范答案判分差异：`Full_PACT` = `0` 题、`Fixed_K6` = `0` 题。
  - `Pooled-Math-911`（历史 `2->4->8`）：`Exact_Stop vs Full` = `0/0/0`、`P vs P_no_early_reject` = `0/0/0`、`A(S)>A(P)` = `0`。

## 4. P0.3 去泄密盲审包与未决标签边界（锁版前零策略差窥视）

- 去重去标识盲审包 [`blind_review_pack.jsonl`](blind_review_pack.jsonl) 与 [`blind_review_worksheet.csv`](blind_review_worksheet.csv) 已生成：**`39`** 独立题 / **`62`** 候选答案条（合并自 `117` 条观测），状态：`PENDING_HUMAN_SIGNOFF`。
- 零泄漏门禁通过：严格白名单仅含随机编号、题面、参考答案、候选答案与人工判定栏；原始 `problem_id`、模型来源、机器判分、获胜簇与漏交类别全部隔离至 [`blind_review_private_mapping.json`](blind_review_private_mapping.json)。
- 待复核来源统计：Pilot-300 `NEEDS_AUDIT` `92` 条（`25` 题）、两臂获胜簇各 `6` / `6` 个、跨层漏交 `15` 题（T9 同构 `9` + Pilot-300 `6`），详见 [`grading_version_manifest.json`](grading_version_manifest.json)。

## 5. P0.5 费用账本、按策略消费分桶重试敏感性与 ReASC 核查

- **Pilot-300 账单审计（[`billing_ledger_audit.json`](billing_ledger_audit.json)）**：2,400 条中 `double_count_risk = 0`；生成截断 `146` 条 vs PRM 4096-token 截断 `0` 条；重试次数 `>1` 共 `136` 条，未记录重试废耗 `136` 条（合计额外尝试 `199` 次）。

| 全库统一补计口径 | Full-K8 总额 | `Full_PACT` Mean (`×K8`) | `Fixed_K6` Mean (`×K8`) | `rho_usd` [95% CI] | 五门筛查 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `recorded_lower`（原账单） | `$4.8902` | `$0.00912` (`55.96%`) | `$0.00963` (`59.08%`) | `0.9471` `[0.8603, 1.0253]` | `FAIL` |
| `median_retry_mid`（中位补计） | `$4.9699` | `$0.00927` (`55.96%`) | `$0.00979` (`59.12%`) | `0.9465` `[0.8601, 1.0246]` | `FAIL` |
| `conservative_upper`（P90 补计） | `$5.8002` | `$0.01081` (`55.89%`) | `$0.01148` (`59.40%`) | `0.9409` `[0.8521, 1.0213]` | `FAIL` |

- **按策略消费拆分的条件敏感性分析**（保持共享 `PK` 轨迹在两臂单价一致；原账单比 `rho = 0.9471`）：
  - 分桶：`PK` = `62` 条 / `93` 次、`K_only` = `17` 条 / `28` 次、`P_only` = `9` 条 / `16` 次、`neither` = `48` 条 / `62` 次。
  - `p90_per_model_cap`（单次缺账受同模型 P90 约束）：`rho ∈ [0.9090, 0.9751]`，是否跨过 `0.90` = `False`（常规口径下全部维持 `FAIL`）。
  - `protocol_max_output_stress`（同输入 + 协议最大输出 `24576` tokens 极端压力测试）：`rho ∈ [0.8536, 1.0105]`，是否跨过 `0.90` = `True`（**极端压力测试注记**：此界限假设每次缺失请求均打满最大输出，不代表真实费用或统计置信区间；**Pilot-300 原始预注册筛查仍维持 `FAIL`**）。
- **ReASC 原生 vs `ReASC_LTT` 适配版**：原生版（ACL 2026 Findings 1085）含 `K=1` 单样本置信直出与响应级置信度累积，现有 API 缓存 `has_logprobs=False` 不支持原生 token-logprob；仓内 `wp16_evaluators.py:L631` `ReASC_LTT` 以统一 `K=2` 起步并采用同批 `p_adapt` + Fixed40 校准（无额外模型调用成本）。

## 6. 受影响的历史论文表清单

- **Pilot-300 筛查表（旧表 2.4）**：保留原表作只读基准；待 `blind_review_pack.jsonl` / `blind_review_worksheet.csv` 人工签核完成后，按锁定主判分与分层账单敏感性输出对照行。
- **WP-16 / WP-17 历史冻结表（旧表 2.1–2.3）**：保持历史配置与原判分只读不变；新统一引擎对 WP-16 `2->4->8` 与 WP-17 T9 数学队列重放已核验全 0 `(accepted, canonical_answer, correct)` 三项失配。
