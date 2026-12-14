# WP-17 Round 2 · T5 阶段综合判据与验证实验协议锁定报告

- **锁定 UTC 时间**：`2026-12-13T14:34:00.197392+00:00`
- **主推论文叙事主线**：`Signed_ExactStop_SelectiveAlloc_FiniteSample_AsyncServing (A+B+C+E core, D diagnostic)`
- **核心门禁通过状态 (`A+B+C+E`)**：`True`

## 1. Round 1 五条方向门禁审计与最强反面解释

| 方向 | 门禁结论 | 核心实证依据 | 最强反面竞争解释 |
| :--- | :---: | :--- | :--- |
| `A_stopping_mechanism` | **PASS** | exact_max_tok_diff=0.0, LODO Prefix_Decomp_K4 sign_hit=79.66% / MAE=5.03pp | When terminal coverage q_term is near extreme corners (<0.25 or >0.92), residual token difference |C_V - C_S| is sensitive to pruning tie-breaking and shrink factor m. |
| `B_allocation_value` | **PASS** | Math710 shuffle delta=+13.96pp; Pooled-Math Q4 gain=+34.80pp; Fresh live B3 gain=+15.00pp | On narrow-difficulty homogeneous math with tuned static K, frozen Random-K Mixture matches or slightly beats Full-PACT C100 at 0.65x unless heterogeneous/harder items force K-adaptivity. |
| `C_risk_certification` | **PASS** | Math-710 0.65x N=100 Full-PACT C100=6.65 (p_cert=0.1) -> N=400 C100=69.3 (p_cert=1.0) | Clopper-Pearson binomial certification creates finite-sample threshold effects for N<=200 that vanish at N>=400, making multiplicity M and risk margin primary drivers. |
| `D_prefix_prediction` | **PASS** | OOF Conformal PI90=81.25%, LODO MAE=6.48pp; ANOVA within-prob suffix noise share=27.43% | Prefix K<=4 Ridge cost predictor still exhibits budget overrun (7-12%) in equal-cost regret when N_k4>=32 vs Always Full-PACT (0.49pp), due in part to irreducible suffix variance. |
| `E_serving_throughput` | **PASS** | Live C=8 ProblemAsync_SlotSteal speedup=+52.10% (util=78.52%) vs TierSync_Block6=-42.97% | At C>=16 on small batches N<=36, critical-path serial LLM tail still caps utilization below Fixed-K8 unless batch size N scales proportionally with C. |

## 2. Direction C 样本量功效分层规划（风险认证功效 vs 策略差异检验功效独立设计）

- **二项风险认证功效 (`M=12`，对照 `M=40`)**：最小校准样本推荐 `{'math_strict_r3_a10': 250, 'math_strict_r5_a10': 600, 'math_mod_r5_a15': 200, 'qa_science_r5_a15': 200, 'ref_m40_r5_a10': 800}`；主队列 `Math_Omni_Disjoint` 设为 `N_cal=250`（`r=0.03` 通过率 `92.36%`、`r=0.05` 通过率 `48.84%` `@α=0.10`；Random-K 互斥后半段 `125` 题 `@α=0.15, r=0.05` 通过率 `73.41%`）；4 个副队列 (`N_cal=100`) 定位于 `α=0.15` 域与合并分析。
- **配对策略差异 MDE（80% power, p_disc=0.18）**：`N_eval=100 -> 11.88 pp`、主队列 `250 -> 7.51 pp`、全 5 队列合并汇总 `N_eval=650 -> 4.66 pp`（`3.00 pp` 基准需 `N_eval >= 1568`）。

## 3. 已冻结 Stage 2 / T9 确认性实验协议（只读不可变）

| 验证数据集 | `N_cal / N_eval / Total` | `K_max` | 生成模型（仅双平台） |
| :--- | :---: | :---: | :--- |
| `Math_Omni_Disjoint` | `250 / 250 / 500` | `K=8` | `DeepSeek-V4.1 + glm-5.3-flash` |
| `Open_MultiHop_QA_Hotpot` | `100 / 100 / 200` | `K=8` | `DeepSeek-V4.1 + Qwen3.6-35B-A3B` |
| `Science_MCQ_MMLU_Pro` | `100 / 100 / 200` | `K=8` | `DeepSeek-V4.1 + Qwen3.6-35B-A3B` |
| `Homogeneous_Qwen36_35B` | `100 / 100 / 200` | `K=8` | `Qwen3.6-35B-A3B (8x homogeneous)` |
| `CrossModel_GLM53_MiniMaxM31` | `100 / 100 / 200` | `K=8` | `glm-5.3-flash + MiniMax-M3.1-Flash` |
