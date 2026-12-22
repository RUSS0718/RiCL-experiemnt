# Layer 3 (`P1.3–P1.4`, `B1–B4`, `G1`) 离线全景验证与基线锁定报告

- **Git HEAD**：`20e93c51355bfeecf48f65a5686bae4c41adc6d7` · **UTC**：`2026-12-15T06:18:53.908198+00:00`
- **主工作点口径**：`alpha = 0.15` · `budget_cap = 0.65× Full-K8` · 20 轮 GID 拆分 + 6-Fold LOSO + 5 队列 `p_zs`

## 一、H2 替代门禁、`S_Odd8` 无损收益与 `A` / `B` 公平锁定

- **H2 替代判决**：`h2_loso_pass_m80=False` · `h2_loso_pass_m320=False` · `beats_trunc_and_shuffles=False` -> **锁定 `A = Stable`**（保留 `S+C` 作为 `p_zs` 弱信号下的减费/保可行备选，不替代主臂 `Stable`）。
- **`S_Odd8` 无损奇数层证书**：`DevMath-711` 输出失配 = `0`、`saved_calls = 4156`（`odd_accept=781` / `odd_reject=3375`）；在 `M=80` `S` 工作点实测 `S_Odd8 / P` token 比 = **`0.99651`**（`M=320` = **`1.00372`**）。
- **无偏主键 `B` 锁定**：`M=80` 全流最高者 **`B2_DifficultyOnly`**（全流 `C100=81.6994`；非学习流式最高者 `K2_then_Exact8` `C100=81.3343`）；`M=320` 全流最高者 **`B2_DifficultyOnly`**（全流 `C100=80.1685`；非学习流式最高者 `K2_then_Exact8` `C100=79.8596`）。
- **`A` vs `B` 差值与 Layer 4 功效预警**：`M=80` 时 `A - B = -0.2528 pp`（联合分歧率 `q=0.025`）；`M=320` 时 `A - B = +0.0702 pp`（`q=0.0237`），且在无学习基线中 `A` 相对 `ReASC_LTT` / `K2_then_Exact8` 的优势同样不足 `1.0 pp`（详细功效判定留待 Layer 4 `10,000` 次模拟）。

## 二、全流服务主表（`DevMath-711`, `15% / 0.65×`, 未认证记 `0`）

| 策略臂 | `M=80` 可行 (/20) | `M=80` 全流 `C100` | `M=80` 均值 Tok | `M=80` Risk% | `M=320` 可行 (/20) | `M=320` 全流 `C100` | `M=320` 均值 Tok | LOSO (/6) `C100` (`M=80`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stable` | 20/20 | `81.45` | `61904` | `8.3523` | 20/20 | `80.24` | `63917` | 6/6 (`85.32`) |
| `S_Odd8` | 20/20 | `81.45` | `59746` | `8.3523` | 20/20 | `80.24` | `61246` | 6/6 (`85.32`) |
| `S+C` | 20/20 | `80.98` | `51078` | `8.5521` | 20/20 | `79.71` | `50597` | 6/6 (`85.10`) |
| `B2_DifficultyOnly` | 20/20 | `81.70` | `51665` | `8.3704` | 20/20 | `80.17` | `52308` | 6/6 (`85.97`) |
| `B2_PredContinueCorrect` | 20/20 | `80.86` | `49336` | `8.4855` | 20/20 | `79.76` | `51178` | 6/6 (`84.93`) |
| `B2_DirectNetUtility` | 20/20 | `81.08` | `49698` | `8.5864` | 20/20 | `79.63` | `52970` | 6/6 (`84.42`) |
| `P` | 20/20 | `79.82` | `60034` | `8.2582` | 20/20 | `79.26` | `61081` | 6/6 (`83.68`) |
| `Odd8` | 20/20 | `79.82` | `56598` | `8.2582` | 20/20 | `79.26` | `57452` | 6/6 (`83.68`) |
| `K2_then_Exact8` | 20/20 | `81.33` | `65022` | `8.4478` | 20/20 | `79.86` | `66079` | 6/6 (`85.67`) |
| `K6` | 20/20 | `80.51` | `75581` | `8.1117` | 20/20 | `79.38` | `75473` | 5/6 (`71.78`) |
| `ReASC_LTT` | 19/20 | `77.25` | `73538` | `8.0481` | 19/20 | `76.04` | `73538` | 3/6 (`43.29`) |
| `ReASC_native_k1_LTT` | 20/20 | `78.61` | `65545` | `8.4749` | 17/20 | `63.44` | `55456` | 5/6 (`70.95`) |
| `CT_SelectiveRisk_LTT` | 20/20 | `77.36` | `55856` | `7.3485` | 20/20 | `77.21` | `58026` | 5/6 (`69.06`) |
| `DualThr_LTT_matchedM` | 20/20 | `77.36` | `55856` | `7.3485` | 20/20 | `77.21` | `58026` | 5/6 (`69.06`) |
| `NextSample_StreamMarginal_LTT` | 20/20 | `80.25` | `62485` | `8.1502` | 20/20 | `78.85` | `64268` | 6/6 (`84.35`) |
| `F2R3_LTT` | 20/20 | `80.13` | `75251` | `8.449` | 20/20 | `78.95` | `75251` | 4/6 (`60.02`) |
| `F2R2_LTT` | 20/20 | `76.29` | `47135` | `8.3018` | 19/20 | `70.93` | `44709` | 6/6 (`81.42`) |
| `K2_then_Exact6` | 20/20 | `80.28` | `55596` | `8.3117` | 20/20 | `79.00` | `55823` | 6/6 (`84.23`) |
| `K4` | 20/20 | `78.58` | `61680` | `8.2958` | 20/20 | `77.32` | `61680` | 6/6 (`83.37`) |
| `K8` | 18/20 | `37.26` | `67412` | `4.0865` | 14/20 | `29.00` | `52864` | 4/6 (`18.22`) |
| `ESC_LTT` | 20/20 | `79.34` | `59412` | `8.2523` | 19/20 | `73.15` | `56374` | 6/6 (`85.15`) |
| `ASC_LTT` | 0/20 | `0.00` | `0` | `None` | 0/20 | `0.00` | `0` | 0/6 (`0.00`) |
| `Random_K_preset` | 20/20 | `78.93` | `74531` | `8.0062` | 20/20 | `77.89` | `74547` | 6/6 (`84.01`) |
| `Random_K_indep_weights` | 18/20 | `66.35` | `56788` | `7.6801` | 13/20 | `48.88` | `31455` | 5/6 (`69.34`) |

## 三、协议隔离对比（`CASE` / 非过滤原生臂 / `CT_MarginalError_LTT` / `NextSample_BatchAlloc`）

- **`CASE` 离线审计**：`has_logprobs = False`（缺失 `['logprobs', 'token_logprobs', 'top_logprobs']`）；当前缓存不可运行，开放权重复现方案见 [`baseline_registry.json`](baseline_registry.json)。
- **原生未认证基线（无 LTT）**：`F2R2_native` `C100=84.30` / Risk=`15.70%` / Tok=`47135`；`F2R3_native` `C100=85.53` / Risk=`14.47%` / Tok=`75251`；`ReASC_native_k1` `C100=85.32` / `k1_exits=350` / Risk=`14.68%` / Tok=`65545`。
- **隔离分母 `CT_MarginalError_LTT`**：`M=40` 边际误答界下 `20/20` 可行、全流 `C100=78.89`、条件风险=`10.0688%`、边际误答率=`8.9045%`（严禁与选择性风险表混比）。
- **隔离批预算 `NextSample_BatchAlloc`**：`10/20` 可行、全流 `C100=41.26`、Risk=`8.6785%`、Tok=`40102`。
- **单臂原生 `M=40` 审计参考**（主表中的 `NextSample_StreamMarginal_LTT` 与 `CT_SelectiveRisk_LTT` 均已按严格匹配 `M=80/320` 校准）：`NextSample_StreamMarginal_nativeM40` 全流 `C100=80.73`（`20/20`, Tok=`60127`）；`CT_SelectiveRisk_nativeM40` 全流 `C100=77.09`（`20/20`, Tok=`52524`）。

## 四、`B2`、`B3` 反事实审计与 `p_zs` 脆弱性总结

- **`B2` 监督对照要点**：在 `p_adapt` 下 `S+C`（`80.98`, 51k tok）降低约 17.5% token 但出现 `165` 例误拒正确答案，`B2_DifficultyOnly`（`81.70`, 52k tok）略高于 `S+C` 与 `B2_DirectNetUtility`（`81.08`）。而在 **`p_zs`（5/6 队列 `571` 题，缺 `B1_New140`）** 下，`S+C` 全流 `C100=73.04`（`19/20` 可行）大幅高于 `Stable`（`61.43`, `18/20`）。
- **`B3` 审计结论**：(1) `Continue vs Reject` 与监督继续结果严格代数等价（0 失配）；(2) 真反事实 `SubmitNow vs ContinueThen_S`（`n=711`）中 `DirectNetUtility - SeparateActionModels = -0.01290`（95% CI `[-0.03714, 0.00209]`，胜场 `1/20`）-> **`RETRACT_DIRECT_EFFECT_ALGO_CLAIM_KEEP_MECHANISM`**。

## 五、产出图表

- [`fig1_risk_cost_frontier.pdf`](figures/fig1_risk_cost_frontier.pdf) / [`fig1_risk_cost_frontier.png`](figures/fig1_risk_cost_frontier.png)
- [`fig2_m1_four_cell_intervention.pdf`](figures/fig2_m1_four_cell_intervention.pdf) / [`fig2_m1_four_cell_intervention.png`](figures/fig2_m1_four_cell_intervention.png)
- [`fig3_prefix_reachability_and_m2_m3.pdf`](figures/fig3_prefix_reachability_and_m2_m3.pdf) / [`fig3_prefix_reachability_and_m2_m3.png`](figures/fig3_prefix_reachability_and_m2_m3.png)
- [`fig4_loso_and_pzs_robustness.pdf`](figures/fig4_loso_and_pzs_robustness.pdf) / [`fig4_loso_and_pzs_robustness.png`](figures/fig4_loso_and_pzs_robustness.png)
