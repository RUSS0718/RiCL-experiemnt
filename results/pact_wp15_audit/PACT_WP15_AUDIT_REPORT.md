# PACT WP-15 Phase A Offline P0 Audit Report

- **Setup**: `n_perms=100`, `n_boot=2000`, `seed=42`, `elapsed=745.46s`, `0` API calls, `0` GPU hours.
- **Audits covered**: A1 (`Stop-Loss` renaming & split `accept_fc_esr`), A2 (Prop 1 VoI `P(W->R)` vs `P(R->W)` + `n_unique_problems` + cluster 95% CIs & Prop 2 `rho`), A3 (5-seed matched-budget random Stop-Loss), A4 (same-protocol `PACT_1Pass` sweep & Pareto frontier), A5 (strictly causal `StreamingLogitZAligner` + downward-shift guard).

## A2 Part 1 · Proposition 1 VoI Bidirectional Decomposition (`P(W->R)` vs `P(R->W)`)

### Hard-201 (`n_problems=201`, `n_groups=201`, `n_escalated_draws=5305`)

| max_v4 Bin | UniqProb (UniqGrp) | Share | Irrec Rate (95% CI) | P(W→R) | P(R→W) | Net Gain G (95% CI) | ExtraTok/Draw |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[0.0,0.2)` | 16 (16) | 16.5% | 35.6% [1.6%, 65.5%] | 6.62% | 4.68% | **+1.94pp** [-11.2, +16.2]pp | 109,799 |
| `[0.2,0.4)` | 19 (19) | 9.5% | 12.7% [0.0%, 32.8%] | 5.16% | 0.00% | **+5.16pp** [+0.0, +16.8]pp | 96,021 |
| `[0.4,0.6)` | 28 (28) | 24.9% | 20.1% [5.2%, 36.7%] | 2.42% | 0.91% | **+1.51pp** [-1.9, +5.6]pp | 86,372 |
| `[0.6,0.8)` | 29 (29) | 18.5% | 37.5% [14.0%, 59.9%] | 8.46% | 0.00% | **+8.46pp** [+1.5, +18.7]pp | 108,139 |
| `[0.8,1.0]` | 36 (36) | 30.6% | 23.0% [5.7%, 40.6%] | 13.86% | 0.00% | **+13.86pp** [+4.9, +24.7]pp | 112,840 |
| `All_Escalated` | 75 (75) | 100.0% | 26.1% [15.2%, 37.8%] | 7.99% | 1.00% | **+6.99pp** [+2.4, +12.4]pp | 103,280 |

### BeyondAIME-100 (`n_problems=100`, `n_groups=100`, `n_escalated_draws=1560`)

| max_v4 Bin | UniqProb (UniqGrp) | Share | Irrec Rate (95% CI) | P(W→R) | P(R→W) | Net Gain G (95% CI) | ExtraTok/Draw |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[0.0,0.2)` | 0 (0) | 0.0% | — | — | — | — | — |
| `[0.2,0.4)` | 1 (1) | 0.3% | 0.0% [0.0%, 0.0%] | 100.00% | 0.00% | **+100.00pp** [+100.0, +100.0]pp | 112,917 |
| `[0.4,0.6)` | 2 (2) | 2.0% | 100.0% [100.0%, 100.0%] | 0.00% | 0.00% | **+0.00pp** [+0.0, +0.0]pp | 125,333 |
| `[0.6,0.8)` | 3 (3) | 1.5% | 0.0% [0.0%, 0.0%] | 100.00% | 0.00% | **+100.00pp** [+100.0, +100.0]pp | 116,388 |
| `[0.8,1.0]` | 29 (29) | 96.3% | 38.6% [16.4%, 59.5%] | 16.11% | 0.00% | **+16.11pp** [+5.9, +27.5]pp | 119,727 |
| `All_Escalated` | 29 (29) | 100.0% | 39.1% [16.4%, 60.1%] | 17.24% | 0.00% | **+17.24pp** [+6.8, +28.6]pp | 119,772 |

### BlindDeepMath-100 (`n_problems=100`, `n_groups=100`, `n_escalated_draws=3323`)

| max_v4 Bin | UniqProb (UniqGrp) | Share | Irrec Rate (95% CI) | P(W→R) | P(R→W) | Net Gain G (95% CI) | ExtraTok/Draw |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[0.0,0.2)` | 0 (0) | 0.0% | — | — | — | — | — |
| `[0.2,0.4)` | 9 (9) | 7.5% | 91.9% [60.2%, 100.0%] | 0.00% | 0.00% | **+0.00pp** [+0.0, +0.0]pp | 160,952 |
| `[0.4,0.6)` | 29 (29) | 44.4% | 43.4% [21.0%, 66.3%] | 6.17% | 5.28% | **+0.88pp** [-10.9, +11.8]pp | 63,942 |
| `[0.6,0.8)` | 28 (28) | 35.8% | 40.9% [14.9%, 65.0%] | 2.53% | 0.42% | **+2.10pp** [-0.8, +6.9]pp | 31,926 |
| `[0.8,1.0]` | 8 (8) | 12.4% | 32.9% [0.0%, 77.8%] | 0.00% | 5.35% | **-5.35pp** [-26.0, +0.0]pp | 86,926 |
| `All_Escalated` | 44 (44) | 100.0% | 44.8% [28.5%, 61.0%] | 3.64% | 3.16% | **+0.48pp** [-5.0, +5.9]pp | 62,579 |

### frozen200 (`n_problems=200`, `n_groups=200`, `n_escalated_draws=1660`)

| max_v4 Bin | UniqProb (UniqGrp) | Share | Irrec Rate (95% CI) | P(W→R) | P(R→W) | Net Gain G (95% CI) | ExtraTok/Draw |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[0.0,0.2)` | 0 (0) | 0.0% | — | — | — | — | — |
| `[0.2,0.4)` | 2 (2) | 1.6% | 26.9% [0.0%, 100.0%] | 0.00% | 0.00% | **+0.00pp** [+0.0, +0.0]pp | 356,261 |
| `[0.4,0.6)` | 3 (3) | 11.7% | 58.2% [0.0%, 100.0%] | 0.00% | 0.00% | **+0.00pp** [+0.0, +0.0]pp | 323,253 |
| `[0.6,0.8)` | 10 (10) | 26.3% | 55.0% [16.1%, 93.0%] | 0.00% | 0.00% | **+0.00pp** [+0.0, +0.0]pp | 149,539 |
| `[0.8,1.0]` | 19 (19) | 60.5% | 16.1% [3.3%, 35.7%] | 14.54% | 2.19% | **+12.35pp** [-2.3, +30.8]pp | 123,810 |
| `All_Escalated` | 24 (24) | 100.0% | 31.4% [10.4%, 54.1%] | 8.80% | 1.33% | **+7.47pp** [-1.3, +20.1]pp | 157,517 |

### GPQA-Diamond (`n_problems=198`, `n_groups=198`, `n_escalated_draws=11877`)

| max_v4 Bin | UniqProb (UniqGrp) | Share | Irrec Rate (95% CI) | P(W→R) | P(R→W) | Net Gain G (95% CI) | ExtraTok/Draw |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[0.0,0.2)` | 4 (4) | 1.1% | 0.0% [0.0%, 0.0%] | 0.00% | 0.00% | **+0.00pp** [+0.0, +0.0]pp | 106,807 |
| `[0.2,0.4)` | 53 (53) | 21.9% | 17.3% [5.4%, 32.2%] | 3.93% | 0.00% | **+3.93pp** [+0.6, +8.5]pp | 78,822 |
| `[0.4,0.6)` | 97 (97) | 51.6% | 5.9% [1.0%, 12.0%] | 1.44% | 1.61% | **-0.18pp** [-2.2, +2.0]pp | 61,805 |
| `[0.6,0.8)` | 67 (67) | 22.0% | 2.9% [0.0%, 8.0%] | 0.96% | 0.92% | **+0.04pp** [-2.3, +2.1]pp | 57,197 |
| `[0.8,1.0]` | 18 (18) | 3.5% | 0.0% [0.0%, 0.0%] | 0.00% | 0.00% | **+0.00pp** [+0.0, +0.0]pp | 11,573 |
| `All_Escalated` | 150 (150) | 100.0% | 7.5% [3.3%, 12.5%] | 1.81% | 1.04% | **+0.77pp** [-0.8, +2.5]pp | 63,265 |

## A1 + A2 Part 2 · Proposition 2 Stop-Loss Trade-Off (`rho`) & Split Accept/Stop-Loss Rates

| Dataset | SL Rate (95% CI) | ΔC_save Tok (95% CI) | ΔA_loss pp (95% CI) | ρ (pp / 10k tok, 95% CI) | P(W→R\|B) / P(R→W\|B) | 1Pass Acc-FC / SL-FC (StopLoss) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Hard-201 | 10.1% [6.5, 14.1] | 9,746 [6,082, 13,831] | +0.29 [-0.38, +1.01] | 0.301 [-0.366, 1.146] | 5.5% / 2.6% | 1P `3.65%` / SL `3.65%` (`10.1%`) |
| BlindDeepMath-100 | 10.9% [5.7, 17.1] | 10,735 [3,724, 19,293] | +0.10 [-1.08, +1.38] | 0.093 [-1.217, 1.468] | 4.2% / 3.3% | 1P `4.54%` / SL `4.54%` (`10.9%`) |
| BeyondAIME-100 | 0.2% [0.0, 0.6] | 251 [0, 708] | +0.04 [+0.00, +0.12] | 1.592 [0.000, 8.856] | 19.1% / 0.0% | 1P `7.62%` / SL `7.62%` (`0.2%`) |
| frozen200 | 1.0% [0.0, 2.5] | 3,479 [0, 8,770] | +0.00 [+0.00, +0.00] | 0.000 [0.000, 0.000] | 0.0% / 0.0% | 1P `1.53%` / SL `1.53%` (`1.0%`) |
| DS_GLM_frozen200 | 3.5% [1.5, 6.0] | 4,132 [1,654, 7,173] | +0.78 [+0.10, +1.60] | 1.876 [0.352, 4.601] | 22.0% / 0.0% | 1P `0.64%` / SL `0.64%` (`3.5%`) |
| GPQA-Diamond | 28.8% [23.4, 34.3] | 21,628 [14,954, 29,388] | +0.69 [-0.04, +1.55] | 0.320 [-0.023, 0.668] | 3.1% / 0.7% | 1P `0.78%` / SL `0.78%` (`28.8%`) |
| Blind2026-90 | 4.4% [1.6, 8.0] | 6,025 [1,799, 11,255] | +0.09 [+0.00, +0.27] | 0.147 [0.000, 0.406] | 2.0% / 0.0% | 1P `0.00%` / SL `0.00%` (`4.4%`) |

## A3 · Matched-Budget Random Stop-Loss Control (`5` seeds + Cluster Bootstrap)

| Dataset | q_cond | PACT_1Pass (Acc / Tok / R@80) | PACT_StopLoss (Acc / Tok / R@80 / ρ) | Random_SL 5-Seed Mean (Acc / Tok / R@80 / ρ) | Δ(SL − Rand_s0): ΔAcc (p), ΔRisk@80 (p) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Hard-201 | 38.2% | 85.49% / 79,194 / 5.91% | 85.20% / 69,448 / 5.92% / 0.298 | 84.76% / 68,844 / 6.17% / 0.704 | `+0.49pp` (0.1064), `-0.31pp` (0.3073) |
| BlindDeepMath-100 | 32.7% | 75.32% / 50,180 / 10.67% | 75.22% / 39,445 / 10.78% / 0.093 | 75.28% / 43,395 / 10.59% / 0.051 | `-0.06pp` (0.9780), `+0.19pp` (0.9090) |
| BeyondAIME-100 | 1.4% | 85.61% / 68,429 / 5.89% | 85.57% / 68,178 / 5.89% / 1.592 | 85.57% / 68,163 / 5.88% / 1.409 | `-0.01pp` (0.9470), `+0.00pp` (1.0000) |
| frozen200 | 12.0% | 94.72% / 41,634 / 1.08% | 94.72% / 38,156 / 1.08% / 0.000 | 94.66% / 40,098 / 1.08% / 0.403 | `+0.07pp` (0.2264), `+0.00pp` (1.0000) |
| DS_GLM_frozen200 | 21.0% | 93.41% / 32,352 / 0.03% | 92.64% / 28,220 / 0.03% / 1.864 | 93.15% / 29,725 / 0.03% / 1.002 | `-0.48pp` (0.0945), `-0.01pp` (1.0000) |
| GPQA-Diamond | 48.0% | 91.99% / 80,965 / 3.24% | 91.30% / 59,337 / 2.91% / 0.319 | 91.79% / 62,755 / 3.24% / 0.112 | `-0.52pp` (0.0355), `-0.29pp` (0.3613) |
| Blind2026-90 | 31.8% | 98.89% / 58,578 / 0.00% | 98.80% / 52,554 / 0.00% / 0.149 | 98.87% / 53,368 / 0.00% / 0.046 | `-0.04pp` (0.7341), `+0.00pp` (1.0000) |

## A4 · Same-Protocol One-Sided Sweep & Pareto Frontier

### Hard-201 (Locked StopLoss Pareto: Tok-Acc=`False`, Tok-AURC=`True`, Tok-Risk80=`False`, DominatedBy1PassTau=`True`)

| Strategy | AvgTok ↓ | Acc ↑ | AURC ↓ | Risk@80% ↓ | Acc-FC-ESR | StopLoss | Pareto (T-Acc / T-AURC / T-R80) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PACT_1Pass_t0.10` | 65,674 | 85.17% | 0.06325 | 6.29% | 7.94% | 0.0% | False / True / True |
| `PACT_1Pass_t0.20` | 68,286 | 85.21% | 0.06285 | 6.19% | 7.40% | 0.0% | True / False / False |
| `PACT_1Pass_t0.30` | 71,972 | 85.36% | 0.06242 | 5.99% | 6.08% | 0.0% | True / False / False |
| `PACT_1Pass_t0.40` | 75,772 | 85.45% | 0.06212 | 5.99% | 4.51% | 0.0% | True / False / False |
| `PACT_1Pass_t0.50` | 79,194 | 85.49% | 0.06183 | 5.91% | 3.65% | 0.0% | True / True / False |
| `PACT_1Pass_t0.60` | 83,292 | 85.54% | 0.06146 | 5.68% | 3.14% | 0.0% | True / True / True |
| `PACT_1Pass_t0.70` | 89,422 | 85.54% | 0.06142 | 5.63% | 2.90% | 0.0% | False / True / True |
| `PACT_1Pass_t0.80` | 96,338 | 85.54% | 0.06181 | 5.63% | 2.22% | 0.0% | False / False / False |
| `PACT_StopLoss_T2_lo0.30` | 73,412 | 85.41% | 0.06201 | 5.91% | 3.65% | 5.3% | True / True / False |
| `PACT_StopLoss_T2_lo0.40` | 72,001 | 85.28% | 0.06216 | 5.91% | 3.65% | 6.9% | False / True / False |
| `PACT_StopLoss_T2_lo0.50_Locked` | 69,448 | 85.20% | 0.06227 | 5.92% | 3.65% | 10.1% | False / True / False |
| `PACT_StopLoss_T2_lo0.60` | 66,325 | 85.18% | 0.06234 | 5.89% | 3.65% | 13.4% | False / True / True |
| `Fixed_Hetero_K2_p_adapt` | 34,416 | 82.02% | 0.07118 | 8.83% | 0.00% | 0.0% | True / True / True |
| `Fixed_Hetero_K4_p_adapt` | 68,796 | 83.61% | 0.06471 | 6.71% | 0.00% | 0.0% | False / False / False |
| `Fixed_Hetero_K8_p_adapt` | 137,456 | 85.57% | 0.06014 | 5.59% | 0.00% | 0.0% | True / True / True |
| `Consensus_K2Accept_K4Stop_p_adapt` | 45,300 | 83.61% | 0.06686 | 7.17% | 6.61% | 20.1% | True / True / True |
| `Random_StopLoss_Matched_s0` | 69,035 | 84.71% | 0.06341 | 6.23% | 3.65% | 9.8% | False / False / False |
| `B_NoGate_VerVote_p_adapt` | 61,729 | 85.19% | 0.06399 | 6.62% | 8.31% | 0.0% | True / True / True |
| `ESC_W2_Hetero` | 59,130 | 83.58% | 0.08897 | 8.43% | 0.00% | 0.0% | False / False / False |
| `MS_Weighted_k2+4` | 44,502 | 83.14% | 0.12256 | 11.95% | 0.00% | 0.0% | True / False / False |

### BeyondAIME-100 (Locked StopLoss Pareto: Tok-Acc=`False`, Tok-AURC=`False`, Tok-Risk80=`False`, DominatedBy1PassTau=`False`)

| Strategy | AvgTok ↓ | Acc ↑ | AURC ↓ | Risk@80% ↓ | Acc-FC-ESR | StopLoss | Pareto (T-Acc / T-AURC / T-R80) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PACT_1Pass_t0.10` | 61,905 | 84.98% | 0.04170 | 6.08% | 9.22% | 0.0% | True / True / True |
| `PACT_1Pass_t0.20` | 61,973 | 84.98% | 0.04169 | 6.08% | 9.22% | 0.0% | False / True / False |
| `PACT_1Pass_t0.30` | 64,092 | 85.19% | 0.04142 | 6.12% | 8.87% | 0.0% | True / True / False |
| `PACT_1Pass_t0.40` | 66,076 | 85.45% | 0.04059 | 5.75% | 8.50% | 0.0% | True / True / True |
| `PACT_1Pass_t0.50` | 68,429 | 85.61% | 0.04069 | 5.89% | 7.62% | 0.0% | True / False / False |
| `PACT_1Pass_t0.60` | 71,913 | 85.81% | 0.04052 | 5.85% | 5.46% | 0.0% | True / False / False |
| `PACT_1Pass_t0.70` | 74,953 | 85.93% | 0.04031 | 5.64% | 3.61% | 0.0% | True / False / True |
| `PACT_1Pass_t0.80` | 79,082 | 86.00% | 0.03993 | 5.47% | 2.99% | 0.0% | True / False / True |
| `PACT_StopLoss_T2_lo0.30` | 68,429 | 85.61% | 0.04069 | 5.89% | 7.62% | 0.0% | True / False / False |
| `PACT_StopLoss_T2_lo0.40` | 68,384 | 85.57% | 0.04069 | 5.89% | 7.62% | 0.0% | False / False / False |
| `PACT_StopLoss_T2_lo0.50_Locked` | 68,178 | 85.57% | 0.04069 | 5.89% | 7.62% | 0.2% | False / False / False |
| `PACT_StopLoss_T2_lo0.60` | 67,995 | 85.57% | 0.04069 | 5.89% | 7.62% | 0.4% | True / False / False |
| `Fixed_Hetero_K2_p_adapt` | 34,329 | 81.04% | 0.04820 | 8.11% | 0.00% | 0.0% | True / True / True |
| `Fixed_Hetero_K4_p_adapt` | 68,667 | 82.92% | 0.03545 | 6.62% | 0.00% | 0.0% | False / True / False |
| `Fixed_Hetero_K8_p_adapt` | 137,287 | 86.00% | 0.03113 | 6.25% | 0.00% | 0.0% | False / True / False |
| `Consensus_K2Accept_K4Stop_p_adapt` | 45,620 | 82.72% | 0.04362 | 6.26% | 7.32% | 19.8% | True / True / True |
| `Random_StopLoss_Matched_s0` | 68,198 | 85.58% | 0.04069 | 5.89% | 7.62% | 0.2% | True / False / False |
| `B_NoGate_VerVote_p_adapt` | 61,905 | 84.98% | 0.04170 | 6.08% | 9.22% | 0.0% | True / True / True |
| `ESC_W2_Hetero` | 58,880 | 82.98% | 0.09718 | 9.32% | 0.00% | 0.0% | True / False / False |
| `MS_Weighted_k2+4` | 46,192 | 82.72% | 0.13070 | 12.83% | 0.00% | 0.0% | False / False / False |

### BlindDeepMath-100 (Locked StopLoss Pareto: Tok-Acc=`False`, Tok-AURC=`False`, Tok-Risk80=`False`, DominatedBy1PassTau=`False`)

| Strategy | AvgTok ↓ | Acc ↑ | AURC ↓ | Risk@80% ↓ | Acc-FC-ESR | StopLoss | Pareto (T-Acc / T-AURC / T-R80) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PACT_1Pass_t0.10` | 44,939 | 75.54% | 0.05438 | 11.53% | 7.50% | 0.0% | True / False / False |
| `PACT_1Pass_t0.20` | 44,946 | 75.54% | 0.05430 | 11.53% | 7.50% | 0.0% | False / False / False |
| `PACT_1Pass_t0.30` | 45,621 | 75.54% | 0.05420 | 11.53% | 7.21% | 0.0% | False / False / False |
| `PACT_1Pass_t0.40` | 47,585 | 75.36% | 0.05425 | 11.06% | 5.95% | 0.0% | False / False / False |
| `PACT_1Pass_t0.50` | 50,180 | 75.32% | 0.05307 | 10.67% | 4.54% | 0.0% | False / False / False |
| `PACT_1Pass_t0.60` | 54,817 | 75.17% | 0.05072 | 10.97% | 2.05% | 0.0% | False / False / False |
| `PACT_1Pass_t0.70` | 58,834 | 75.11% | 0.04840 | 11.11% | 0.07% | 0.0% | False / True / False |
| `PACT_1Pass_t0.80` | 65,870 | 75.00% | 0.04891 | 11.25% | 0.00% | 0.0% | False / False / False |
| `PACT_StopLoss_T2_lo0.30` | 48,256 | 75.32% | 0.05313 | 10.67% | 4.54% | 0.9% | False / False / False |
| `PACT_StopLoss_T2_lo0.40` | 46,188 | 75.32% | 0.05321 | 10.74% | 4.54% | 2.5% | False / False / False |
| `PACT_StopLoss_T2_lo0.50_Locked` | 39,445 | 75.22% | 0.05322 | 10.78% | 4.54% | 10.9% | False / False / False |
| `PACT_StopLoss_T2_lo0.60` | 36,750 | 75.19% | 0.05220 | 10.70% | 4.54% | 17.2% | False / False / False |
| `Fixed_Hetero_K2_p_adapt` | 17,583 | 73.65% | 0.05984 | 13.00% | 0.00% | 0.0% | True / True / True |
| `Fixed_Hetero_K4_p_adapt` | 35,207 | 75.22% | 0.04988 | 10.57% | 0.00% | 0.0% | True / True / True |
| `Fixed_Hetero_K8_p_adapt` | 70,522 | 75.00% | 0.04891 | 11.25% | 0.00% | 0.0% | False / False / False |
| `Consensus_K2Accept_K4Stop_p_adapt` | 27,267 | 75.20% | 0.05421 | 10.78% | 4.71% | 31.3% | True / True / True |
| `Random_StopLoss_Matched_s0` | 43,655 | 75.28% | 0.05305 | 10.59% | 4.54% | 10.4% | True / False / False |
| `B_NoGate_VerVote_p_adapt` | 44,939 | 75.54% | 0.05438 | 11.53% | 7.50% | 0.0% | True / False / False |
| `ESC_W2_Hetero` | 44,229 | 72.87% | 0.09920 | 13.65% | 0.00% | 0.0% | False / False / False |
| `MS_Weighted_k2+4` | 38,040 | 73.38% | 0.13915 | 14.25% | 0.00% | 0.0% | False / False / False |

### frozen200 (Locked StopLoss Pareto: Tok-Acc=`False`, Tok-AURC=`False`, Tok-Risk80=`False`, DominatedBy1PassTau=`False`)

| Strategy | AvgTok ↓ | Acc ↑ | AURC ↓ | Risk@80% ↓ | Acc-FC-ESR | StopLoss | Pareto (T-Acc / T-AURC / T-R80) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PACT_1Pass_t0.10` | 41,124 | 94.72% | 0.00618 | 1.08% | 1.70% | 0.0% | False / False / False |
| `PACT_1Pass_t0.20` | 41,124 | 94.72% | 0.00618 | 1.08% | 1.70% | 0.0% | False / False / False |
| `PACT_1Pass_t0.30` | 41,124 | 94.72% | 0.00618 | 1.08% | 1.70% | 0.0% | False / False / False |
| `PACT_1Pass_t0.40` | 41,168 | 94.72% | 0.00615 | 1.08% | 1.64% | 0.0% | False / False / False |
| `PACT_1Pass_t0.50` | 41,634 | 94.72% | 0.00610 | 1.08% | 1.53% | 0.0% | False / False / False |
| `PACT_1Pass_t0.60` | 41,798 | 94.72% | 0.00603 | 1.08% | 1.38% | 0.0% | False / False / False |
| `PACT_1Pass_t0.70` | 42,757 | 94.72% | 0.00597 | 1.07% | 1.14% | 0.0% | False / False / False |
| `PACT_1Pass_t0.80` | 45,397 | 94.71% | 0.00598 | 1.05% | 1.14% | 0.0% | False / False / False |
| `PACT_StopLoss_T2_lo0.30` | 41,616 | 94.72% | 0.00610 | 1.08% | 1.53% | 0.0% | False / True / False |
| `PACT_StopLoss_T2_lo0.40` | 41,171 | 94.72% | 0.00611 | 1.08% | 1.53% | 0.1% | False / True / False |
| `PACT_StopLoss_T2_lo0.50_Locked` | 38,156 | 94.72% | 0.00613 | 1.08% | 1.53% | 1.0% | False / False / False |
| `PACT_StopLoss_T2_lo0.60` | 38,036 | 94.72% | 0.00613 | 1.08% | 1.53% | 1.1% | True / True / False |
| `Fixed_Hetero_K2_p_adapt` | 20,877 | 93.77% | 0.00732 | 1.08% | 0.00% | 0.0% | True / True / True |
| `Fixed_Hetero_K4_p_adapt` | 41,647 | 94.07% | 0.00523 | 0.62% | 0.00% | 0.0% | False / True / True |
| `Fixed_Hetero_K8_p_adapt` | 83,528 | 94.50% | 0.00487 | 0.62% | 0.00% | 0.0% | False / True / False |
| `Consensus_K2Accept_K4Stop_p_adapt` | 28,361 | 94.10% | 0.00647 | 1.08% | 1.29% | 10.8% | True / True / False |
| `Random_StopLoss_Matched_s0` | 40,157 | 94.65% | 0.00615 | 1.08% | 1.53% | 0.9% | False / False / False |
| `B_NoGate_VerVote_p_adapt` | 41,124 | 94.72% | 0.00618 | 1.08% | 1.70% | 0.0% | False / False / False |
| `ESC_W2_Hetero` | 40,044 | 94.37% | 0.01617 | 1.44% | 0.00% | 0.0% | False / False / False |
| `MS_Weighted_k2+4` | 35,723 | 94.20% | 0.02878 | 2.80% | 0.00% | 0.0% | True / False / False |

### GPQA-Diamond (Locked StopLoss Pareto: Tok-Acc=`False`, Tok-AURC=`False`, Tok-Risk80=`True`, DominatedBy1PassTau=`True`)

| Strategy | AvgTok ↓ | Acc ↑ | AURC ↓ | Risk@80% ↓ | Acc-FC-ESR | StopLoss | Pareto (T-Acc / T-AURC / T-R80) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PACT_1Pass_t0.10` | 41,616 | 91.86% | 0.03221 | 3.91% | 4.75% | 0.0% | True / True / True |
| `PACT_1Pass_t0.20` | 46,127 | 91.95% | 0.03128 | 3.70% | 4.44% | 0.0% | True / True / False |
| `PACT_1Pass_t0.30` | 61,739 | 91.90% | 0.02946 | 3.43% | 2.67% | 0.0% | False / False / False |
| `PACT_1Pass_t0.40` | 73,969 | 92.04% | 0.02917 | 3.64% | 1.59% | 0.0% | True / False / False |
| `PACT_1Pass_t0.50` | 80,965 | 91.99% | 0.02828 | 3.24% | 0.78% | 0.0% | False / True / False |
| `PACT_1Pass_t0.60` | 84,863 | 91.92% | 0.02675 | 3.16% | 0.51% | 0.0% | False / True / False |
| `PACT_1Pass_t0.70` | 86,268 | 91.92% | 0.02672 | 3.16% | 0.51% | 0.0% | False / True / False |
| `PACT_1Pass_t0.80` | 87,404 | 91.92% | 0.02669 | 3.16% | 0.51% | 0.0% | False / True / False |
| `PACT_StopLoss_T2_lo0.30` | 76,987 | 91.88% | 0.02831 | 3.24% | 0.78% | 5.0% | False / True / False |
| `PACT_StopLoss_T2_lo0.40` | 69,930 | 91.48% | 0.02868 | 3.15% | 0.78% | 13.8% | False / False / False |
| `PACT_StopLoss_T2_lo0.50_Locked` | 59,337 | 91.30% | 0.02877 | 2.91% | 0.78% | 28.8% | False / False / True |
| `PACT_StopLoss_T2_lo0.60` | 50,789 | 91.54% | 0.02851 | 2.98% | 0.78% | 44.7% | False / True / True |
| `Fixed_Hetero_K2_p_adapt` | 22,264 | 91.29% | 0.03361 | 4.20% | 0.00% | 0.0% | True / True / True |
| `Fixed_Hetero_K4_p_adapt` | 44,552 | 91.54% | 0.03374 | 3.18% | 0.00% | 0.0% | False / False / True |
| `Fixed_Hetero_K8_p_adapt` | 89,090 | 91.92% | 0.04148 | 3.16% | 0.00% | 0.0% | False / False / False |
| `Consensus_K2Accept_K4Stop_p_adapt` | 29,883 | 91.55% | 0.03225 | 3.92% | 3.58% | 9.2% | True / True / True |
| `Random_StopLoss_Matched_s0` | 62,968 | 91.82% | 0.02860 | 3.20% | 0.78% | 28.4% | False / False / False |
| `B_NoGate_VerVote_p_adapt` | 41,616 | 91.86% | 0.03221 | 3.91% | 4.75% | 0.0% | True / True / True |
| `ESC_W2_Hetero` | 39,514 | 91.73% | 0.04126 | 3.94% | 0.00% | 0.0% | True / False / False |
| `MS_Weighted_k2+4` | 36,069 | 91.63% | 0.04998 | 4.88% | 0.00% | 0.0% | True / False / False |

## A5 · Strictly Causal `StreamingLogitZAligner` (Zero Unobserved-Trace Leak + DownGuard)

- Source (`Hard-201`): `logit_mean=+1.4876`, `logit_std=2.4887`.

### GPQA-Diamond (`n=198`)

| Strategy | AvgK (Buf/Prob) | AvgTok ↓ | Acc ↑ | AURC ↓ | Risk@80% ↓ | StopLoss | RecInt / RecFlip / TC_FalseInt / TC_Harm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `PACT_1Pass_t0.5__Raw` | 6.03 (0.00) | 80,965 | 91.99% | 0.02828 | 3.24% | 0.0% | 91.5% / 15.7% / **79.7%** / 0.233% |
| `PACT_1Pass_t0.5__StreamLogitZ_Causal` | 3.84 (3.66) | 58,533 | 91.94% | 0.02974 | 3.33% | 0.0% | 59.6% / 7.7% / **50.9%** / 0.045% |
| `PACT_1Pass_t0.5__StreamLogitZ_Causal_DownGuard` | 3.84 (3.66) | 58,533 | 91.94% | 0.02974 | 3.33% | 0.0% | 59.6% / 7.7% / **50.9%** / 0.045% |
| `PACT_StopLoss_T2_lo0.50__Raw` | 4.88 (0.00) | 59,337 | 91.30% | 0.02877 | 2.91% | 28.8% | 91.5% / 6.0% / **78.7%** / 0.215% |
| `PACT_StopLoss_T2_lo0.50__StreamLogitZ_Causal` | 3.79 (3.61) | 56,185 | 91.79% | 0.02962 | 3.39% | 4.7% | 65.5% / 5.1% / **53.5%** / 0.085% |
| `PACT_StopLoss_T2_lo0.50__StreamLogitZ_Causal_DownGuard` | 3.79 (3.61) | 56,185 | 91.79% | 0.02962 | 3.39% | 4.7% | 65.5% / 5.1% / **53.5%** / 0.085% |

### frozen200 (`n=200`)

| Strategy | AvgK (Buf/Prob) | AvgTok ↓ | Acc ↑ | AURC ↓ | Risk@80% ↓ | StopLoss | RecInt / RecFlip / TC_FalseInt / TC_Harm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `PACT_1Pass_t0.5__Raw` | 2.56 (0.00) | 41,634 | 94.72% | 0.00610 | 1.08% | 0.0% | 0.0% / 0.0% / **0.3%** / 0.000% |
| `PACT_1Pass_t0.5__StreamLogitZ_Causal` | 3.40 (3.24) | 51,121 | 94.59% | 0.00605 | 1.01% | 0.0% | 20.4% / 0.0% / **19.5%** / 0.144% |
| `PACT_1Pass_t0.5__StreamLogitZ_Causal_DownGuard` | 2.56 (2.42) | 41,634 | 94.72% | 0.00610 | 1.08% | 0.0% | 0.0% / 0.0% / **0.3%** / 0.000% |
| `PACT_StopLoss_T2_lo0.50__Raw` | 2.52 (0.00) | 38,156 | 94.72% | 0.00613 | 1.08% | 1.0% | 0.0% / 0.0% / **0.3%** / 0.000% |
| `PACT_StopLoss_T2_lo0.50__StreamLogitZ_Causal` | 3.13 (3.02) | 40,885 | 94.42% | 0.00616 | 0.88% | 10.5% | 48.4% / 0.0% / **21.1%** / 0.161% |
| `PACT_StopLoss_T2_lo0.50__StreamLogitZ_Causal_DownGuard` | 2.52 (2.40) | 38,156 | 94.72% | 0.00613 | 1.08% | 1.0% | 0.0% / 0.0% / **0.3%** / 0.000% |

### BlindDeepMath-100 (`n=100`)

| Strategy | AvgK (Buf/Prob) | AvgTok ↓ | Acc ↑ | AURC ↓ | Risk@80% ↓ | StopLoss | RecInt / RecFlip / TC_FalseInt / TC_Harm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `PACT_1Pass_t0.5__Raw` | 4.23 (0.00) | 50,180 | 75.32% | 0.05307 | 10.67% | 0.0% | 21.9% / 2.3% / **18.1%** / 0.489% |
| `PACT_1Pass_t0.5__StreamLogitZ_Causal` | 4.45 (4.30) | 51,930 | 75.26% | 0.05205 | 10.69% | 0.0% | 47.5% / 2.3% / **22.7%** / 0.578% |
| `PACT_1Pass_t0.5__StreamLogitZ_Causal_DownGuard` | 4.45 (4.30) | 51,930 | 75.26% | 0.05205 | 10.69% | 0.0% | 47.5% / 2.3% / **22.7%** / 0.578% |
| `PACT_StopLoss_T2_lo0.50__Raw` | 3.79 (0.00) | 39,445 | 75.22% | 0.05322 | 10.78% | 10.9% | 21.5% / 0.5% / **17.4%** / 0.326% |
| `PACT_StopLoss_T2_lo0.50__StreamLogitZ_Causal` | 3.96 (3.86) | 40,751 | 74.90% | 0.05145 | 10.67% | 14.8% | 49.3% / 1.4% / **23.4%** / 0.385% |
| `PACT_StopLoss_T2_lo0.50__StreamLogitZ_Causal_DownGuard` | 3.96 (3.86) | 40,751 | 74.90% | 0.05145 | 10.67% | 14.8% | 49.3% / 1.4% / **23.4%** / 0.385% |

