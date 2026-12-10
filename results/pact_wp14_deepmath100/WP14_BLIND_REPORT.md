# WP-14 Pre-Registered Zero-Tuning Blind Evaluation Report

- **GPU**: `NVIDIA GeForce RTX 4080 SUPER` (`bfloat16`, `sdpa`)
- **LoRA SHA256 verified**: `af8239b2ecc60aee9db3d2d2b6accc97cdc9f08a263f72f8011637d2cd8c9687`
- **Post-hoc tuning**: **ZERO** (threshold `0.50`/`0.30`, Hard-201 Platt `slope=4.58477925`, Hard-201 ModelSwitch weights `DS=0.7861, Q38=0.7973` strictly locked prior to trace collection).

## 1. Trace-Level Verifier Discrimination & Calibration (AutoDL Same-GPU BF16)

| Dataset | Verifier | n_scored | Trace AUROC ↑ | Trace ECE ↓ | Mean GPU ms/trace |
| :--- | :--- | :---: | :---: | :---: | :---: |
| BlindDeepMath-100 | `p_zs` | 785 | 0.6574 | 0.21143 | 98.92 ms |
| BlindDeepMath-100 | `p_adapt` | 785 | 0.8313 | 0.07069 | 134.14 ms |
| BlindDeepMath-100 | `Dual` | 785 | 0.8078 | 0.09132 | 233.06 ms |
| BlindDeepMath-100 | `RF_1.5B_last` | 785 | 0.8044 | 0.09374 | 25.95 ms |
| BlindDeepMath-100 | `RF_7B_last` | 785 | 0.6437 | 0.28161 | 97.77 ms |
| BlindDeepMath-100 | `RF_7B_mean` | 785 | 0.6406 | 0.25969 | 97.77 ms |
| Blind2026-90 | `p_zs` | 698 | 0.5501 | 0.20516 | 133.97 ms |
| Blind2026-90 | `p_adapt` | 698 | 0.8625 | 0.26655 | 187.46 ms |
| Blind2026-90 | `Dual` | 698 | 0.7547 | 0.23468 | 321.43 ms |
| Blind2026-90 | `RF_1.5B_last` | 698 | 0.8334 | 0.29299 | 32.69 ms |
| Blind2026-90 | `RF_7B_last` | 698 | 0.4697 | 0.04767 | 132.66 ms |
| Blind2026-90 | `RF_7B_mean` | 698 | 0.5646 | 0.02869 | 132.66 ms |

## 2. Main Strategy & Baseline Comparison — BlindDeepMath-100 (Primary, n=100)

| Config | Acc ↑ | AvgTok ↓ | AURC ↓ | E-AURC ↓ | Risk@80% ↓ | ECE_raw | ECE_Platt | FC-ESR | USD/1k | E2E Par(s) | Ver ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PACT_1Pass_t0.5` | 75.32% | 50,180 | 0.05307 | 0.01849 | 10.67% | 0.17944 | 0.11369 | 4.54% | $25.145 | 294.6s | 560 |
| `PACT_1Pass_t0.3` | 75.54% | 45,621 | 0.05420 | 0.02023 | 11.53% | 0.18147 | 0.10597 | 7.21% | $22.858 | 269.6s | 496 |
| `PACT_Dual_t0.5` | 74.26% | 45,910 | 0.05921 | 0.02148 | 11.10% | 0.11555 | 0.11587 | 6.81% | $23.039 | 271.0s | 862 |
| `PACT_Dual_t0.3` | 74.23% | 45,054 | 0.05981 | 0.02199 | 11.41% | 0.11588 | 0.11499 | 7.50% | $22.609 | 266.4s | 845 |
| `PACT_p_zs_t0.5` | 74.26% | 46,625 | 0.08479 | 0.04706 | 11.38% | 0.07041 | 0.13446 | 6.80% | $23.350 | 274.8s | 383 |
| `A_Ungated_SC` | 72.92% | 44,939 | 0.09919 | 0.05723 | 13.76% | 0.09437 | 0.17109 | 7.50% | $22.470 | 264.7s | 0 |
| `B_NoGate_VerVote_p_adapt` | 75.54% | 44,939 | 0.05438 | 0.02041 | 11.53% | 0.18200 | 0.10376 | 7.50% | $22.517 | 265.1s | 487 |
| `C_Gate_Unweighted_p_adapt` | 72.80% | 50,180 | 0.08050 | 0.03816 | 14.05% | 0.08582 | 0.16872 | 4.54% | $25.145 | 294.6s | 560 |
| `Fixed_Hetero_K4_p_adapt` | 75.22% | 35,207 | 0.04988 | 0.01493 | 10.57% | 0.18897 | 0.11517 | 0.00% | $17.655 | 144.5s | 527 |
| `Fixed_Hetero_K8_p_adapt` | 75.00% | 70,522 | 0.04891 | 0.01342 | 11.25% | 0.19272 | 0.14187 | 0.00% | $35.364 | 162.5s | 1053 |
| `Fixed_Hetero_K4_Dual` | 74.33% | 35,207 | 0.05118 | 0.01359 | 10.53% | 0.14648 | 0.14891 | 0.00% | $17.693 | 144.9s | 915 |
| `Fixed_Hetero_K8_Dual` | 74.00% | 70,522 | 0.04926 | 0.01078 | 11.25% | 0.16566 | 0.14517 | 0.00% | $35.439 | 163.3s | 1830 |
| `Fixed_Hetero_K4_RF15B` | 74.00% | 35,207 | 0.05367 | 0.01505 | 12.75% | 0.18064 | 0.13763 | 0.00% | $17.613 | 144.1s | 102 |
| `Fixed_Hetero_K8_RF15B` | 74.00% | 70,522 | 0.05322 | 0.01475 | 13.75% | 0.20845 | 0.13928 | 0.00% | $35.281 | 161.6s | 204 |
| `Fixed_Hetero_K4_RF7B_mean` | 74.70% | 35,207 | 0.05789 | 0.02137 | 11.89% | 0.04261 | 0.15351 | 0.00% | $17.641 | 144.3s | 384 |
| `Fixed_Hetero_K8_RF7B_mean` | 76.00% | 70,522 | 0.04953 | 0.01691 | 12.50% | 0.09564 | 0.12831 | 0.00% | $35.336 | 162.2s | 768 |
| `RF_1.5B_t0.3` | 74.76% | 45,054 | 0.05891 | 0.02267 | 12.51% | 0.17369 | 0.11005 | 7.50% | $22.536 | 265.6s | 93 |
| `RF_7B_last_t0.3` | 74.45% | 44,959 | 0.08764 | 0.05048 | 12.61% | 0.09591 | 0.15438 | 7.50% | $22.514 | 265.2s | 354 |
| `RF_7B_mean_t0.3` | 76.45% | 44,959 | 0.07246 | 0.04104 | 12.61% | 0.08822 | 0.13216 | 7.50% | $22.514 | 265.2s | 354 |
| `RF_1.5B_t0.5` | 74.55% | 48,175 | 0.05857 | 0.02173 | 12.71% | 0.18283 | 0.11047 | 6.34% | $24.097 | 283.2s | 98 |
| `RF_7B_last_t0.5` | 74.45% | 44,976 | 0.08756 | 0.05040 | 12.61% | 0.09674 | 0.15444 | 7.50% | $22.523 | 265.3s | 354 |
| `RF_7B_mean_t0.5` | 76.45% | 44,959 | 0.07246 | 0.04104 | 12.61% | 0.08822 | 0.13216 | 7.50% | $22.514 | 265.2s | 354 |
| `RF_1.5B_t0.7` | 74.21% | 58,832 | 0.05646 | 0.01861 | 13.49% | 0.19988 | 0.12497 | 2.07% | $29.429 | 336.9s | 131 |
| `RF_7B_last_t0.7` | 74.45% | 45,119 | 0.08754 | 0.05038 | 12.61% | 0.09791 | 0.15465 | 7.50% | $22.594 | 266.2s | 357 |
| `RF_7B_mean_t0.7` | 76.45% | 44,959 | 0.07246 | 0.04104 | 12.61% | 0.08822 | 0.13216 | 7.50% | $22.514 | 265.2s | 354 |
| `MS_Weighted_k2+4` | 73.38% | 38,040 | 0.13915 | 0.09866 | 14.25% | 0.15721 | 0.19178 | 8.74% | $19.020 | 128.6s | 0 |
| `MS_Weighted_k4+4` | 73.00% | 47,062 | 0.10081 | 0.05921 | 14.42% | 0.11864 | 0.18418 | 10.00% | $23.531 | 129.6s | 0 |
| `MS_VoteOnly_k2+4+p_adapt` | 73.56% | 38,040 | 0.07201 | 0.03210 | 13.25% | 0.16357 | 0.09257 | 8.74% | $19.061 | 129.0s | 421 |
| `MS_GateVote_k2+4_gt0.5+p_adapt` | 74.43% | 43,974 | 0.06242 | 0.02517 | 11.51% | 0.16681 | 0.08755 | 4.37% | $22.036 | 150.4s | 506 |
| `MS_GateVote_k2+4_gt0.3+p_adapt` | 73.56% | 39,529 | 0.07102 | 0.03111 | 13.03% | 0.16528 | 0.09417 | 8.20% | $19.807 | 134.5s | 440 |
| `ESC_W2_Hetero` | 72.87% | 44,229 | 0.09920 | 0.05707 | 13.65% | 0.09565 | 0.17203 | 10.08% | $22.114 | 315.0s | 0 |
| `ASC_p0.90_Hetero` | 72.51% | 48,658 | 0.08575 | 0.04249 | 14.57% | 0.08228 | 0.17055 | 4.46% | $24.329 | 404.0s | 0 |
| `Homo_DS_K4_SC` | 69.03% | 20,611 | 0.11095 | 0.05546 | 16.92% | 0.10220 | 0.18982 | 0.00% | $10.306 | 48.1s | 0 |
| `Homo_Q38_K4_SC` | 73.77% | 49,911 | 0.08447 | 0.04523 | 11.25% | 0.12230 | 0.18591 | 0.00% | $24.956 | 158.5s | 0 |
| `Ungated_Hetero_K8_SC` | 72.48% | 70,522 | 0.05607 | 0.01272 | 14.64% | 0.06645 | 0.16749 | 0.00% | $35.261 | 394.4s | 0 |

### Paired Cluster Bootstrap (`n_boot=2000`, PACT_1Pass_t0.5 - Baseline) — BlindDeepMath-100 (Primary, n=100)

| Comparison | ΔAcc | ΔTokens | ΔAURC (p-val) | ΔE-AURC (p-val) | ΔRisk@80% (p-val) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `PACT_1Pass_t0.5_vs_ESC_W2_Hetero` | +0.0245 (0.1784) | +5951.0 | -0.04613 (< 0.001) | -0.03858 (< 0.001) | -0.02978 (0.1804) |
| `PACT_1Pass_t0.5_vs_A_Ungated_SC` | +0.0240 (0.1744) | +5241.0 | -0.04613 (< 0.001) | -0.03874 (< 0.001) | -0.03086 (0.1774) |
| `PACT_1Pass_t0.5_vs_MS_Weighted_k2+4` | +0.0194 (0.3383) | +12140.5 | -0.08608 (< 0.001) | -0.08017 (< 0.001) | -0.03571 (0.1074) |
| `PACT_1Pass_t0.5_vs_MS_GateVote_k2+4_gt0.5+p_adapt` | +0.0089 (0.5752) | +6205.6 | -0.00936 (0.1974) | -0.00668 (0.1454) | -0.00837 (0.6242) |
| `PACT_1Pass_t0.5_vs_B_NoGate_VerVote_p_adapt` | -0.0022 (0.3763) | +5241.0 | -0.00131 (0.1044) | -0.00191 (0.0255) | -0.00850 (0.7211) |
| `PACT_1Pass_t0.5_vs_Fixed_Hetero_K4_p_adapt` | +0.0010 (0.9300) | +14972.8 | +0.00318 (0.1614) | +0.00357 (0.0955) | +0.00100 (0.7191) |
| `PACT_1Pass_t0.5_vs_RF_1.5B_t0.5` | +0.0077 (0.7081) | +2005.2 | -0.00551 (0.2924) | -0.00323 (0.5102) | -0.02038 (0.3983) |
| `PACT_1Pass_t0.5_vs_RF_7B_mean_t0.5` | -0.0113 (0.3813) | +5220.9 | -0.01940 (0.0065) | -0.02255 (< 0.001) | -0.01937 (0.4553) |
| `PACT_1Pass_t0.5_vs_Homo_Q38_K4_SC` | +0.0155 (0.4433) | +268.7 | -0.03140 (0.0915) | -0.02673 (0.1404) | -0.00575 (0.9040) |
| `PACT_1Pass_t0.5_vs_Ungated_Hetero_K8_SC` | +0.0284 (0.0925) | -20342.2 | -0.00301 (0.6042) | +0.00577 (0.2164) | -0.03968 (0.1124) |

### MECE 3-Way Early-Stop Decomposition — BlindDeepMath-100 (Primary, n=100)

- **`PACT_1Pass_over_A_Ungated_SC`**: ungated FC-ESR `7.50%` -> gated `4.54%` | sel=83, rec=219, unrec=448 (over 100 perms) | rec_intercept=21.9%, rec_true_flip=2.3%, TC_false_int=18.1%, TC_harm=0.489%
- **`PACT_1Pass_over_B_NoGate_VerVote`**: ungated FC-ESR `7.50%` -> gated `4.54%` | sel=83, rec=219, unrec=448 (over 100 perms) | rec_intercept=21.9%, rec_true_flip=2.3%, TC_false_int=18.1%, TC_harm=0.489%
- **`PACT_Dual_over_A_Ungated_SC`**: ungated FC-ESR `7.50%` -> gated `6.81%` | sel=83, rec=219, unrec=448 (over 100 perms) | rec_intercept=28.3%, rec_true_flip=1.4%, TC_false_int=1.8%, TC_harm=0.000%
- **`PACT_Dual_over_B_NoGate_VerVote`**: ungated FC-ESR `7.50%` -> gated `6.81%` | sel=83, rec=219, unrec=448 (over 100 perms) | rec_intercept=28.3%, rec_true_flip=1.4%, TC_false_int=1.8%, TC_harm=0.000%

### Cost-at-Matched-Risk@80% Frontier — BlindDeepMath-100 (Primary, n=100)

#### `unconstrained_min_acc`
- **Risk@80% <= 0.050**: none | infeasible: ASC, B_NoGate_VerVote, C_Gate_Unweighted, ESC, Fixed_Dual, Fixed_p_adapt, Homo_SC, ModelSwitch+p_adapt_GateVote, ModelSwitch+p_adapt_VoteOnly, ModelSwitch_Weighted, PACT_1Pass, PACT_Dual, PACT_p_zs, ReasonFlux_1.5B, ReasonFlux_7B, Ungated_SC
- **Risk@80% <= 0.080**: none | infeasible: ASC, B_NoGate_VerVote, C_Gate_Unweighted, ESC, Fixed_Dual, Fixed_p_adapt, Homo_SC, ModelSwitch+p_adapt_GateVote, ModelSwitch+p_adapt_VoteOnly, ModelSwitch_Weighted, PACT_1Pass, PACT_Dual, PACT_p_zs, ReasonFlux_1.5B, ReasonFlux_7B, Ungated_SC
- **Risk@80% <= 0.100**: none | infeasible: ASC, B_NoGate_VerVote, C_Gate_Unweighted, ESC, Fixed_Dual, Fixed_p_adapt, Homo_SC, ModelSwitch+p_adapt_GateVote, ModelSwitch+p_adapt_VoteOnly, ModelSwitch_Weighted, PACT_1Pass, PACT_Dual, PACT_p_zs, ReasonFlux_1.5B, ReasonFlux_7B, Ungated_SC
- **Risk@80% <= 0.120**: B_NoGate_VerVote: `B_NoGate_VerVote_p_adapt` (44,939.0 tok, $22.52/1k, 265.1s, acc=75.54%, risk=11.53%); Fixed_Dual: `Fixed_Hetero_K4_Dual` (35,207.1 tok, $17.69/1k, 144.9s, acc=74.33%, risk=10.53%); Fixed_p_adapt: `Fixed_Hetero_K4_p_adapt` (35,207.1 tok, $17.65/1k, 144.5s, acc=75.22%, risk=10.57%); Homo_SC: `Homo_Q38_K4_SC` (49,911.2 tok, $24.96/1k, 158.5s, acc=73.77%, risk=11.25%); ModelSwitch+p_adapt_GateVote: `MS_GateVote_k2+4_gt0.5+p_adapt` (43,974.4 tok, $22.04/1k, 150.4s, acc=74.43%, risk=11.51%); PACT_1Pass: `PACT_1Pass_t0.3` (45,620.7 tok, $22.86/1k, 269.6s, acc=75.54%, risk=11.53%); PACT_Dual: `PACT_Dual_t0.3` (45,054.5 tok, $22.61/1k, 266.4s, acc=74.23%, risk=11.41%); PACT_p_zs: `PACT_p_zs_t0.5` (46,625.1 tok, $23.35/1k, 274.8s, acc=74.26%, risk=11.38%); ReasonFlux_7B: `Fixed_Hetero_K4_RF7B_mean` (35,207.1 tok, $17.64/1k, 144.3s, acc=74.70%, risk=11.89%) | infeasible: ASC, C_Gate_Unweighted, ESC, ModelSwitch+p_adapt_VoteOnly, ModelSwitch_Weighted, ReasonFlux_1.5B, Ungated_SC
#### `min_acc_0.73`
- **Risk@80% <= 0.050**: none | infeasible: ASC, B_NoGate_VerVote, C_Gate_Unweighted, ESC, Fixed_Dual, Fixed_p_adapt, Homo_SC, ModelSwitch+p_adapt_GateVote, ModelSwitch+p_adapt_VoteOnly, ModelSwitch_Weighted, PACT_1Pass, PACT_Dual, PACT_p_zs, ReasonFlux_1.5B, ReasonFlux_7B, Ungated_SC
- **Risk@80% <= 0.080**: none | infeasible: ASC, B_NoGate_VerVote, C_Gate_Unweighted, ESC, Fixed_Dual, Fixed_p_adapt, Homo_SC, ModelSwitch+p_adapt_GateVote, ModelSwitch+p_adapt_VoteOnly, ModelSwitch_Weighted, PACT_1Pass, PACT_Dual, PACT_p_zs, ReasonFlux_1.5B, ReasonFlux_7B, Ungated_SC
- **Risk@80% <= 0.100**: none | infeasible: ASC, B_NoGate_VerVote, C_Gate_Unweighted, ESC, Fixed_Dual, Fixed_p_adapt, Homo_SC, ModelSwitch+p_adapt_GateVote, ModelSwitch+p_adapt_VoteOnly, ModelSwitch_Weighted, PACT_1Pass, PACT_Dual, PACT_p_zs, ReasonFlux_1.5B, ReasonFlux_7B, Ungated_SC
- **Risk@80% <= 0.120**: B_NoGate_VerVote: `B_NoGate_VerVote_p_adapt` (44,939.0 tok, $22.52/1k, 265.1s, acc=75.54%, risk=11.53%); Fixed_Dual: `Fixed_Hetero_K4_Dual` (35,207.1 tok, $17.69/1k, 144.9s, acc=74.33%, risk=10.53%); Fixed_p_adapt: `Fixed_Hetero_K4_p_adapt` (35,207.1 tok, $17.65/1k, 144.5s, acc=75.22%, risk=10.57%); Homo_SC: `Homo_Q38_K4_SC` (49,911.2 tok, $24.96/1k, 158.5s, acc=73.77%, risk=11.25%); ModelSwitch+p_adapt_GateVote: `MS_GateVote_k2+4_gt0.5+p_adapt` (43,974.4 tok, $22.04/1k, 150.4s, acc=74.43%, risk=11.51%); PACT_1Pass: `PACT_1Pass_t0.3` (45,620.7 tok, $22.86/1k, 269.6s, acc=75.54%, risk=11.53%); PACT_Dual: `PACT_Dual_t0.3` (45,054.5 tok, $22.61/1k, 266.4s, acc=74.23%, risk=11.41%); PACT_p_zs: `PACT_p_zs_t0.5` (46,625.1 tok, $23.35/1k, 274.8s, acc=74.26%, risk=11.38%); ReasonFlux_7B: `Fixed_Hetero_K4_RF7B_mean` (35,207.1 tok, $17.64/1k, 144.3s, acc=74.70%, risk=11.89%) | infeasible: ASC, C_Gate_Unweighted, ESC, ModelSwitch+p_adapt_VoteOnly, ModelSwitch_Weighted, ReasonFlux_1.5B, Ungated_SC

## 2. Main Strategy & Baseline Comparison — Blind2026-90 (Companion High-Ceiling, n=90)

| Config | Acc ↑ | AvgTok ↓ | AURC ↓ | E-AURC ↓ | Risk@80% ↓ | ECE_raw | ECE_Platt | FC-ESR | USD/1k | E2E Par(s) | Ver ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PACT_1Pass_t0.5` | 98.89% | 58,578 | 0.00050 | 0.00038 | 0.00% | 0.30961 | 0.10008 | 0.00% | $29.345 | 334.3s | 569 |
| `PACT_1Pass_t0.3` | 98.89% | 45,657 | 0.00061 | 0.00049 | 0.00% | 0.30949 | 0.09942 | 0.53% | $22.873 | 275.9s | 463 |
| `PACT_Dual_t0.5` | 98.89% | 50,788 | 0.00085 | 0.00073 | 0.00% | 0.27921 | 0.08152 | 0.53% | $25.483 | 305.4s | 912 |
| `PACT_Dual_t0.3` | 98.89% | 44,621 | 0.00122 | 0.00110 | 0.18% | 0.28233 | 0.08291 | 0.53% | $22.387 | 270.3s | 784 |
| `PACT_p_zs_t0.5` | 98.89% | 59,737 | 0.00387 | 0.00374 | 0.85% | 0.23327 | 0.07711 | 0.53% | $29.914 | 350.0s | 464 |
| `A_Ungated_SC` | 98.89% | 44,601 | 0.00355 | 0.00343 | 0.31% | 0.03513 | 0.02151 | 0.53% | $22.301 | 269.5s | 0 |
| `B_NoGate_VerVote_p_adapt` | 98.89% | 44,601 | 0.00059 | 0.00047 | 0.00% | 0.30925 | 0.09917 | 0.53% | $22.345 | 269.9s | 457 |
| `C_Gate_Unweighted_p_adapt` | 98.89% | 58,578 | 0.00057 | 0.00044 | 0.00% | 0.03972 | 0.03125 | 0.00% | $29.345 | 334.3s | 569 |
| `Fixed_Hetero_K4_p_adapt` | 98.80% | 60,408 | 0.00053 | 0.00038 | 0.00% | 0.31955 | 0.10514 | 0.00% | $30.275 | 226.0s | 727 |
| `Fixed_Hetero_K8_p_adapt` | 98.89% | 120,762 | 0.00050 | 0.00038 | 0.00% | 0.32039 | 0.10424 | 0.00% | $60.523 | 255.3s | 1454 |
| `Fixed_Hetero_K4_Dual` | 98.80% | 60,408 | 0.00087 | 0.00072 | 0.00% | 0.29297 | 0.08774 | 0.00% | $30.326 | 226.5s | 1247 |
| `Fixed_Hetero_K8_Dual` | 98.89% | 120,762 | 0.00063 | 0.00051 | 0.00% | 0.29359 | 0.08620 | 0.00% | $60.623 | 256.3s | 2493 |
| `Fixed_Hetero_K4_RF15B` | 98.48% | 60,408 | 0.00075 | 0.00053 | 0.00% | 0.34454 | 0.10812 | 0.00% | $30.217 | 225.4s | 127 |
| `Fixed_Hetero_K8_RF15B` | 98.89% | 120,762 | 0.00063 | 0.00051 | 0.00% | 0.34819 | 0.11046 | 0.00% | $60.406 | 254.1s | 253 |
| `Fixed_Hetero_K4_RF7B_mean` | 98.87% | 60,408 | 0.00112 | 0.00100 | 0.00% | 0.10236 | 0.03354 | 0.00% | $30.254 | 225.8s | 515 |
| `Fixed_Hetero_K8_RF7B_mean` | 98.89% | 120,762 | 0.00050 | 0.00038 | 0.00% | 0.10162 | 0.04008 | 0.00% | $60.481 | 254.9s | 1029 |
| `RF_1.5B_t0.3` | 98.89% | 46,007 | 0.00066 | 0.00053 | 0.00% | 0.33844 | 0.10715 | 0.53% | $23.012 | 275.9s | 81 |
| `RF_7B_last_t0.3` | 98.89% | 44,601 | 0.00465 | 0.00452 | 0.35% | 0.06115 | 0.02546 | 0.53% | $22.332 | 269.8s | 322 |
| `RF_7B_mean_t0.3` | 98.89% | 44,601 | 0.00334 | 0.00322 | 0.35% | 0.08585 | 0.02855 | 0.53% | $22.332 | 269.8s | 322 |
| `RF_1.5B_t0.5` | 98.89% | 53,761 | 0.00063 | 0.00051 | 0.00% | 0.33964 | 0.10664 | 0.00% | $26.890 | 313.4s | 95 |
| `RF_7B_last_t0.5` | 98.89% | 45,112 | 0.00463 | 0.00450 | 0.35% | 0.05996 | 0.02516 | 0.53% | $22.588 | 272.9s | 327 |
| `RF_7B_mean_t0.5` | 98.89% | 44,657 | 0.00333 | 0.00321 | 0.35% | 0.08563 | 0.02867 | 0.53% | $22.360 | 270.1s | 323 |
| `RF_1.5B_t0.7` | 98.89% | 91,002 | 0.00063 | 0.00051 | 0.00% | 0.34335 | 0.10904 | 0.00% | $45.518 | 483.4s | 175 |
| `RF_7B_last_t0.7` | 98.89% | 46,387 | 0.00463 | 0.00450 | 0.35% | 0.05793 | 0.02480 | 0.53% | $23.226 | 281.3s | 337 |
| `RF_7B_mean_t0.7` | 98.89% | 46,014 | 0.00334 | 0.00322 | 0.35% | 0.08539 | 0.02852 | 0.53% | $23.039 | 278.9s | 333 |
| `MS_Weighted_k2+4` | 98.66% | 43,152 | 0.00590 | 0.00573 | 0.48% | 0.03313 | 0.01158 | 0.42% | $21.576 | 139.8s | 0 |
| `MS_Weighted_k4+4` | 98.89% | 54,977 | 0.00201 | 0.00189 | 0.00% | 0.04331 | 0.01831 | 0.00% | $27.489 | 131.3s | 0 |
| `MS_VoteOnly_k2+4+p_adapt` | 98.66% | 43,152 | 0.00168 | 0.00150 | 0.29% | 0.27875 | 0.08796 | 0.42% | $21.621 | 140.3s | 468 |
| `MS_GateVote_k2+4_gt0.5+p_adapt` | 98.89% | 52,188 | 0.00058 | 0.00045 | 0.00% | 0.28243 | 0.09112 | 0.00% | $26.148 | 166.1s | 551 |
| `MS_GateVote_k2+4_gt0.3+p_adapt` | 98.66% | 44,635 | 0.00165 | 0.00148 | 0.29% | 0.27843 | 0.08885 | 0.23% | $22.364 | 144.1s | 481 |
| `ESC_W2_Hetero` | 98.89% | 43,252 | 0.00359 | 0.00346 | 0.31% | 0.03322 | 0.02081 | 0.78% | $21.626 | 284.8s | 0 |
| `ASC_p0.90_Hetero` | 98.89% | 54,634 | 0.00057 | 0.00044 | 0.00% | 0.04761 | 0.03127 | 0.00% | $27.317 | 389.8s | 0 |
| `Homo_DS_K4_SC` | 95.00% | 35,726 | 0.00209 | 0.00053 | 0.00% | 0.05278 | 0.03327 | 0.00% | $17.863 | 75.6s | 0 |
| `Homo_Q38_K4_SC` | 98.89% | 85,037 | 0.01149 | 0.01136 | 1.15% | 0.01944 | 0.01181 | 0.00% | $42.518 | 253.7s | 0 |
| `Ungated_Hetero_K8_SC` | 98.89% | 120,762 | 0.00057 | 0.00044 | 0.00% | 0.05000 | 0.03258 | 0.00% | $60.381 | 617.4s | 0 |

### Paired Cluster Bootstrap (`n_boot=2000`, PACT_1Pass_t0.5 - Baseline) — Blind2026-90 (Companion High-Ceiling, n=90)

| Comparison | ΔAcc | ΔTokens | ΔAURC (p-val) | ΔE-AURC (p-val) | ΔRisk@80% (p-val) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `PACT_1Pass_t0.5_vs_ESC_W2_Hetero` | +0.0000 (1.0000) | +15326.4 | -0.00308 (0.7041) | -0.00308 (0.7041) | -0.00307 (0.7041) |
| `PACT_1Pass_t0.5_vs_A_Ungated_SC` | +0.0000 (1.0000) | +13977.2 | -0.00305 (0.7041) | -0.00305 (0.7041) | -0.00307 (0.7041) |
| `PACT_1Pass_t0.5_vs_MS_Weighted_k2+4` | +0.0023 (0.7641) | +15426.7 | -0.00540 (0.2624) | -0.00535 (0.2624) | -0.00483 (0.2624) |
| `PACT_1Pass_t0.5_vs_MS_GateVote_k2+4_gt0.5+p_adapt` | +0.0000 (1.0000) | +6390.4 | -0.00007 (1.0000) | -0.00007 (1.0000) | +0.00000 (1.0000) |
| `PACT_1Pass_t0.5_vs_B_NoGate_VerVote_p_adapt` | +0.0000 (1.0000) | +13977.2 | -0.00009 (0.8661) | -0.00009 (0.8661) | +0.00000 (1.0000) |
| `PACT_1Pass_t0.5_vs_Fixed_Hetero_K4_p_adapt` | +0.0009 (0.7341) | -1830.0 | -0.00002 (0.7511) | -0.00000 (1.0000) | +0.00000 (1.0000) |
| `PACT_1Pass_t0.5_vs_RF_1.5B_t0.5` | +0.0000 (1.0000) | +4817.3 | -0.00013 (1.0000) | -0.00013 (1.0000) | +0.00000 (1.0000) |
| `PACT_1Pass_t0.5_vs_RF_7B_mean_t0.5` | +0.0000 (1.0000) | +13921.5 | -0.00283 (0.7041) | -0.00283 (0.7041) | -0.00347 (0.7041) |
| `PACT_1Pass_t0.5_vs_Homo_Q38_K4_SC` | +0.0000 (1.0000) | -26458.1 | -0.01098 (0.7041) | -0.01098 (0.7041) | -0.01149 (0.7041) |
| `PACT_1Pass_t0.5_vs_Ungated_Hetero_K8_SC` | +0.0000 (1.0000) | -62183.8 | -0.00006 (1.0000) | -0.00006 (1.0000) | +0.00000 (1.0000) |

### MECE 3-Way Early-Stop Decomposition — Blind2026-90 (Companion High-Ceiling, n=90)

- **`PACT_1Pass_over_A_Ungated_SC`**: ungated FC-ESR `0.53%` -> gated `0.00%` | sel=0, rec=0, unrec=48 (over 100 perms) | rec_intercept=0.0%, rec_true_flip=0.0%, TC_false_int=16.1%, TC_harm=0.000%
- **`PACT_1Pass_over_B_NoGate_VerVote`**: ungated FC-ESR `0.53%` -> gated `0.00%` | sel=0, rec=0, unrec=48 (over 100 perms) | rec_intercept=0.0%, rec_true_flip=0.0%, TC_false_int=16.1%, TC_harm=0.000%
- **`PACT_Dual_over_A_Ungated_SC`**: ungated FC-ESR `0.53%` -> gated `0.53%` | sel=0, rec=0, unrec=48 (over 100 perms) | rec_intercept=0.0%, rec_true_flip=0.0%, TC_false_int=16.8%, TC_harm=0.000%
- **`PACT_Dual_over_B_NoGate_VerVote`**: ungated FC-ESR `0.53%` -> gated `0.53%` | sel=0, rec=0, unrec=48 (over 100 perms) | rec_intercept=0.0%, rec_true_flip=0.0%, TC_false_int=16.8%, TC_harm=0.000%

### Cost-at-Matched-Risk@80% Frontier — Blind2026-90 (Companion High-Ceiling, n=90)

#### `unconstrained_min_acc`
- **Risk@80% <= 0.005**: ASC: `ASC_p0.90_Hetero` (54,634.2 tok, $27.32/1k, 389.8s, acc=98.89%, risk=0.00%); B_NoGate_VerVote: `B_NoGate_VerVote_p_adapt` (44,601.3 tok, $22.35/1k, 269.9s, acc=98.89%, risk=0.00%); C_Gate_Unweighted: `C_Gate_Unweighted_p_adapt` (58,578.5 tok, $29.34/1k, 334.3s, acc=98.89%, risk=0.00%); ESC: `ESC_W2_Hetero` (43,252.1 tok, $21.63/1k, 284.8s, acc=98.89%, risk=0.31%); Fixed_Dual: `Fixed_Hetero_K4_Dual` (60,408.5 tok, $30.33/1k, 226.5s, acc=98.80%, risk=0.00%); Fixed_p_adapt: `Fixed_Hetero_K4_p_adapt` (60,408.5 tok, $30.27/1k, 226.0s, acc=98.80%, risk=0.00%); Homo_SC: `Homo_DS_K4_SC` (35,725.7 tok, $17.86/1k, 75.6s, acc=95.00%, risk=0.00%); ModelSwitch+p_adapt_GateVote: `MS_GateVote_k2+4_gt0.3+p_adapt` (44,635.3 tok, $22.36/1k, 144.1s, acc=98.66%, risk=0.29%); ModelSwitch+p_adapt_VoteOnly: `MS_VoteOnly_k2+4+p_adapt` (43,151.8 tok, $21.62/1k, 140.3s, acc=98.66%, risk=0.29%); ModelSwitch_Weighted: `MS_Weighted_k2+4` (43,151.8 tok, $21.58/1k, 131.3s, acc=98.66%, risk=0.48%); PACT_1Pass: `PACT_1Pass_t0.3` (45,656.7 tok, $22.87/1k, 275.9s, acc=98.89%, risk=0.00%); PACT_Dual: `PACT_Dual_t0.3` (44,621.1 tok, $22.39/1k, 270.3s, acc=98.89%, risk=0.18%); ReasonFlux_1.5B: `RF_1.5B_t0.3` (46,007.3 tok, $23.01/1k, 225.4s, acc=98.89%, risk=0.00%); ReasonFlux_7B: `RF_7B_last_t0.3` (44,601.3 tok, $22.33/1k, 225.8s, acc=98.89%, risk=0.35%); Ungated_SC: `A_Ungated_SC` (44,601.3 tok, $22.30/1k, 269.5s, acc=98.89%, risk=0.31%) | infeasible: PACT_p_zs
- **Risk@80% <= 0.010**: ASC: `ASC_p0.90_Hetero` (54,634.2 tok, $27.32/1k, 389.8s, acc=98.89%, risk=0.00%); B_NoGate_VerVote: `B_NoGate_VerVote_p_adapt` (44,601.3 tok, $22.35/1k, 269.9s, acc=98.89%, risk=0.00%); C_Gate_Unweighted: `C_Gate_Unweighted_p_adapt` (58,578.5 tok, $29.34/1k, 334.3s, acc=98.89%, risk=0.00%); ESC: `ESC_W2_Hetero` (43,252.1 tok, $21.63/1k, 284.8s, acc=98.89%, risk=0.31%); Fixed_Dual: `Fixed_Hetero_K4_Dual` (60,408.5 tok, $30.33/1k, 226.5s, acc=98.80%, risk=0.00%); Fixed_p_adapt: `Fixed_Hetero_K4_p_adapt` (60,408.5 tok, $30.27/1k, 226.0s, acc=98.80%, risk=0.00%); Homo_SC: `Homo_DS_K4_SC` (35,725.7 tok, $17.86/1k, 75.6s, acc=95.00%, risk=0.00%); ModelSwitch+p_adapt_GateVote: `MS_GateVote_k2+4_gt0.3+p_adapt` (44,635.3 tok, $22.36/1k, 144.1s, acc=98.66%, risk=0.29%); ModelSwitch+p_adapt_VoteOnly: `MS_VoteOnly_k2+4+p_adapt` (43,151.8 tok, $21.62/1k, 140.3s, acc=98.66%, risk=0.29%); ModelSwitch_Weighted: `MS_Weighted_k2+4` (43,151.8 tok, $21.58/1k, 131.3s, acc=98.66%, risk=0.48%); PACT_1Pass: `PACT_1Pass_t0.3` (45,656.7 tok, $22.87/1k, 275.9s, acc=98.89%, risk=0.00%); PACT_Dual: `PACT_Dual_t0.3` (44,621.1 tok, $22.39/1k, 270.3s, acc=98.89%, risk=0.18%); PACT_p_zs: `PACT_p_zs_t0.5` (59,737.1 tok, $29.91/1k, 350.0s, acc=98.89%, risk=0.85%); ReasonFlux_1.5B: `RF_1.5B_t0.3` (46,007.3 tok, $23.01/1k, 225.4s, acc=98.89%, risk=0.00%); ReasonFlux_7B: `RF_7B_last_t0.3` (44,601.3 tok, $22.33/1k, 225.8s, acc=98.89%, risk=0.35%); Ungated_SC: `A_Ungated_SC` (44,601.3 tok, $22.30/1k, 269.5s, acc=98.89%, risk=0.31%)
- **Risk@80% <= 0.020**: ASC: `ASC_p0.90_Hetero` (54,634.2 tok, $27.32/1k, 389.8s, acc=98.89%, risk=0.00%); B_NoGate_VerVote: `B_NoGate_VerVote_p_adapt` (44,601.3 tok, $22.35/1k, 269.9s, acc=98.89%, risk=0.00%); C_Gate_Unweighted: `C_Gate_Unweighted_p_adapt` (58,578.5 tok, $29.34/1k, 334.3s, acc=98.89%, risk=0.00%); ESC: `ESC_W2_Hetero` (43,252.1 tok, $21.63/1k, 284.8s, acc=98.89%, risk=0.31%); Fixed_Dual: `Fixed_Hetero_K4_Dual` (60,408.5 tok, $30.33/1k, 226.5s, acc=98.80%, risk=0.00%); Fixed_p_adapt: `Fixed_Hetero_K4_p_adapt` (60,408.5 tok, $30.27/1k, 226.0s, acc=98.80%, risk=0.00%); Homo_SC: `Homo_DS_K4_SC` (35,725.7 tok, $17.86/1k, 75.6s, acc=95.00%, risk=0.00%); ModelSwitch+p_adapt_GateVote: `MS_GateVote_k2+4_gt0.3+p_adapt` (44,635.3 tok, $22.36/1k, 144.1s, acc=98.66%, risk=0.29%); ModelSwitch+p_adapt_VoteOnly: `MS_VoteOnly_k2+4+p_adapt` (43,151.8 tok, $21.62/1k, 140.3s, acc=98.66%, risk=0.29%); ModelSwitch_Weighted: `MS_Weighted_k2+4` (43,151.8 tok, $21.58/1k, 131.3s, acc=98.66%, risk=0.48%); PACT_1Pass: `PACT_1Pass_t0.3` (45,656.7 tok, $22.87/1k, 275.9s, acc=98.89%, risk=0.00%); PACT_Dual: `PACT_Dual_t0.3` (44,621.1 tok, $22.39/1k, 270.3s, acc=98.89%, risk=0.18%); PACT_p_zs: `PACT_p_zs_t0.5` (59,737.1 tok, $29.91/1k, 350.0s, acc=98.89%, risk=0.85%); ReasonFlux_1.5B: `RF_1.5B_t0.3` (46,007.3 tok, $23.01/1k, 225.4s, acc=98.89%, risk=0.00%); ReasonFlux_7B: `RF_7B_last_t0.3` (44,601.3 tok, $22.33/1k, 225.8s, acc=98.89%, risk=0.35%); Ungated_SC: `A_Ungated_SC` (44,601.3 tok, $22.30/1k, 269.5s, acc=98.89%, risk=0.31%)
#### `min_acc_0.98`
- **Risk@80% <= 0.005**: ASC: `ASC_p0.90_Hetero` (54,634.2 tok, $27.32/1k, 389.8s, acc=98.89%, risk=0.00%); B_NoGate_VerVote: `B_NoGate_VerVote_p_adapt` (44,601.3 tok, $22.35/1k, 269.9s, acc=98.89%, risk=0.00%); C_Gate_Unweighted: `C_Gate_Unweighted_p_adapt` (58,578.5 tok, $29.34/1k, 334.3s, acc=98.89%, risk=0.00%); ESC: `ESC_W2_Hetero` (43,252.1 tok, $21.63/1k, 284.8s, acc=98.89%, risk=0.31%); Fixed_Dual: `Fixed_Hetero_K4_Dual` (60,408.5 tok, $30.33/1k, 226.5s, acc=98.80%, risk=0.00%); Fixed_p_adapt: `Fixed_Hetero_K4_p_adapt` (60,408.5 tok, $30.27/1k, 226.0s, acc=98.80%, risk=0.00%); ModelSwitch+p_adapt_GateVote: `MS_GateVote_k2+4_gt0.3+p_adapt` (44,635.3 tok, $22.36/1k, 144.1s, acc=98.66%, risk=0.29%); ModelSwitch+p_adapt_VoteOnly: `MS_VoteOnly_k2+4+p_adapt` (43,151.8 tok, $21.62/1k, 140.3s, acc=98.66%, risk=0.29%); ModelSwitch_Weighted: `MS_Weighted_k2+4` (43,151.8 tok, $21.58/1k, 131.3s, acc=98.66%, risk=0.48%); PACT_1Pass: `PACT_1Pass_t0.3` (45,656.7 tok, $22.87/1k, 275.9s, acc=98.89%, risk=0.00%); PACT_Dual: `PACT_Dual_t0.3` (44,621.1 tok, $22.39/1k, 270.3s, acc=98.89%, risk=0.18%); ReasonFlux_1.5B: `RF_1.5B_t0.3` (46,007.3 tok, $23.01/1k, 225.4s, acc=98.89%, risk=0.00%); ReasonFlux_7B: `RF_7B_last_t0.3` (44,601.3 tok, $22.33/1k, 225.8s, acc=98.89%, risk=0.35%); Ungated_SC: `A_Ungated_SC` (44,601.3 tok, $22.30/1k, 269.5s, acc=98.89%, risk=0.31%) | infeasible: Homo_SC, PACT_p_zs
- **Risk@80% <= 0.010**: ASC: `ASC_p0.90_Hetero` (54,634.2 tok, $27.32/1k, 389.8s, acc=98.89%, risk=0.00%); B_NoGate_VerVote: `B_NoGate_VerVote_p_adapt` (44,601.3 tok, $22.35/1k, 269.9s, acc=98.89%, risk=0.00%); C_Gate_Unweighted: `C_Gate_Unweighted_p_adapt` (58,578.5 tok, $29.34/1k, 334.3s, acc=98.89%, risk=0.00%); ESC: `ESC_W2_Hetero` (43,252.1 tok, $21.63/1k, 284.8s, acc=98.89%, risk=0.31%); Fixed_Dual: `Fixed_Hetero_K4_Dual` (60,408.5 tok, $30.33/1k, 226.5s, acc=98.80%, risk=0.00%); Fixed_p_adapt: `Fixed_Hetero_K4_p_adapt` (60,408.5 tok, $30.27/1k, 226.0s, acc=98.80%, risk=0.00%); ModelSwitch+p_adapt_GateVote: `MS_GateVote_k2+4_gt0.3+p_adapt` (44,635.3 tok, $22.36/1k, 144.1s, acc=98.66%, risk=0.29%); ModelSwitch+p_adapt_VoteOnly: `MS_VoteOnly_k2+4+p_adapt` (43,151.8 tok, $21.62/1k, 140.3s, acc=98.66%, risk=0.29%); ModelSwitch_Weighted: `MS_Weighted_k2+4` (43,151.8 tok, $21.58/1k, 131.3s, acc=98.66%, risk=0.48%); PACT_1Pass: `PACT_1Pass_t0.3` (45,656.7 tok, $22.87/1k, 275.9s, acc=98.89%, risk=0.00%); PACT_Dual: `PACT_Dual_t0.3` (44,621.1 tok, $22.39/1k, 270.3s, acc=98.89%, risk=0.18%); PACT_p_zs: `PACT_p_zs_t0.5` (59,737.1 tok, $29.91/1k, 350.0s, acc=98.89%, risk=0.85%); ReasonFlux_1.5B: `RF_1.5B_t0.3` (46,007.3 tok, $23.01/1k, 225.4s, acc=98.89%, risk=0.00%); ReasonFlux_7B: `RF_7B_last_t0.3` (44,601.3 tok, $22.33/1k, 225.8s, acc=98.89%, risk=0.35%); Ungated_SC: `A_Ungated_SC` (44,601.3 tok, $22.30/1k, 269.5s, acc=98.89%, risk=0.31%) | infeasible: Homo_SC
- **Risk@80% <= 0.020**: ASC: `ASC_p0.90_Hetero` (54,634.2 tok, $27.32/1k, 389.8s, acc=98.89%, risk=0.00%); B_NoGate_VerVote: `B_NoGate_VerVote_p_adapt` (44,601.3 tok, $22.35/1k, 269.9s, acc=98.89%, risk=0.00%); C_Gate_Unweighted: `C_Gate_Unweighted_p_adapt` (58,578.5 tok, $29.34/1k, 334.3s, acc=98.89%, risk=0.00%); ESC: `ESC_W2_Hetero` (43,252.1 tok, $21.63/1k, 284.8s, acc=98.89%, risk=0.31%); Fixed_Dual: `Fixed_Hetero_K4_Dual` (60,408.5 tok, $30.33/1k, 226.5s, acc=98.80%, risk=0.00%); Fixed_p_adapt: `Fixed_Hetero_K4_p_adapt` (60,408.5 tok, $30.27/1k, 226.0s, acc=98.80%, risk=0.00%); Homo_SC: `Homo_Q38_K4_SC` (85,036.6 tok, $42.52/1k, 253.7s, acc=98.89%, risk=1.15%); ModelSwitch+p_adapt_GateVote: `MS_GateVote_k2+4_gt0.3+p_adapt` (44,635.3 tok, $22.36/1k, 144.1s, acc=98.66%, risk=0.29%); ModelSwitch+p_adapt_VoteOnly: `MS_VoteOnly_k2+4+p_adapt` (43,151.8 tok, $21.62/1k, 140.3s, acc=98.66%, risk=0.29%); ModelSwitch_Weighted: `MS_Weighted_k2+4` (43,151.8 tok, $21.58/1k, 131.3s, acc=98.66%, risk=0.48%); PACT_1Pass: `PACT_1Pass_t0.3` (45,656.7 tok, $22.87/1k, 275.9s, acc=98.89%, risk=0.00%); PACT_Dual: `PACT_Dual_t0.3` (44,621.1 tok, $22.39/1k, 270.3s, acc=98.89%, risk=0.18%); PACT_p_zs: `PACT_p_zs_t0.5` (59,737.1 tok, $29.91/1k, 350.0s, acc=98.89%, risk=0.85%); ReasonFlux_1.5B: `RF_1.5B_t0.3` (46,007.3 tok, $23.01/1k, 225.4s, acc=98.89%, risk=0.00%); ReasonFlux_7B: `RF_7B_last_t0.3` (44,601.3 tok, $22.33/1k, 225.8s, acc=98.89%, risk=0.35%); Ungated_SC: `A_Ungated_SC` (44,601.3 tok, $22.30/1k, 269.5s, acc=98.89%, risk=0.31%)
