# Historical Multi-Family CARE + CARE-Scale Evaluation (Zero API Cost)

Evaluated across existing frozen cohorts (`Qwen3-14B hard310`, `DeepSeek-v4.1 beyondaime100`, `frozen200`).

| Cohort (Model · N) | K_sub | Acc | SC AURC | CARE(λ=0.0) | CARE(λ=0.5) | CARE(λ=1.0) | Δ% (λ=0.5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen3_14b_hard310_sc` (Qwen3-14B · 310) | 8 | 38.6% | 0.39487 | 0.38588 | **0.38696** | 0.39053 | **+2.00%** |
| `ds_v41_beyondaime100_sc` (DeepSeek-v4.1 · 100) | 8 | 83.3% | 0.05811 | 0.05868 | **0.05868** | 0.05868 | **-0.99%** |
| `ds_v41_beyondaime100_tir` (DeepSeek-v4.1 · 98) | 8 | 84.9% | 0.10172 | 0.04668 | **0.04615** | 0.04749 | **+54.63%** |
| `qwen3_14b_frozen200_sc` (Qwen3-14B · 200) | 3 | 65.7% | 0.20627 | 0.11786 | **0.11926** | 0.12227 | **+42.18%** |
| `ds_v41_frozen200_sc` (DeepSeek-v4.1 · 200) | 3 | 87.8% | 0.04201 | 0.03241 | **0.03247** | 0.03265 | **+22.71%** |

## CARE-Scale Dynamic Policies on Multi-Sample Historical Cohorts (`K >= 4`)

### `qwen3_14b_hard310_sc` (`Qwen3-14B`, `n=310`, `K_max=8`)
| Policy | Accuracy | Mean Tokens |
| :--- | :---: | :---: |
| `Fixed-SC-4` | 35.9% | 25,702 |
| `Fixed-SC-8` | 38.5% | 40,392 |
| `Fixed-SC-16` | 38.5% | 40,392 |
| `Naive-EarlyStop` | 37.7% | 27,594 |
| `Entropy-Dynamic` | 37.9% | 30,426 |
| `CISC-Adaptive` | 37.7% | 27,594 |
| `CARE-Scale-Fixed` | 38.1% | 29,237 |
| `CARE-Scale-Escalation` | 38.1% | 29,389 |

### `ds_v41_beyondaime100_sc` (`DeepSeek-v4.1`, `n=100`, `K_max=8`)
| Policy | Accuracy | Mean Tokens |
| :--- | :---: | :---: |
| `Fixed-SC-4` | 83.5% | 50,344 |
| `Fixed-SC-8` | 83.4% | 67,664 |
| `Fixed-SC-16` | 83.4% | 67,664 |
| `Naive-EarlyStop` | 83.4% | 37,576 |
| `Entropy-Dynamic` | 83.4% | 37,699 |
| `CISC-Adaptive` | 83.4% | 37,576 |
| `CARE-Scale-Fixed` | 83.5% | 36,398 |
| `CARE-Scale-Escalation` | 77.0% | 34,777 |

### `ds_v41_beyondaime100_tir` (`DeepSeek-v4.1`, `n=98`, `K_max=8`)
| Policy | Accuracy | Mean Tokens |
| :--- | :---: | :---: |
| `Fixed-SC-4` | 85.3% | 51,948 |
| `Fixed-SC-8` | 84.9% | 72,072 |
| `Fixed-SC-16` | 84.9% | 72,072 |
| `Naive-EarlyStop` | 84.8% | 33,527 |
| `Entropy-Dynamic` | 85.0% | 38,079 |
| `CISC-Adaptive` | 84.8% | 33,527 |
| `CARE-Scale-Fixed` | 84.5% | 36,619 |
| `CARE-Scale-Escalation` | 81.6% | 39,603 |
