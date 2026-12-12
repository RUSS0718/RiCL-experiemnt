# Phase 2 同尺寸 7B 开源裁判对照与 Phase 4 跨架构 PRM 非绑定验证报告

- 耗时：`115.05s`

## Part A：同尺寸 7B 开源裁判（`Qwen2.5-Math-7B-Instruct`）与 API Judge（`MiMo-v2.6-Flash`）vs PRM 验证器（`frozen200`, `N=200`）

- 7B Judge 实测单条延迟：mean `115.9 ms`（P50 `101.4 ms` / P95 `219.34 ms`）
- `MiMo-v2.6-Flash` API Judge：`1563` 条（解析率 `71.40%`, yes=1104, no=12），mean latency `25.723s`，总消耗 `1,038,796` prompt + `1,456,760` output tokens（均 `664.6` + `932.0` tok/trace）

### 单轨迹判别与校准质量（1,563 条）

| 验证器 | AUROC (↑) | Pairwise Acc (↑) | 10-bin ECE (↓) | Brier (↓) |
|---|---:|---:|---:|---:|
| `Qwen7B_Judge` | 0.7120 | 0.3167 | 0.04459 | 0.05863 |
| `MiMo_API_Judge` | 0.7166 | 0.5250 | 0.13429 | 0.09870 |
| `Stage0_last` | 0.6532 | 0.5333 | 0.09021 | 0.08866 |
| `Stage2B_ep1` | 0.8303 | 0.5167 | 0.01713 | 0.04679 |
| `Hybrid_Tri_16d` | 0.7665 | 0.5333 | 0.11052 | 0.06698 |

### 接入相同 `2→4→8` 异构路由与固定池性能对照

| 方法 | Avg K | Avg Tok | Acc | AURC (↓) | AUROC (↑) |
|---|---:|---:|---:|---:|---:|
| `Homo_Q38_K4_SC` | 4.00 | 59,762.4 | 0.9526 | 0.00712 | 0.93 |
| `Hetero_K8_SC` | 8.00 | 83,528.5 | 0.9434 | 0.00797 | 0.9401 |
| `Adap2to4to8_Ungated_SC` | 2.54 | 41,124.3 | 0.9437 | 0.01584 | 0.8698 |
| `Homo_Q38_K4+Qwen7B_Judge` | 4.00 | 59,762.4 | 0.9550 | 0.00274 | 0.9651 |
| `Hetero_K8+Qwen7B_Judge` | 8.00 | 83,528.5 | 0.9450 | 0.00397 | 0.9606 |
| `RiCL_Qwen7B_Judge` | 2.60 | 41,349.4 | 0.9472 | 0.00808 | 0.9098 |
| `Homo_Q38_K4+MiMo_API_Judge` | 4.00 | 59,762.4 | 0.9500 | 0.00506 | 0.9332 |
| `Hetero_K8+MiMo_API_Judge` | 8.00 | 83,528.5 | 0.9535 | 0.00403 | 0.9434 |
| `RiCL_MiMo_API_Judge` | 2.56 | 41,227.4 | 0.9537 | 0.00792 | 0.8854 |
| `RiCL_Stage0_last` | 2.81 | 43,945.6 | 0.9521 | 0.00964 | 0.884 |
| `RiCL_Stage2B_ep1` | 2.56 | 41,634.4 | 0.9472 | 0.00610 | 0.9281 |
| `RiCL_Hybrid_Tri_16d` | 2.57 | 41,580.6 | 0.9422 | 0.00522 | 0.948 |

### Part A 配对 Bootstrap 检验

| 对比 | ΔAcc (p) | ΔAURC (p) | ΔTokens |
|---|---|---|---|
| `Hybrid_Tri_16d_vs_Qwen7B_Judge` | -0.50pp (`0.7101`) | -0.00286 (`0.2324`) | +231.2 |
| `Stage2B_ep1_vs_Qwen7B_Judge` | +0.00pp (`1.0000`) | -0.00198 (`0.5912`) | +285.0 |
| `RiCL_Qwen7B_Judge_vs_Homo_Q38_K4_SC` | -0.53pp (`0.5292`) | +0.00096 (`0.7681`) | -18,413.0 |
| `Hybrid_Tri_16d_vs_MiMo_API_Judge` | -1.15pp (`0.1134`) | -0.00270 (`0.2954`) | +353.1 |
| `Stage2B_ep1_vs_MiMo_API_Judge` | -0.65pp (`0.2734`) | -0.00182 (`0.5942`) | +406.9 |
| `RiCL_MiMo_API_Judge_vs_Homo_Q38_K4_SC` | +0.12pp (`0.7931`) | +0.00080 (`0.7931`) | -18,534.9 |

## Part B：Phase 4 P2 跨架构非绑定验证（`RLHFlow/Llama3.1-8B-PRM-Deepseek-Data` vs `Qwen2.5-Math-PRM-7B`）

### Protocol 1（`train != beyondaime` 1,594 条训，盲测 `beyondaime` 1,167 条）

| 底座架构 | 方法阶段 | AUROC | Pairwise Acc | ECE | Brier |
|---|---|---:|---:|---:|---:|
| `Llama3.1_8B_PRM` | `Stage0_last` | 0.4930 | 0.5372 | 0.25156 | 0.25740 |
| `Llama3.1_8B_PRM` | `Stage2A_16d` | 0.7197 | 0.6322 | 0.26800 | 0.19463 |
| `Llama3.1_8B_PRM` | `Stage2B_ep1` | 0.8581 | 0.7273 | 0.09902 | 0.10087 |
| `Llama3.1_8B_PRM` | `Hybrid_Tri_16d` | 0.7786 | 0.7603 | 0.18319 | 0.14712 |
| `Qwen2.5_Math_PRM_7B` | `Stage0_last` | 0.6108 | 0.6116 | 0.16691 | 0.17639 |
| `Qwen2.5_Math_PRM_7B` | `Stage2A_16d` | 0.7122 | 0.6364 | 0.27154 | 0.19731 |
| `Qwen2.5_Math_PRM_7B` | `Stage2B_ep1` | 0.8042 | 0.7397 | 0.06095 | 0.09863 |
| `Qwen2.5_Math_PRM_7B` | `Hybrid_Tri_16d` | 0.7708 | 0.6942 | 0.09909 | 0.11229 |

### `frozen200`（N=200，Llama-3.1-8B 跨架构 1-epoch LoRA 盲测路由表现）

| 方法 | Avg K | Avg Tok | Acc | AURC | AUROC |
|---|---:|---:|---:|---:|---:|
| `Homo_Q38_K4_SC` | 4.00 | 59,762.4 | 0.9526 | 0.00712 | 0.93 |
| `Hetero_K8_SC` | 8.00 | 83,528.5 | 0.9434 | 0.00797 | 0.9401 |
| `Adap2to4to8_Ungated_SC` | 2.54 | 41,124.3 | 0.9437 | 0.01584 | 0.8698 |
| `RiCL_Llama_Stage0_last` | 3.76 | 53,914.6 | 0.9459 | 0.01328 | 0.8435 |
| `RiCL_Llama_Stage2A_16d` | 4.59 | 59,336.0 | 0.9431 | 0.01485 | 0.8294 |
| `RiCL_Llama_Stage2B_ep1` | 2.90 | 47,125.6 | 0.9422 | 0.00429 | 0.9605 |
| `RiCL_Llama_Hybrid_Tri_16d` | 3.00 | 48,174.4 | 0.9422 | 0.00548 | 0.9433 |

### Part B `frozen200` 配对 Bootstrap 检验

| 对比 | ΔAcc (p) | ΔAURC (p) | ΔTokens |
|---|---|---|---|
| `Llama_Tri_vs_Homo_Q38_K4_SC` | -1.03pp (`0.2104`) | -0.00163 (`0.8531`) | -11,587.9 |
| `Llama_Tri_vs_Hetero_K8_SC` | -0.12pp (`0.8981`) | -0.00249 (`0.7761`) | -35,354.1 |
| `Llama_Tri_vs_Ungated_SC` | -0.15pp (`0.8921`) | -0.01036 (`0.0015`) | +7,050.1 |
| `Llama_Stage2B_vs_Llama_Stage0` | -0.37pp (`0.7231`) | -0.00899 (`0.0215`) | -6,789.0 |
