# PACT Phase 3 深度因果与完整前沿评测报告（WP-11 ~ WP-13）

- 排列：`100` × 簇 Bootstrap：`2000`（按 `question_group_id` 聚簇）
- 耗时：`1195.11s` · `results/track2-frozen200/` 只读未改 · 零新增 API/GPU 费用

---

## Module 1 (WP-11)：错误早停因果机理三分拆解与门控恢复审计

### Hard-201

#### Gate over VerVote (D vs B)
| 验证器 | Ungated ES% | Ungated FC-ESR | Gated FC-ESR | SelShare | RecShare | UnrecShare | RecInt% | RecFlip\|Int% | TrueConFIR% | ExtraTok/Q | ProdRec% | UnrecWaste% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 85.63% | 0.0831 | 0.0365 | 8.1% | 26.6% | 65.3% | 82.2% | 19.4% | 16.55% | 17465.0 | 4.9% | 21.0% |
| `PACT_Dual` | 85.63% | 0.0828 | 0.0715 | 7.8% | 26.7% | 65.5% | 50.7% | 23.6% | 10.20% | 7393.3 | 8.0% | 18.2% |
| `PACT_TriView` | 85.63% | 0.0828 | 0.0617 | 7.8% | 26.7% | 65.5% | 69.6% | 21.7% | 10.48% | 9701.0 | 8.2% | 19.7% |
| `RF_1.5B_last` | 85.63% | 0.0828 | 0.0632 | 7.8% | 26.7% | 65.6% | 32.9% | 28.8% | 19.57% | 16142.0 | 3.3% | 16.0% |
| `RF_7B_last` | 85.63% | 0.0828 | 0.0826 | 7.8% | 26.7% | 65.6% | 7.7% | 0.0% | 1.29% | 513.0 | 0.0% | 0.0% |
| `RF_7B_mean` | 85.63% | 0.0828 | 0.0826 | 7.8% | 26.7% | 65.6% | 4.5% | 0.0% | 0.79% | 440.0 | 0.0% | 0.0% |

#### Full PACT over Ungated SC (D vs A)
| 验证器 | Ungated ES% | Ungated FC-ESR | Gated FC-ESR | SelShare | RecShare | UnrecShare | RecInt% | RecFlip\|Int% | TrueConFIR% | ExtraTok/Q | ProdRec% | UnrecWaste% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 85.63% | 0.0828 | 0.0365 | 7.8% | 26.7% | 65.6% | 82.2% | 19.4% | 16.59% | 17465.0 | 4.7% | 21.0% |
| `PACT_Dual` | 85.63% | 0.0828 | 0.0715 | 7.8% | 26.7% | 65.6% | 50.7% | 23.6% | 10.21% | 7393.3 | 7.9% | 18.2% |
| `PACT_TriView` | 85.63% | 0.0828 | 0.0617 | 7.8% | 26.7% | 65.6% | 69.6% | 21.7% | 10.48% | 9701.0 | 8.1% | 19.7% |
| `RF_1.5B_last` | 85.63% | 0.0828 | 0.0632 | 7.8% | 26.7% | 65.6% | 32.9% | 28.8% | 19.57% | 16142.0 | 3.3% | 16.0% |
| `RF_7B_last` | 85.63% | 0.0828 | 0.0826 | 7.8% | 26.7% | 65.6% | 7.7% | 0.0% | 1.29% | 513.0 | 0.0% | 0.0% |
| `RF_7B_mean` | 85.63% | 0.0828 | 0.0826 | 7.8% | 26.7% | 65.6% | 4.5% | 0.0% | 0.79% | 440.0 | 0.0% | 0.0% |

#### 发生共识前缀子集上的判别力 AUROC
| 验证器 | Tier-1 N | Tier-1 Err% | Tier-1 AUROC | Tier-2 N | Tier-2 Err% | Tier-2 AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 16068 | 8.271% | 0.7614 | 1143 | 29.309% | 0.7217 |
| `PACT_Dual` | 16068 | 8.271% | 0.7392 | 1143 | 29.309% | 0.7182 |
| `PACT_TriView` | 16068 | 8.271% | 0.7314 | 1143 | 29.309% | 0.7261 |
| `RF_1.5B_last` | 16068 | 8.271% | 0.6704 | 1143 | 29.309% | 0.4825 |
| `RF_7B_last` | 16068 | 8.271% | 0.583 | 1143 | 29.309% | 0.6044 |
| `RF_7B_mean` | 16068 | 8.271% | 0.5145 | 1143 | 29.309% | 0.5264 |

### frozen200

#### Gate over VerVote (D vs B)
| 验证器 | Ungated ES% | Ungated FC-ESR | Gated FC-ESR | SelShare | RecShare | UnrecShare | RecInt% | RecFlip\|Int% | TrueConFIR% | ExtraTok/Q | ProdRec% | UnrecWaste% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 91.86% | 0.0169 | 0.0153 | 10.3% | 27.4% | 62.2% | 0.0% | 0.0% | 0.34% | 510.1 | 0.0% | 92.2% |
| `PACT_Dual` | 91.86% | 0.0169 | 0.0169 | 10.3% | 27.4% | 62.2% | 0.0% | 0.0% | 0.64% | 41.8 | 0.0% | 0.0% |
| `PACT_TriView` | 91.86% | 0.0169 | 0.0169 | 10.3% | 27.4% | 62.2% | 0.0% | 0.0% | 1.20% | 456.3 | 0.0% | 15.1% |
| `RF_1.5B_last` | 91.86% | 0.0169 | 0.0162 | 10.3% | 27.4% | 62.2% | 0.0% | 0.0% | 13.10% | 7306.4 | 0.0% | 5.6% |
| `RF_7B_last` | 91.86% | 0.0169 | 0.0169 | 10.3% | 27.4% | 62.2% | 0.0% | 0.0% | 0.33% | 12.8 | 0.0% | 0.0% |
| `RF_7B_mean` | 91.86% | 0.0169 | 0.0169 | 10.3% | 27.4% | 62.2% | 0.0% | 0.0% | 0.17% | 27.4 | 0.0% | 0.0% |

#### Full PACT over Ungated SC (D vs A)
| 验证器 | Ungated ES% | Ungated FC-ESR | Gated FC-ESR | SelShare | RecShare | UnrecShare | RecInt% | RecFlip\|Int% | TrueConFIR% | ExtraTok/Q | ProdRec% | UnrecWaste% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 91.86% | 0.0169 | 0.0153 | 10.3% | 27.4% | 62.2% | 0.0% | 0.0% | 0.34% | 510.1 | 0.0% | 92.2% |
| `PACT_Dual` | 91.86% | 0.0169 | 0.0169 | 10.3% | 27.4% | 62.2% | 0.0% | 0.0% | 0.64% | 41.8 | 0.0% | 0.0% |
| `PACT_TriView` | 91.86% | 0.0169 | 0.0169 | 10.3% | 27.4% | 62.2% | 0.0% | 0.0% | 1.20% | 456.3 | 0.0% | 15.1% |
| `RF_1.5B_last` | 91.86% | 0.0169 | 0.0162 | 10.3% | 27.4% | 62.2% | 0.0% | 0.0% | 13.10% | 7306.4 | 0.0% | 5.6% |
| `RF_7B_last` | 91.86% | 0.0169 | 0.0169 | 10.3% | 27.4% | 62.2% | 0.0% | 0.0% | 0.33% | 12.8 | 0.0% | 0.0% |
| `RF_7B_mean` | 91.86% | 0.0169 | 0.0169 | 10.3% | 27.4% | 62.2% | 0.0% | 0.0% | 0.17% | 27.4 | 0.0% | 0.0% |

#### 发生共识前缀子集上的判别力 AUROC
| 验证器 | Tier-1 N | Tier-1 Err% | Tier-1 AUROC | Tier-2 N | Tier-2 Err% | Tier-2 AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 17832 | 1.441% | 0.8245 | 541 | 15.157% | 0.7429 |
| `PACT_Dual` | 17832 | 1.441% | 0.8175 | 541 | 15.157% | 0.6353 |
| `PACT_TriView` | 17832 | 1.441% | 0.8591 | 541 | 15.157% | 0.5353 |
| `RF_1.5B_last` | 17832 | 1.441% | 0.7737 | 541 | 15.157% | 0.4313 |
| `RF_7B_last` | 17832 | 1.441% | 0.6634 | 541 | 15.157% | 0.4316 |
| `RF_7B_mean` | 17832 | 1.441% | 0.723 | 541 | 15.157% | 0.4371 |

### GPQA-Diamond

#### Gate over VerVote (D vs B)
| 验证器 | Ungated ES% | Ungated FC-ESR | Gated FC-ESR | SelShare | RecShare | UnrecShare | RecInt% | RecFlip\|Int% | TrueConFIR% | ExtraTok/Q | ProdRec% | UnrecWaste% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 93.80% | 0.0475 | 0.0078 | 13.6% | 25.0% | 61.4% | 91.5% | 17.2% | 79.73% | 39348.6 | 0.7% | 7.1% |
| `PACT_Dual` | 93.80% | 0.0486 | 0.0248 | 15.7% | 24.4% | 59.9% | 70.2% | 0.0% | 55.47% | 27234.3 | 0.2% | 9.6% |
| `PACT_TriView` | 93.80% | 0.0482 | 0.0266 | 14.9% | 24.6% | 60.5% | 31.5% | 0.0% | 51.49% | 25080.1 | 0.1% | 10.6% |

#### Full PACT over Ungated SC (D vs A)
| 验证器 | Ungated ES% | Ungated FC-ESR | Gated FC-ESR | SelShare | RecShare | UnrecShare | RecInt% | RecFlip\|Int% | TrueConFIR% | ExtraTok/Q | ProdRec% | UnrecWaste% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 93.80% | 0.0474 | 0.0078 | 13.4% | 25.1% | 61.5% | 91.5% | 17.2% | 79.73% | 39348.6 | 0.7% | 7.1% |
| `PACT_Dual` | 93.80% | 0.0474 | 0.0248 | 13.4% | 25.1% | 61.5% | 70.2% | 0.0% | 55.53% | 27234.3 | 0.0% | 9.6% |
| `PACT_TriView` | 93.80% | 0.0474 | 0.0266 | 13.4% | 25.1% | 61.5% | 31.5% | 0.0% | 51.54% | 25080.1 | 0.0% | 10.6% |

#### 发生共识前缀子集上的判别力 AUROC
| 验证器 | Tier-1 N | Tier-1 Err% | Tier-1 AUROC | Tier-2 N | Tier-2 Err% | Tier-2 AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 17968 | 3.946% | 0.6018 | 604 | 37.914% | 0.5503 |
| `PACT_Dual` | 17968 | 3.946% | 0.5906 | 604 | 37.914% | 0.5455 |
| `PACT_TriView` | 17968 | 3.946% | 0.5849 | 604 | 37.914% | 0.5336 |

### BeyondAIME-100

#### Gate over VerVote (D vs B)
| 验证器 | Ungated ES% | Ungated FC-ESR | Gated FC-ESR | SelShare | RecShare | UnrecShare | RecInt% | RecFlip\|Int% | TrueConFIR% | ExtraTok/Q | ProdRec% | UnrecWaste% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 86.38% | 0.0922 | 0.0762 | 9.7% | 30.3% | 60.1% | 69.9% | 27.2% | 3.46% | 6523.9 | 17.7% | 35.0% |
| `PACT_Dual` | 86.38% | 0.0921 | 0.0866 | 9.6% | 30.3% | 60.2% | 26.2% | 43.8% | 2.02% | 2571.9 | 27.1% | 31.7% |
| `PACT_TriView` | 86.38% | 0.0921 | 0.0797 | 9.6% | 30.3% | 60.2% | 57.7% | 35.4% | 2.76% | 4837.2 | 27.9% | 31.7% |

#### Full PACT over Ungated SC (D vs A)
| 验证器 | Ungated ES% | Ungated FC-ESR | Gated FC-ESR | SelShare | RecShare | UnrecShare | RecInt% | RecFlip\|Int% | TrueConFIR% | ExtraTok/Q | ProdRec% | UnrecWaste% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 86.38% | 0.0921 | 0.0762 | 9.6% | 30.3% | 60.2% | 69.9% | 27.2% | 3.47% | 6523.9 | 17.5% | 35.0% |
| `PACT_Dual` | 86.38% | 0.0921 | 0.0866 | 9.6% | 30.3% | 60.2% | 26.2% | 43.8% | 2.02% | 2571.9 | 27.1% | 31.7% |
| `PACT_TriView` | 86.38% | 0.0921 | 0.0797 | 9.6% | 30.3% | 60.2% | 57.7% | 35.4% | 2.76% | 4837.2 | 27.9% | 31.7% |

#### 发生共识前缀子集上的判别力 AUROC
| 验证器 | Tier-1 N | Tier-1 Err% | Tier-1 AUROC | Tier-2 N | Tier-2 Err% | Tier-2 AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 8023 | 9.124% | 0.8726 | 615 | 30.732% | 0.7581 |
| `PACT_Dual` | 8023 | 9.124% | 0.8054 | 615 | 30.732% | 0.7953 |
| `PACT_TriView` | 8023 | 9.124% | 0.8305 | 615 | 30.732% | 0.7894 |

### DS_GLM_frozen200

#### Gate over VerVote (D vs B)
| 验证器 | Ungated ES% | Ungated FC-ESR | Gated FC-ESR | SelShare | RecShare | UnrecShare | RecInt% | RecFlip\|Int% | TrueConFIR% | ExtraTok/Q | ProdRec% | UnrecWaste% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 83.25% | 0.0066 | 0.0064 | 2.3% | 12.1% | 85.6% | 0.0% | 0.0% | 1.14% | 35.5 | 0.0% | 62.1% |
| `PACT_Dual` | 83.25% | 0.0066 | 0.0066 | 2.3% | 12.1% | 85.6% | 0.0% | 0.0% | 0.88% | 34.7 | 0.0% | 0.0% |
| `PACT_TriView` | 83.25% | 0.0066 | 0.0066 | 2.3% | 12.1% | 85.6% | 0.0% | 0.0% | 0.78% | 73.1 | 0.0% | 0.0% |

#### Full PACT over Ungated SC (D vs A)
| 验证器 | Ungated ES% | Ungated FC-ESR | Gated FC-ESR | SelShare | RecShare | UnrecShare | RecInt% | RecFlip\|Int% | TrueConFIR% | ExtraTok/Q | ProdRec% | UnrecWaste% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 83.25% | 0.0066 | 0.0064 | 2.3% | 12.1% | 85.6% | 0.0% | 0.0% | 1.14% | 35.5 | 0.0% | 62.1% |
| `PACT_Dual` | 83.25% | 0.0066 | 0.0066 | 2.3% | 12.1% | 85.6% | 0.0% | 0.0% | 0.88% | 34.7 | 0.0% | 0.0% |
| `PACT_TriView` | 83.25% | 0.0066 | 0.0066 | 2.3% | 12.1% | 85.6% | 0.0% | 0.0% | 0.78% | 73.1 | 0.0% | 0.0% |

#### 发生共识前缀子集上的判别力 AUROC
| 验证器 | Tier-1 N | Tier-1 Err% | Tier-1 AUROC | Tier-2 N | Tier-2 Err% | Tier-2 AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_p_adapt` | 15324 | 0.626% | 0.9838 | 1326 | 2.715% | 0.9888 |
| `PACT_Dual` | 15324 | 0.626% | 0.8799 | 1326 | 2.715% | 0.8914 |
| `PACT_TriView` | 15324 | 0.626% | 0.8687 | 1326 | 2.715% | 0.849 |

---

## Module 2 (WP-12)：完整公平 Cost-at-Matched-Risk@80% 前沿与端到端延迟开销分解

- **ModelSwitch 开发集外部权重（`Hard-201` 单轨准确率）**：`W_beta(DS)=0.7861`, `W_beta(Q38)=0.7973`

### Hard-201（Min Acc ≥ `0.85`）

#### A. Cost-at-Matched-Risk@80% 按 Avg Tok 最小可行配置
- **Risk@80% ≤ `0.060`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min AvgTok=`137,455.5` (`Fixed_Hetero_K8_p_adapt`, Acc=`0.8557`, Risk@80%=`0.05590`, E-AURC=`0.04883`)
  - `ModelSwitch+p_adapt_GateVote`: *Infeasible*
  - `ModelSwitch+p_adapt_VoteOnly`: min AvgTok=`81,488.7` (`MS_Vote_DS2Q38_k4+4_g1.00+p_adapt`, Acc=`0.8507`, Risk@80%=`0.04969`, E-AURC=`0.05720`)
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: min AvgTok=`71,972.5` (`PACT_1Pass_t0.3_TPCS`, Acc=`0.8536`, Risk@80%=`0.05994`, E-AURC=`0.05077`)
  - `PACT_Dual`: *Infeasible*
  - `PACT_TriView`: *Infeasible*
  - `ReasonFlux_1.5B`: *Infeasible*
  - `ReasonFlux_7B`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: *Infeasible*
- **Risk@80% ≤ `0.065`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min AvgTok=`137,455.5` (`Fixed_Hetero_K8_p_adapt`, Acc=`0.8557`, Risk@80%=`0.05590`, E-AURC=`0.04883`)
  - `ModelSwitch+p_adapt_GateVote`: *Infeasible*
  - `ModelSwitch+p_adapt_VoteOnly`: min AvgTok=`81,488.7` (`MS_Vote_DS2Q38_k4+4_g1.00+p_adapt`, Acc=`0.8507`, Risk@80%=`0.04969`, E-AURC=`0.05720`)
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: min AvgTok=`71,972.5` (`PACT_1Pass_t0.3_TPCS`, Acc=`0.8536`, Risk@80%=`0.05994`, E-AURC=`0.05077`)
  - `PACT_Dual`: *Infeasible*
  - `PACT_TriView`: *Infeasible*
  - `ReasonFlux_1.5B`: *Infeasible*
  - `ReasonFlux_7B`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: *Infeasible*
- **Risk@80% ≤ `0.075`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min AvgTok=`137,455.5` (`Fixed_Hetero_K8_p_adapt`, Acc=`0.8557`, Risk@80%=`0.05590`, E-AURC=`0.04883`)
  - `ModelSwitch+p_adapt_GateVote`: *Infeasible*
  - `ModelSwitch+p_adapt_VoteOnly`: min AvgTok=`81,488.7` (`MS_Vote_DS2Q38_k4+4_g1.00+p_adapt`, Acc=`0.8507`, Risk@80%=`0.04969`, E-AURC=`0.05720`)
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: min AvgTok=`71,972.5` (`PACT_1Pass_t0.3_TPCS`, Acc=`0.8536`, Risk@80%=`0.05994`, E-AURC=`0.05077`)
  - `PACT_Dual`: min AvgTok=`63,944.1` (`PACT_Dual_t0.3_TPCS`, Acc=`0.8561`, Risk@80%=`0.07460`, E-AURC=`0.04218`)
  - `PACT_TriView`: min AvgTok=`64,405.3` (`PACT_TriView_t0.3_TPCS`, Acc=`0.8587`, Risk@80%=`0.07137`, E-AURC=`0.04475`)
  - `ReasonFlux_1.5B`: *Infeasible*
  - `ReasonFlux_7B`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: min AvgTok=`61,729.2` (`B_NoGate_VerVote_p_adapt`, Acc=`0.8519`, Risk@80%=`0.06621`, E-AURC=`0.05206`)
- **Risk@80% ≤ `0.085`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min AvgTok=`137,455.5` (`Fixed_Hetero_K8_p_adapt`, Acc=`0.8557`, Risk@80%=`0.05590`, E-AURC=`0.04883`)
  - `ModelSwitch+p_adapt_GateVote`: *Infeasible*
  - `ModelSwitch+p_adapt_VoteOnly`: min AvgTok=`81,488.7` (`MS_Vote_DS2Q38_k4+4_g1.00+p_adapt`, Acc=`0.8507`, Risk@80%=`0.04969`, E-AURC=`0.05720`)
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: min AvgTok=`71,972.5` (`PACT_1Pass_t0.3_TPCS`, Acc=`0.8536`, Risk@80%=`0.05994`, E-AURC=`0.05077`)
  - `PACT_Dual`: min AvgTok=`63,944.1` (`PACT_Dual_t0.3_TPCS`, Acc=`0.8561`, Risk@80%=`0.07460`, E-AURC=`0.04218`)
  - `PACT_TriView`: min AvgTok=`64,405.3` (`PACT_TriView_t0.3_TPCS`, Acc=`0.8587`, Risk@80%=`0.07137`, E-AURC=`0.04475`)
  - `ReasonFlux_1.5B`: min AvgTok=`63,195.0` (`RF_1.5B_last_t0.3_TPCS`, Acc=`0.8610`, Risk@80%=`0.08466`, E-AURC=`0.06048`)
  - `ReasonFlux_7B`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: min AvgTok=`61,729.2` (`B_NoGate_VerVote_p_adapt`, Acc=`0.8519`, Risk@80%=`0.06621`, E-AURC=`0.05206`)

#### B. Cost-at-Matched-Risk@80% 按 E2E USD / 1k 查询最小可行配置
- **Risk@80% ≤ `0.060`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min USD/1k=`$68.9179` (`Fixed_Hetero_K8_p_adapt`, AvgTok=`137,455.5`, Risk@80%=`0.05590`)
  - `ModelSwitch+p_adapt_GateVote`: *Infeasible*
  - `ModelSwitch+p_adapt_VoteOnly`: min USD/1k=`$40.8611` (`MS_Vote_DS2Q38_k4+4_g1.00+p_adapt`, AvgTok=`81,488.7`, Risk@80%=`0.04969`)
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: min USD/1k=`$36.0671` (`PACT_1Pass_t0.3_TPCS`, AvgTok=`71,972.5`, Risk@80%=`0.05994`)
  - `PACT_Dual`: *Infeasible*
  - `PACT_TriView`: *Infeasible*
  - `ReasonFlux_1.5B`: *Infeasible*
  - `ReasonFlux_7B`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: *Infeasible*
- **Risk@80% ≤ `0.065`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min USD/1k=`$68.9179` (`Fixed_Hetero_K8_p_adapt`, AvgTok=`137,455.5`, Risk@80%=`0.05590`)
  - `ModelSwitch+p_adapt_GateVote`: *Infeasible*
  - `ModelSwitch+p_adapt_VoteOnly`: min USD/1k=`$40.8611` (`MS_Vote_DS2Q38_k4+4_g1.00+p_adapt`, AvgTok=`81,488.7`, Risk@80%=`0.04969`)
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: min USD/1k=`$36.0671` (`PACT_1Pass_t0.3_TPCS`, AvgTok=`71,972.5`, Risk@80%=`0.05994`)
  - `PACT_Dual`: *Infeasible*
  - `PACT_TriView`: *Infeasible*
  - `ReasonFlux_1.5B`: *Infeasible*
  - `ReasonFlux_7B`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: *Infeasible*
- **Risk@80% ≤ `0.075`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min USD/1k=`$68.7613` (`Fixed_Hetero_K8_RF15B`, AvgTok=`137,455.5`, Risk@80%=`0.07453`)
  - `ModelSwitch+p_adapt_GateVote`: *Infeasible*
  - `ModelSwitch+p_adapt_VoteOnly`: min USD/1k=`$40.8611` (`MS_Vote_DS2Q38_k4+4_g1.00+p_adapt`, AvgTok=`81,488.7`, Risk@80%=`0.04969`)
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: min USD/1k=`$36.0671` (`PACT_1Pass_t0.3_TPCS`, AvgTok=`71,972.5`, Risk@80%=`0.05994`)
  - `PACT_Dual`: min USD/1k=`$32.0975` (`PACT_Dual_t0.3_TPCS`, AvgTok=`63,944.1`, Risk@80%=`0.07460`)
  - `PACT_TriView`: min USD/1k=`$32.3287` (`PACT_TriView_t0.3_TPCS`, AvgTok=`64,405.3`, Risk@80%=`0.07137`)
  - `ReasonFlux_1.5B`: *Infeasible*
  - `ReasonFlux_7B`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: min USD/1k=`$30.9349` (`B_NoGate_VerVote_p_adapt`, AvgTok=`61,729.2`, Risk@80%=`0.06621`)
- **Risk@80% ≤ `0.085`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min USD/1k=`$68.7613` (`Fixed_Hetero_K8_RF15B`, AvgTok=`137,455.5`, Risk@80%=`0.07453`)
  - `ModelSwitch+p_adapt_GateVote`: *Infeasible*
  - `ModelSwitch+p_adapt_VoteOnly`: min USD/1k=`$40.8611` (`MS_Vote_DS2Q38_k4+4_g1.00+p_adapt`, AvgTok=`81,488.7`, Risk@80%=`0.04969`)
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: min USD/1k=`$36.0671` (`PACT_1Pass_t0.3_TPCS`, AvgTok=`71,972.5`, Risk@80%=`0.05994`)
  - `PACT_Dual`: min USD/1k=`$32.0975` (`PACT_Dual_t0.3_TPCS`, AvgTok=`63,944.1`, Risk@80%=`0.07460`)
  - `PACT_TriView`: min USD/1k=`$32.3287` (`PACT_TriView_t0.3_TPCS`, AvgTok=`64,405.3`, Risk@80%=`0.07137`)
  - `ReasonFlux_1.5B`: min USD/1k=`$31.6128` (`RF_1.5B_last_t0.3_TPCS`, AvgTok=`63,195.0`, Risk@80%=`0.08466`)
  - `ReasonFlux_7B`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: min USD/1k=`$30.9349` (`B_NoGate_VerVote_p_adapt`, AvgTok=`61,729.2`, Risk@80%=`0.06621`)

#### D. 代表性策略端到端开销与延迟分解（含验证器前向 & GPU 折算成本）
| 策略 | AvgTok | Acc | AURC | Risk@80% | GenPar(s) | VerScored | VerGPU(ms) | E2E_Par(s) | VerLat% | GenUSD/1k | VerUSD/1k | E2E_USD/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_t0.3_TPCS` | 71,972.5 | 0.8536 | 0.06242 | 0.05994 | N/A | 3.39 | 832.1 | N/A | N/A | $35.99 | $0.0809 | $36.07 |
| `PACT_1Pass_t0.5_TPCS` | 79,194.2 | 0.8549 | 0.06183 | 0.05907 | N/A | 3.73 | 917.5 | N/A | N/A | $39.60 | $0.0892 | $39.69 |
| `B_NoGate_VerVote_p_adapt` | 61,729.2 | 0.8519 | 0.06399 | 0.06621 | N/A | 2.94 | 723.5 | N/A | N/A | $30.86 | $0.0703 | $30.93 |
| `PACT_Dual_t0.5_TPCS` | 69,122.5 | 0.8578 | 0.05253 | 0.07205 | N/A | 3.24 | 1384.6 | N/A | N/A | $34.56 | $0.1346 | $34.70 |
| `PACT_TriView_t0.5_TPCS` | 71,430.2 | 0.8596 | 0.05425 | 0.06789 | N/A | 3.32 | 1416.2 | N/A | N/A | $35.72 | $0.1377 | $35.85 |
| `Fixed_Hetero_K4_p_adapt` | 68,796.1 | 0.8361 | 0.06471 | 0.06714 | N/A | 3.98 | 978.0 | N/A | N/A | $34.40 | $0.0951 | $34.49 |
| `Fixed_Hetero_K8_p_adapt` | 137,455.5 | 0.8557 | 0.06014 | 0.05590 | N/A | 7.96 | 1955.5 | N/A | N/A | $68.73 | $0.1901 | $68.92 |
| `Fixed_Hetero_K8_Tri` | 137,455.5 | 0.8607 | 0.04948 | 0.07453 | N/A | 7.96 | 3394.7 | N/A | N/A | $68.73 | $0.3300 | $69.06 |
| `MS_Weighted_DS2Q38_k2+4_g1.00` | 44,502.0 | 0.8314 | 0.12256 | 0.11954 | N/A | 0.00 | 0.0 | N/A | N/A | $22.25 | $0.0000 | $22.25 |
| `MS_Weighted_Q38toDS_k2+4_g1.00` | 58,913.4 | 0.8328 | 0.10270 | 0.09777 | N/A | 0.00 | 0.0 | N/A | N/A | $29.46 | $0.0000 | $29.46 |
| `MS_Vote_Q38toDS_k2+4_g1.00+p_adapt` | 58,913.4 | 0.8489 | 0.06629 | 0.07876 | N/A | 2.67 | 657.1 | N/A | N/A | $29.46 | $0.0639 | $29.52 |
| `MS_Gate_Q38toDS_k2+4_gt0.5+p_adapt` | 71,526.3 | 0.8460 | 0.06360 | 0.06516 | N/A | 3.32 | 815.1 | N/A | N/A | $35.76 | $0.0792 | $35.84 |
| `RF_1.5B_last_t0.5_TPCS` | 77,871.2 | 0.8629 | 0.06893 | 0.07733 | N/A | 3.74 | 190.6 | N/A | N/A | $38.94 | $0.0185 | $38.95 |
| `RF_7B_last_t0.5_TPCS` | 62,242.2 | 0.8393 | 0.07218 | 0.08398 | N/A | 2.97 | 634.9 | N/A | N/A | $31.12 | $0.0617 | $31.18 |
| `RF_7B_mean_t0.5_TPCS` | 62,169.2 | 0.8393 | 0.08951 | 0.08484 | N/A | 2.96 | 633.8 | N/A | N/A | $31.08 | $0.0616 | $31.15 |
| `ESC_W2_Hetero` | 59,130.2 | 0.8358 | 0.08897 | 0.08427 | N/A | 0.00 | 0.0 | N/A | N/A | $29.57 | $0.0000 | $29.57 |
| `ASC_p0.90_Hetero` | 78,647.9 | 0.8385 | 0.07738 | 0.08005 | N/A | 0.00 | 0.0 | N/A | N/A | $39.32 | $0.0000 | $39.32 |
| `Adap_Ungated_SC` | 61,729.2 | 0.8348 | 0.08904 | 0.08447 | N/A | 0.00 | 0.0 | N/A | N/A | $30.86 | $0.0000 | $30.86 |

### frozen200（Min Acc ≥ `0.94`）

#### A. Cost-at-Matched-Risk@80% 按 Avg Tok 最小可行配置
- **Risk@80% ≤ `0.005`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min AvgTok=`41,746.3` (`Fixed_Hetero_K4_RF7B_mean`, Acc=`0.9476`, Risk@80%=`0.00000`, E-AURC=`0.00173`)
  - `LLM_Jury`: min AvgTok=`54,805.5` (`Jury_3Fam_K6`, Acc=`0.9509`, Risk@80%=`0.00127`, E-AURC=`0.00185`)
  - `ModelSwitch+p_adapt_GateVote`: *Infeasible*
  - `ModelSwitch+p_adapt_VoteOnly`: *Infeasible*
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: *Infeasible*
  - `PACT_Dual`: *Infeasible*
  - `PACT_TriView`: min AvgTok=`41,472.7` (`PACT_TriView_t0.3_TPCS`, Acc=`0.9416`, Risk@80%=`0.00444`, E-AURC=`0.00313`)
  - `ReasonFlux_1.5B`: *Infeasible*
  - `ReasonFlux_7B`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: min AvgTok=`41,472.7` (`B_NoGate_VerVote_tri`, Acc=`0.9416`, Risk@80%=`0.00444`, E-AURC=`0.00313`)
- **Risk@80% ≤ `0.010`**:
  - `ASC`: min AvgTok=`46,044.0` (`ASC_p0.90_Hetero`, Acc=`0.9438`, Risk@80%=`0.00833`, E-AURC=`0.00870`)
  - `ESC`: min AvgTok=`60,329.4` (`ESC_W4_Hetero`, Acc=`0.9437`, Risk@80%=`0.00583`, E-AURC=`0.00643`)
  - `Fixed_Verifier`: min AvgTok=`41,746.3` (`Fixed_Hetero_K4_RF7B_mean`, Acc=`0.9476`, Risk@80%=`0.00000`, E-AURC=`0.00173`)
  - `LLM_Jury`: min AvgTok=`54,805.5` (`Jury_3Fam_K6`, Acc=`0.9509`, Risk@80%=`0.00127`, E-AURC=`0.00185`)
  - `ModelSwitch+p_adapt_GateVote`: min AvgTok=`32,315.0` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, Acc=`0.9447`, Risk@80%=`0.00987`, E-AURC=`0.00331`)
  - `ModelSwitch+p_adapt_VoteOnly`: min AvgTok=`31,980.0` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, Acc=`0.9447`, Risk@80%=`0.00987`, E-AURC=`0.00325`)
  - `ModelSwitch_Weighted`: min AvgTok=`63,102.0` (`MS_Weighted_Q38toDS_k4+4_g0.75`, Acc=`0.9500`, Risk@80%=`0.00538`, E-AURC=`0.00573`)
  - `PACT_1Pass`: min AvgTok=`41,472.7` (`PACT_1Pass_t0.3_TPCS`, Acc=`0.9466`, Risk@80%=`0.00956`, E-AURC=`0.00453`)
  - `PACT_Dual`: min AvgTok=`41,472.7` (`PACT_Dual_t0.3_TPCS`, Acc=`0.9516`, Risk@80%=`0.00813`, E-AURC=`0.00373`)
  - `PACT_TriView`: min AvgTok=`41,472.7` (`PACT_TriView_t0.3_TPCS`, Acc=`0.9416`, Risk@80%=`0.00444`, E-AURC=`0.00313`)
  - `ReasonFlux_1.5B`: min AvgTok=`68,932.5` (`RF_1.5B_last_t0.7_TPCS`, Acc=`0.9454`, Risk@80%=`0.00775`, E-AURC=`0.00363`)
  - `ReasonFlux_7B`: min AvgTok=`41,472.7` (`RF_7B_mean_t0.3_TPCS`, Acc=`0.9516`, Risk@80%=`0.00631`, E-AURC=`0.00650`)
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: min AvgTok=`41,472.7` (`B_NoGate_VerVote_tri`, Acc=`0.9416`, Risk@80%=`0.00444`, E-AURC=`0.00313`)
- **Risk@80% ≤ `0.015`**:
  - `ASC`: min AvgTok=`36,661.2` (`ASC_p0.85_Hetero`, Acc=`0.9441`, Risk@80%=`0.01300`, E-AURC=`0.01314`)
  - `ESC`: min AvgTok=`40,201.1` (`ESC_W2_Hetero`, Acc=`0.9438`, Risk@80%=`0.01300`, E-AURC=`0.01314`)
  - `Fixed_Verifier`: min AvgTok=`41,746.3` (`Fixed_Hetero_K4_RF7B_mean`, Acc=`0.9476`, Risk@80%=`0.00000`, E-AURC=`0.00173`)
  - `LLM_Jury`: min AvgTok=`54,805.5` (`Jury_3Fam_K6`, Acc=`0.9509`, Risk@80%=`0.00127`, E-AURC=`0.00185`)
  - `ModelSwitch+p_adapt_GateVote`: min AvgTok=`32,315.0` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, Acc=`0.9447`, Risk@80%=`0.00987`, E-AURC=`0.00331`)
  - `ModelSwitch+p_adapt_VoteOnly`: min AvgTok=`31,980.0` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, Acc=`0.9447`, Risk@80%=`0.00987`, E-AURC=`0.00325`)
  - `ModelSwitch_Weighted`: min AvgTok=`63,102.0` (`MS_Weighted_Q38toDS_k4+4_g0.75`, Acc=`0.9500`, Risk@80%=`0.00538`, E-AURC=`0.00573`)
  - `PACT_1Pass`: min AvgTok=`41,472.7` (`PACT_1Pass_t0.3_TPCS`, Acc=`0.9466`, Risk@80%=`0.00956`, E-AURC=`0.00453`)
  - `PACT_Dual`: min AvgTok=`41,472.7` (`PACT_Dual_t0.3_TPCS`, Acc=`0.9516`, Risk@80%=`0.00813`, E-AURC=`0.00373`)
  - `PACT_TriView`: min AvgTok=`41,472.7` (`PACT_TriView_t0.3_TPCS`, Acc=`0.9416`, Risk@80%=`0.00444`, E-AURC=`0.00313`)
  - `ReasonFlux_1.5B`: min AvgTok=`42,517.4` (`RF_1.5B_last_t0.3_TPCS`, Acc=`0.9466`, Risk@80%=`0.01437`, E-AURC=`0.00534`)
  - `ReasonFlux_7B`: min AvgTok=`41,472.7` (`RF_7B_mean_t0.3_TPCS`, Acc=`0.9516`, Risk@80%=`0.00631`, E-AURC=`0.00650`)
  - `Ungated_SC`: min AvgTok=`41,472.7` (`Adap_Ungated_SC`, Acc=`0.9437`, Risk@80%=`0.01300`, E-AURC=`0.01309`)
  - `Ungated_VerVote`: min AvgTok=`41,472.7` (`B_NoGate_VerVote_tri`, Acc=`0.9416`, Risk@80%=`0.00444`, E-AURC=`0.00313`)
- **Risk@80% ≤ `0.020`**:
  - `ASC`: min AvgTok=`36,661.2` (`ASC_p0.85_Hetero`, Acc=`0.9441`, Risk@80%=`0.01300`, E-AURC=`0.01314`)
  - `ESC`: min AvgTok=`40,201.1` (`ESC_W2_Hetero`, Acc=`0.9438`, Risk@80%=`0.01300`, E-AURC=`0.01314`)
  - `Fixed_Verifier`: min AvgTok=`41,746.3` (`Fixed_Hetero_K4_RF7B_mean`, Acc=`0.9476`, Risk@80%=`0.00000`, E-AURC=`0.00173`)
  - `LLM_Jury`: min AvgTok=`54,805.5` (`Jury_3Fam_K6`, Acc=`0.9509`, Risk@80%=`0.00127`, E-AURC=`0.00185`)
  - `ModelSwitch+p_adapt_GateVote`: min AvgTok=`32,315.0` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, Acc=`0.9447`, Risk@80%=`0.00987`, E-AURC=`0.00331`)
  - `ModelSwitch+p_adapt_VoteOnly`: min AvgTok=`31,980.0` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, Acc=`0.9447`, Risk@80%=`0.00987`, E-AURC=`0.00325`)
  - `ModelSwitch_Weighted`: min AvgTok=`63,102.0` (`MS_Weighted_Q38toDS_k4+4_g0.75`, Acc=`0.9500`, Risk@80%=`0.00538`, E-AURC=`0.00573`)
  - `PACT_1Pass`: min AvgTok=`41,472.7` (`PACT_1Pass_t0.3_TPCS`, Acc=`0.9466`, Risk@80%=`0.00956`, E-AURC=`0.00453`)
  - `PACT_Dual`: min AvgTok=`41,472.7` (`PACT_Dual_t0.3_TPCS`, Acc=`0.9516`, Risk@80%=`0.00813`, E-AURC=`0.00373`)
  - `PACT_TriView`: min AvgTok=`41,472.7` (`PACT_TriView_t0.3_TPCS`, Acc=`0.9416`, Risk@80%=`0.00444`, E-AURC=`0.00313`)
  - `ReasonFlux_1.5B`: min AvgTok=`42,517.4` (`RF_1.5B_last_t0.3_TPCS`, Acc=`0.9466`, Risk@80%=`0.01437`, E-AURC=`0.00534`)
  - `ReasonFlux_7B`: min AvgTok=`41,472.7` (`RF_7B_mean_t0.3_TPCS`, Acc=`0.9516`, Risk@80%=`0.00631`, E-AURC=`0.00650`)
  - `Ungated_SC`: min AvgTok=`41,472.7` (`Adap_Ungated_SC`, Acc=`0.9437`, Risk@80%=`0.01300`, E-AURC=`0.01309`)
  - `Ungated_VerVote`: min AvgTok=`41,472.7` (`B_NoGate_VerVote_tri`, Acc=`0.9416`, Risk@80%=`0.00444`, E-AURC=`0.00313`)

#### B. Cost-at-Matched-Risk@80% 按 E2E USD / 1k 查询最小可行配置
- **Risk@80% ≤ `0.005`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min USD/1k=`$20.9118` (`Fixed_Hetero_K4_RF7B_mean`, AvgTok=`41,746.3`, Risk@80%=`0.00000`)
  - `LLM_Jury`: min USD/1k=`$27.4028` (`Jury_3Fam_K6`, AvgTok=`54,805.5`, Risk@80%=`0.00127`)
  - `ModelSwitch+p_adapt_GateVote`: *Infeasible*
  - `ModelSwitch+p_adapt_VoteOnly`: *Infeasible*
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: *Infeasible*
  - `PACT_Dual`: *Infeasible*
  - `PACT_TriView`: min USD/1k=`$20.7936` (`PACT_TriView_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00444`)
  - `ReasonFlux_1.5B`: *Infeasible*
  - `ReasonFlux_7B`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: min USD/1k=`$20.7936` (`B_NoGate_VerVote_tri`, AvgTok=`41,472.7`, Risk@80%=`0.00444`)
- **Risk@80% ≤ `0.010`**:
  - `ASC`: min USD/1k=`$23.0220` (`ASC_p0.90_Hetero`, AvgTok=`46,044.0`, Risk@80%=`0.00833`)
  - `ESC`: min USD/1k=`$30.1647` (`ESC_W4_Hetero`, AvgTok=`60,329.4`, Risk@80%=`0.00583`)
  - `Fixed_Verifier`: min USD/1k=`$20.9118` (`Fixed_Hetero_K4_RF7B_mean`, AvgTok=`41,746.3`, Risk@80%=`0.00000`)
  - `LLM_Jury`: min USD/1k=`$27.4028` (`Jury_3Fam_K6`, AvgTok=`54,805.5`, Risk@80%=`0.00127`)
  - `ModelSwitch+p_adapt_GateVote`: min USD/1k=`$16.1858` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, AvgTok=`32,315.0`, Risk@80%=`0.00987`)
  - `ModelSwitch+p_adapt_VoteOnly`: min USD/1k=`$16.0183` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, AvgTok=`31,980.0`, Risk@80%=`0.00987`)
  - `ModelSwitch_Weighted`: min USD/1k=`$31.5510` (`MS_Weighted_Q38toDS_k4+4_g0.75`, AvgTok=`63,102.0`, Risk@80%=`0.00538`)
  - `PACT_1Pass`: min USD/1k=`$20.7693` (`PACT_1Pass_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00956`)
  - `PACT_Dual`: min USD/1k=`$20.7936` (`PACT_Dual_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00813`)
  - `PACT_TriView`: min USD/1k=`$20.7936` (`PACT_TriView_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00444`)
  - `ReasonFlux_1.5B`: min USD/1k=`$34.4794` (`RF_1.5B_last_t0.7_TPCS`, AvgTok=`68,932.5`, Risk@80%=`0.00775`)
  - `ReasonFlux_7B`: min USD/1k=`$20.7617` (`RF_7B_mean_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00631`)
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: min USD/1k=`$20.7693` (`B_NoGate_VerVote_p_adapt`, AvgTok=`41,472.7`, Risk@80%=`0.00956`)
- **Risk@80% ≤ `0.015`**:
  - `ASC`: min USD/1k=`$18.3306` (`ASC_p0.85_Hetero`, AvgTok=`36,661.2`, Risk@80%=`0.01300`)
  - `ESC`: min USD/1k=`$20.1005` (`ESC_W2_Hetero`, AvgTok=`40,201.1`, Risk@80%=`0.01300`)
  - `Fixed_Verifier`: min USD/1k=`$20.9118` (`Fixed_Hetero_K4_RF7B_mean`, AvgTok=`41,746.3`, Risk@80%=`0.00000`)
  - `LLM_Jury`: min USD/1k=`$27.4028` (`Jury_3Fam_K6`, AvgTok=`54,805.5`, Risk@80%=`0.00127`)
  - `ModelSwitch+p_adapt_GateVote`: min USD/1k=`$16.1858` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, AvgTok=`32,315.0`, Risk@80%=`0.00987`)
  - `ModelSwitch+p_adapt_VoteOnly`: min USD/1k=`$16.0183` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, AvgTok=`31,980.0`, Risk@80%=`0.00987`)
  - `ModelSwitch_Weighted`: min USD/1k=`$31.5510` (`MS_Weighted_Q38toDS_k4+4_g0.75`, AvgTok=`63,102.0`, Risk@80%=`0.00538`)
  - `PACT_1Pass`: min USD/1k=`$20.7693` (`PACT_1Pass_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00956`)
  - `PACT_Dual`: min USD/1k=`$20.7936` (`PACT_Dual_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00813`)
  - `PACT_TriView`: min USD/1k=`$20.7936` (`PACT_TriView_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00444`)
  - `ReasonFlux_1.5B`: min USD/1k=`$21.2655` (`RF_1.5B_last_t0.3_TPCS`, AvgTok=`42,517.4`, Risk@80%=`0.01437`)
  - `ReasonFlux_7B`: min USD/1k=`$20.7617` (`RF_7B_mean_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00631`)
  - `Ungated_SC`: min USD/1k=`$20.7363` (`Adap_Ungated_SC`, AvgTok=`41,472.7`, Risk@80%=`0.01300`)
  - `Ungated_VerVote`: min USD/1k=`$20.7693` (`B_NoGate_VerVote_p_adapt`, AvgTok=`41,472.7`, Risk@80%=`0.00956`)
- **Risk@80% ≤ `0.020`**:
  - `ASC`: min USD/1k=`$18.3306` (`ASC_p0.85_Hetero`, AvgTok=`36,661.2`, Risk@80%=`0.01300`)
  - `ESC`: min USD/1k=`$20.1005` (`ESC_W2_Hetero`, AvgTok=`40,201.1`, Risk@80%=`0.01300`)
  - `Fixed_Verifier`: min USD/1k=`$20.9118` (`Fixed_Hetero_K4_RF7B_mean`, AvgTok=`41,746.3`, Risk@80%=`0.00000`)
  - `LLM_Jury`: min USD/1k=`$27.4028` (`Jury_3Fam_K6`, AvgTok=`54,805.5`, Risk@80%=`0.00127`)
  - `ModelSwitch+p_adapt_GateVote`: min USD/1k=`$16.1858` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, AvgTok=`32,315.0`, Risk@80%=`0.00987`)
  - `ModelSwitch+p_adapt_VoteOnly`: min USD/1k=`$16.0183` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, AvgTok=`31,980.0`, Risk@80%=`0.00987`)
  - `ModelSwitch_Weighted`: min USD/1k=`$31.5510` (`MS_Weighted_Q38toDS_k4+4_g0.75`, AvgTok=`63,102.0`, Risk@80%=`0.00538`)
  - `PACT_1Pass`: min USD/1k=`$20.7693` (`PACT_1Pass_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00956`)
  - `PACT_Dual`: min USD/1k=`$20.7936` (`PACT_Dual_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00813`)
  - `PACT_TriView`: min USD/1k=`$20.7936` (`PACT_TriView_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00444`)
  - `ReasonFlux_1.5B`: min USD/1k=`$21.2655` (`RF_1.5B_last_t0.3_TPCS`, AvgTok=`42,517.4`, Risk@80%=`0.01437`)
  - `ReasonFlux_7B`: min USD/1k=`$20.7617` (`RF_7B_mean_t0.3_TPCS`, AvgTok=`41,472.7`, Risk@80%=`0.00631`)
  - `Ungated_SC`: min USD/1k=`$20.7363` (`Adap_Ungated_SC`, AvgTok=`41,472.7`, Risk@80%=`0.01300`)
  - `Ungated_VerVote`: min USD/1k=`$20.7693` (`B_NoGate_VerVote_p_adapt`, AvgTok=`41,472.7`, Risk@80%=`0.00956`)

#### C. Cost-at-Matched-Risk@80% 按端到端并行关键路径延迟（s/query）
- **Risk@80% ≤ `0.005`**:
  - `ASC`: *Infeasible*
  - `ESC`: *Infeasible*
  - `Fixed_Verifier`: min E2E_Lat=`160.624s` (`Fixed_Hetero_K4_RF7B_mean`, Risk@80%=`0.00000`)
  - `LLM_Jury`: min E2E_Lat=`198.063s` (`Jury_3Fam_K6`, Risk@80%=`0.00127`)
  - `ModelSwitch+p_adapt_GateVote`: *Infeasible*
  - `ModelSwitch+p_adapt_VoteOnly`: *Infeasible*
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: *Infeasible*
  - `PACT_Dual`: *Infeasible*
  - `PACT_TriView`: min E2E_Lat=`244.480s` (`PACT_TriView_t0.3_TPCS`, Risk@80%=`0.00444`)
  - `ReasonFlux_1.5B`: *Infeasible*
  - `ReasonFlux_7B`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: min E2E_Lat=`244.480s` (`B_NoGate_VerVote_tri`, Risk@80%=`0.00444`)
- **Risk@80% ≤ `0.010`**:
  - `ASC`: min E2E_Lat=`344.797s` (`ASC_p0.90_Hetero`, Risk@80%=`0.00833`)
  - `ESC`: min E2E_Lat=`233.618s` (`ESC_W4_Hetero`, Risk@80%=`0.00583`)
  - `Fixed_Verifier`: min E2E_Lat=`160.624s` (`Fixed_Hetero_K4_RF7B_mean`, Risk@80%=`0.00000`)
  - `LLM_Jury`: min E2E_Lat=`178.987s` (`Jury_2Fam_K8`, Risk@80%=`0.00575`)
  - `ModelSwitch+p_adapt_GateVote`: min E2E_Lat=`167.609s` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, Risk@80%=`0.00987`)
  - `ModelSwitch+p_adapt_VoteOnly`: min E2E_Lat=`166.400s` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, Risk@80%=`0.00987`)
  - `ModelSwitch_Weighted`: min E2E_Lat=`183.545s` (`MS_Weighted_Q38toDS_k4+4_g0.75`, Risk@80%=`0.00538`)
  - `PACT_1Pass`: min E2E_Lat=`244.230s` (`PACT_1Pass_t0.3_TPCS`, Risk@80%=`0.00956`)
  - `PACT_Dual`: min E2E_Lat=`244.480s` (`PACT_Dual_t0.3_TPCS`, Risk@80%=`0.00813`)
  - `PACT_TriView`: min E2E_Lat=`244.480s` (`PACT_TriView_t0.3_TPCS`, Risk@80%=`0.00444`)
  - `ReasonFlux_1.5B`: min E2E_Lat=`375.243s` (`RF_1.5B_last_t0.7_TPCS`, Risk@80%=`0.00775`)
  - `ReasonFlux_7B`: min E2E_Lat=`244.151s` (`RF_7B_mean_t0.3_TPCS`, Risk@80%=`0.00631`)
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: min E2E_Lat=`244.230s` (`B_NoGate_VerVote_p_adapt`, Risk@80%=`0.00956`)
- **Risk@80% ≤ `0.015`**:
  - `ASC`: min E2E_Lat=`271.474s` (`ASC_p0.85_Hetero`, Risk@80%=`0.01300`)
  - `ESC`: min E2E_Lat=`233.618s` (`ESC_W4_Hetero`, Risk@80%=`0.00583`)
  - `Fixed_Verifier`: min E2E_Lat=`160.624s` (`Fixed_Hetero_K4_RF7B_mean`, Risk@80%=`0.00000`)
  - `LLM_Jury`: min E2E_Lat=`178.987s` (`Jury_2Fam_K8`, Risk@80%=`0.00575`)
  - `ModelSwitch+p_adapt_GateVote`: min E2E_Lat=`167.609s` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, Risk@80%=`0.00987`)
  - `ModelSwitch+p_adapt_VoteOnly`: min E2E_Lat=`166.400s` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, Risk@80%=`0.00987`)
  - `ModelSwitch_Weighted`: min E2E_Lat=`183.545s` (`MS_Weighted_Q38toDS_k4+4_g0.75`, Risk@80%=`0.00538`)
  - `PACT_1Pass`: min E2E_Lat=`244.230s` (`PACT_1Pass_t0.3_TPCS`, Risk@80%=`0.00956`)
  - `PACT_Dual`: min E2E_Lat=`244.480s` (`PACT_Dual_t0.3_TPCS`, Risk@80%=`0.00813`)
  - `PACT_TriView`: min E2E_Lat=`244.480s` (`PACT_TriView_t0.3_TPCS`, Risk@80%=`0.00444`)
  - `ReasonFlux_1.5B`: min E2E_Lat=`248.950s` (`RF_1.5B_last_t0.3_TPCS`, Risk@80%=`0.01437`)
  - `ReasonFlux_7B`: min E2E_Lat=`244.151s` (`RF_7B_mean_t0.3_TPCS`, Risk@80%=`0.00631`)
  - `Ungated_SC`: min E2E_Lat=`243.891s` (`Adap_Ungated_SC`, Risk@80%=`0.01300`)
  - `Ungated_VerVote`: min E2E_Lat=`244.230s` (`B_NoGate_VerVote_p_adapt`, Risk@80%=`0.00956`)
- **Risk@80% ≤ `0.020`**:
  - `ASC`: min E2E_Lat=`271.474s` (`ASC_p0.85_Hetero`, Risk@80%=`0.01300`)
  - `ESC`: min E2E_Lat=`233.618s` (`ESC_W4_Hetero`, Risk@80%=`0.00583`)
  - `Fixed_Verifier`: min E2E_Lat=`160.624s` (`Fixed_Hetero_K4_RF7B_mean`, Risk@80%=`0.00000`)
  - `LLM_Jury`: min E2E_Lat=`178.987s` (`Jury_2Fam_K8`, Risk@80%=`0.00575`)
  - `ModelSwitch+p_adapt_GateVote`: min E2E_Lat=`115.625s` (`MS_Gate_DS2Q38_k2+4_gt0.3+p_adapt`, Risk@80%=`0.01894`)
  - `ModelSwitch+p_adapt_VoteOnly`: min E2E_Lat=`115.114s` (`MS_Vote_DS2Q38_k4+4_g0.75+p_adapt`, Risk@80%=`0.01875`)
  - `ModelSwitch_Weighted`: min E2E_Lat=`183.545s` (`MS_Weighted_Q38toDS_k4+4_g0.75`, Risk@80%=`0.00538`)
  - `PACT_1Pass`: min E2E_Lat=`244.230s` (`PACT_1Pass_t0.3_TPCS`, Risk@80%=`0.00956`)
  - `PACT_Dual`: min E2E_Lat=`244.480s` (`PACT_Dual_t0.3_TPCS`, Risk@80%=`0.00813`)
  - `PACT_TriView`: min E2E_Lat=`244.480s` (`PACT_TriView_t0.3_TPCS`, Risk@80%=`0.00444`)
  - `ReasonFlux_1.5B`: min E2E_Lat=`248.950s` (`RF_1.5B_last_t0.3_TPCS`, Risk@80%=`0.01437`)
  - `ReasonFlux_7B`: min E2E_Lat=`244.151s` (`RF_7B_mean_t0.3_TPCS`, Risk@80%=`0.00631`)
  - `Ungated_SC`: min E2E_Lat=`243.891s` (`Adap_Ungated_SC`, Risk@80%=`0.01300`)
  - `Ungated_VerVote`: min E2E_Lat=`244.230s` (`B_NoGate_VerVote_p_adapt`, Risk@80%=`0.00956`)

#### D. 代表性策略端到端开销与延迟分解（含验证器前向 & GPU 折算成本）
| 策略 | AvgTok | Acc | AURC | Risk@80% | GenPar(s) | VerScored | VerGPU(ms) | E2E_Par(s) | VerLat% | GenUSD/1k | VerUSD/1k | E2E_USD/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_t0.3_TPCS` | 41,472.7 | 0.9466 | 0.00612 | 0.00956 | 243.89 | 2.41 | 339.4 | 244.23 | 0.14% | $20.74 | $0.0330 | $20.77 |
| `PACT_1Pass_t0.5_TPCS` | 42,016.2 | 0.9466 | 0.00606 | 0.00956 | 246.88 | 2.43 | 341.2 | 247.22 | 0.14% | $21.01 | $0.0332 | $21.04 |
| `B_NoGate_VerVote_p_adapt` | 41,472.7 | 0.9466 | 0.00612 | 0.00956 | 243.89 | 2.41 | 339.4 | 244.23 | 0.14% | $20.74 | $0.0330 | $20.77 |
| `PACT_Dual_t0.5_TPCS` | 41,508.2 | 0.9516 | 0.00503 | 0.00813 | 244.09 | 2.42 | 591.7 | 244.68 | 0.24% | $20.75 | $0.0575 | $20.81 |
| `PACT_TriView_t0.5_TPCS` | 41,948.8 | 0.9416 | 0.00502 | 0.00444 | 247.07 | 2.44 | 595.4 | 247.66 | 0.24% | $20.97 | $0.0579 | $21.03 |
| `Fixed_Hetero_K4_p_adapt` | 41,746.3 | 0.9402 | 0.00542 | 0.00625 | 160.23 | 3.91 | 549.2 | 160.78 | 0.34% | $20.87 | $0.0534 | $20.93 |
| `Fixed_Hetero_K8_p_adapt` | 83,528.5 | 0.9450 | 0.00487 | 0.00625 | 178.99 | 7.82 | 1098.6 | 180.09 | 0.61% | $41.76 | $0.1068 | $41.87 |
| `Fixed_Hetero_K8_Tri` | 83,528.5 | 0.9400 | 0.00354 | 0.00000 | 178.99 | 7.82 | 1907.2 | 180.89 | 1.05% | $41.76 | $0.1854 | $41.95 |
| `MS_Weighted_DS2Q38_k2+4_g1.00` | 36,138.0 | 0.9416 | 0.02913 | 0.02838 | 115.30 | 0.00 | 0.0 | 115.30 | 0.00% | $18.07 | $0.0000 | $18.07 |
| `MS_Weighted_Q38toDS_k2+4_g1.00` | 34,081.9 | 0.9522 | 0.02096 | 0.02027 | 166.89 | 0.00 | 0.0 | 166.89 | 0.00% | $17.04 | $0.0000 | $17.04 |
| `MS_Vote_Q38toDS_k2+4_g1.00+p_adapt` | 34,081.9 | 0.9503 | 0.00478 | 0.00987 | 166.89 | 2.14 | 300.6 | 167.19 | 0.18% | $17.04 | $0.0292 | $17.07 |
| `MS_Gate_Q38toDS_k2+4_gt0.5+p_adapt` | 35,260.2 | 0.9503 | 0.00489 | 0.00987 | 169.12 | 2.14 | 301.5 | 169.42 | 0.18% | $17.63 | $0.0293 | $17.66 |
| `RF_1.5B_last_t0.5_TPCS` | 49,089.3 | 0.9466 | 0.00693 | 0.01437 | 284.29 | 2.98 | 85.0 | 284.37 | 0.03% | $24.54 | $0.0083 | $24.55 |
| `RF_7B_last_t0.5_TPCS` | 41,483.9 | 0.9516 | 0.00922 | 0.01162 | 243.96 | 2.42 | 260.8 | 244.22 | 0.11% | $20.74 | $0.0254 | $20.77 |
| `RF_7B_mean_t0.5_TPCS` | 41,495.5 | 0.9516 | 0.00781 | 0.00631 | 244.02 | 2.42 | 260.6 | 244.28 | 0.11% | $20.75 | $0.0253 | $20.77 |
| `ESC_W2_Hetero` | 40,201.1 | 0.9438 | 0.01490 | 0.01300 | 272.90 | 0.00 | 0.0 | 272.90 | 0.00% | $20.10 | $0.0000 | $20.10 |
| `ASC_p0.90_Hetero` | 46,044.0 | 0.9438 | 0.01045 | 0.00833 | 344.80 | 0.00 | 0.0 | 344.80 | 0.00% | $23.02 | $0.0000 | $23.02 |
| `Adap_Ungated_SC` | 41,472.7 | 0.9437 | 0.01485 | 0.01300 | 243.89 | 0.00 | 0.0 | 243.89 | 0.00% | $20.74 | $0.0000 | $20.74 |
| `Jury_3Fam_K6` | 54,805.5 | 0.9509 | 0.00320 | 0.00127 | 198.06 | 0.00 | 0.0 | 198.06 | 0.00% | $27.40 | $0.0000 | $27.40 |

### GPQA-Diamond（Min Acc ≥ `0.90`）

#### A. Cost-at-Matched-Risk@80% 按 Avg Tok 最小可行配置
- **Risk@80% ≤ `0.030`**:
  - `ASC`: min AvgTok=`60,873.0` (`ASC_p0.95_Hetero`, Acc=`0.9167`, Risk@80%=`0.02672`, E-AURC=`0.02593`)
  - `ESC`: min AvgTok=`63,802.4` (`ESC_W4_Hetero`, Acc=`0.9167`, Risk@80%=`0.02672`, E-AURC=`0.02598`)
  - `Fixed_Verifier`: min AvgTok=`89,090.2` (`Fixed_Hetero_K8_Dual`, Acc=`0.9091`, Risk@80%=`0.02532`, E-AURC=`0.01689`)
  - `ModelSwitch+p_adapt_GateVote`: min AvgTok=`54,800.7` (`MS_Gate_Q38toDS_k2+4_gt0.7+p_adapt`, Acc=`0.9164`, Risk@80%=`0.02873`, E-AURC=`0.01862`)
  - `ModelSwitch+p_adapt_VoteOnly`: min AvgTok=`72,193.7` (`MS_Vote_Q38toDS_k4+4_g1.00+p_adapt`, Acc=`0.9192`, Risk@80%=`0.02532`, E-AURC=`0.01696`)
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: *Infeasible*
  - `PACT_Dual`: min AvgTok=`78,308.4` (`PACT_Dual_t0.6_TPCS`, Acc=`0.9101`, Risk@80%=`0.02886`, E-AURC=`0.01800`)
  - `PACT_TriView`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: *Infeasible*
- **Risk@80% ≤ `0.035`**:
  - `ASC`: min AvgTok=`48,063.5` (`ASC_p0.90_Hetero`, Acc=`0.9169`, Risk@80%=`0.03216`, E-AURC=`0.03088`)
  - `ESC`: min AvgTok=`63,802.4` (`ESC_W4_Hetero`, Acc=`0.9167`, Risk@80%=`0.02672`, E-AURC=`0.02598`)
  - `Fixed_Verifier`: min AvgTok=`44,551.7` (`Fixed_Hetero_K4_p_adapt`, Acc=`0.9154`, Risk@80%=`0.03177`, E-AURC=`0.02981`)
  - `ModelSwitch+p_adapt_GateVote`: min AvgTok=`41,244.8` (`MS_Gate_Q38toDS_k2+2_gt0.5+p_adapt`, Acc=`0.9154`, Risk@80%=`0.03367`, E-AURC=`0.02067`)
  - `ModelSwitch+p_adapt_VoteOnly`: min AvgTok=`34,323.0` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, Acc=`0.9146`, Risk@80%=`0.03342`, E-AURC=`0.02158`)
  - `ModelSwitch_Weighted`: min AvgTok=`67,999.6` (`MS_Weighted_Q38toDS_k4+4_g0.75`, Acc=`0.9192`, Risk@80%=`0.03429`, E-AURC=`0.03323`)
  - `PACT_1Pass`: min AvgTok=`61,739.1` (`PACT_1Pass_t0.3_TPCS`, Acc=`0.9190`, Risk@80%=`0.03430`, E-AURC=`0.02588`)
  - `PACT_Dual`: min AvgTok=`78,308.4` (`PACT_Dual_t0.6_TPCS`, Acc=`0.9101`, Risk@80%=`0.02886`, E-AURC=`0.01800`)
  - `PACT_TriView`: min AvgTok=`84,315.6` (`PACT_TriView_t0.7_TPCS`, Acc=`0.9098`, Risk@80%=`0.03241`, E-AURC=`0.01883`)
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: *Infeasible*
- **Risk@80% ≤ `0.040`**:
  - `ASC`: min AvgTok=`36,618.3` (`ASC_p0.85_Hetero`, Acc=`0.9173`, Risk@80%=`0.03941`, E-AURC=`0.03754`)
  - `ESC`: min AvgTok=`39,514.3` (`ESC_W2_Hetero`, Acc=`0.9173`, Risk@80%=`0.03941`, E-AURC=`0.03752`)
  - `Fixed_Verifier`: min AvgTok=`44,551.7` (`Fixed_Hetero_K4_p_adapt`, Acc=`0.9154`, Risk@80%=`0.03177`, E-AURC=`0.02981`)
  - `ModelSwitch+p_adapt_GateVote`: min AvgTok=`37,146.3` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, Acc=`0.9154`, Risk@80%=`0.03570`, E-AURC=`0.02107`)
  - `ModelSwitch+p_adapt_VoteOnly`: min AvgTok=`34,323.0` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, Acc=`0.9146`, Risk@80%=`0.03342`, E-AURC=`0.02158`)
  - `ModelSwitch_Weighted`: min AvgTok=`67,999.6` (`MS_Weighted_Q38toDS_k4+4_g0.75`, Acc=`0.9192`, Risk@80%=`0.03429`, E-AURC=`0.03323`)
  - `PACT_1Pass`: min AvgTok=`61,739.1` (`PACT_1Pass_t0.3_TPCS`, Acc=`0.9190`, Risk@80%=`0.03430`, E-AURC=`0.02588`)
  - `PACT_Dual`: min AvgTok=`53,478.3` (`PACT_Dual_t0.3_TPCS`, Acc=`0.9123`, Risk@80%=`0.03665`, E-AURC=`0.02272`)
  - `PACT_TriView`: min AvgTok=`58,675.1` (`PACT_TriView_t0.4_TPCS`, Acc=`0.9113`, Risk@80%=`0.03759`, E-AURC=`0.02404`)
  - `Ungated_SC`: min AvgTok=`41,616.0` (`Adap_Ungated_SC`, Acc=`0.9168`, Risk@80%=`0.03941`, E-AURC=`0.03747`)
  - `Ungated_VerVote`: min AvgTok=`41,616.0` (`B_NoGate_VerVote_p_adapt`, Acc=`0.9186`, Risk@80%=`0.03905`, E-AURC=`0.02859`)
- **Risk@80% ≤ `0.050`**:
  - `ASC`: min AvgTok=`36,618.3` (`ASC_p0.85_Hetero`, Acc=`0.9173`, Risk@80%=`0.03941`, E-AURC=`0.03754`)
  - `ESC`: min AvgTok=`39,514.3` (`ESC_W2_Hetero`, Acc=`0.9173`, Risk@80%=`0.03941`, E-AURC=`0.03752`)
  - `Fixed_Verifier`: min AvgTok=`44,551.7` (`Fixed_Hetero_K4_p_adapt`, Acc=`0.9154`, Risk@80%=`0.03177`, E-AURC=`0.02981`)
  - `ModelSwitch+p_adapt_GateVote`: min AvgTok=`37,146.3` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, Acc=`0.9154`, Risk@80%=`0.03570`, E-AURC=`0.02107`)
  - `ModelSwitch+p_adapt_VoteOnly`: min AvgTok=`24,409.8` (`MS_Vote_DS2Q38_k2+2_g1.00+p_adapt`, Acc=`0.9142`, Risk@80%=`0.04285`, E-AURC=`0.04172`)
  - `ModelSwitch_Weighted`: min AvgTok=`36,068.8` (`MS_Weighted_DS2Q38_k2+4_g1.00`, Acc=`0.9163`, Risk@80%=`0.04878`, E-AURC=`0.04616`)
  - `PACT_1Pass`: min AvgTok=`61,739.1` (`PACT_1Pass_t0.3_TPCS`, Acc=`0.9190`, Risk@80%=`0.03430`, E-AURC=`0.02588`)
  - `PACT_Dual`: min AvgTok=`53,478.3` (`PACT_Dual_t0.3_TPCS`, Acc=`0.9123`, Risk@80%=`0.03665`, E-AURC=`0.02272`)
  - `PACT_TriView`: min AvgTok=`52,617.3` (`PACT_TriView_t0.3_TPCS`, Acc=`0.9119`, Risk@80%=`0.04032`, E-AURC=`0.02491`)
  - `Ungated_SC`: min AvgTok=`41,616.0` (`Adap_Ungated_SC`, Acc=`0.9168`, Risk@80%=`0.03941`, E-AURC=`0.03747`)
  - `Ungated_VerVote`: min AvgTok=`41,616.0` (`B_NoGate_VerVote_p_adapt`, Acc=`0.9186`, Risk@80%=`0.03905`, E-AURC=`0.02859`)

#### B. Cost-at-Matched-Risk@80% 按 E2E USD / 1k 查询最小可行配置
- **Risk@80% ≤ `0.030`**:
  - `ASC`: min USD/1k=`$30.4365` (`ASC_p0.95_Hetero`, AvgTok=`60,873.0`, Risk@80%=`0.02672`)
  - `ESC`: min USD/1k=`$31.9012` (`ESC_W4_Hetero`, AvgTok=`63,802.4`, Risk@80%=`0.02672`)
  - `Fixed_Verifier`: min USD/1k=`$44.7299` (`Fixed_Hetero_K8_Dual`, AvgTok=`89,090.2`, Risk@80%=`0.02532`)
  - `ModelSwitch+p_adapt_GateVote`: min USD/1k=`$27.4649` (`MS_Gate_Q38toDS_k2+4_gt0.7+p_adapt`, AvgTok=`54,800.7`, Risk@80%=`0.02873`)
  - `ModelSwitch+p_adapt_VoteOnly`: min USD/1k=`$36.1557` (`MS_Vote_Q38toDS_k4+4_g1.00+p_adapt`, AvgTok=`72,193.7`, Risk@80%=`0.02532`)
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: *Infeasible*
  - `PACT_Dual`: min USD/1k=`$39.2865` (`PACT_Dual_t0.6_TPCS`, AvgTok=`78,308.4`, Risk@80%=`0.02886`)
  - `PACT_TriView`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: *Infeasible*
- **Risk@80% ≤ `0.035`**:
  - `ASC`: min USD/1k=`$24.0317` (`ASC_p0.90_Hetero`, AvgTok=`48,063.5`, Risk@80%=`0.03216`)
  - `ESC`: min USD/1k=`$31.9012` (`ESC_W4_Hetero`, AvgTok=`63,802.4`, Risk@80%=`0.02672`)
  - `Fixed_Verifier`: min USD/1k=`$22.3291` (`Fixed_Hetero_K4_p_adapt`, AvgTok=`44,551.7`, Risk@80%=`0.03177`)
  - `ModelSwitch+p_adapt_GateVote`: min USD/1k=`$20.6634` (`MS_Gate_Q38toDS_k2+2_gt0.5+p_adapt`, AvgTok=`41,244.8`, Risk@80%=`0.03367`)
  - `ModelSwitch+p_adapt_VoteOnly`: min USD/1k=`$17.1900` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, AvgTok=`34,323.0`, Risk@80%=`0.03342`)
  - `ModelSwitch_Weighted`: min USD/1k=`$33.9998` (`MS_Weighted_Q38toDS_k4+4_g0.75`, AvgTok=`67,999.6`, Risk@80%=`0.03429`)
  - `PACT_1Pass`: min USD/1k=`$30.9217` (`PACT_1Pass_t0.3_TPCS`, AvgTok=`61,739.1`, Risk@80%=`0.03430`)
  - `PACT_Dual`: min USD/1k=`$39.2865` (`PACT_Dual_t0.6_TPCS`, AvgTok=`78,308.4`, Risk@80%=`0.02886`)
  - `PACT_TriView`: min USD/1k=`$42.3123` (`PACT_TriView_t0.7_TPCS`, AvgTok=`84,315.6`, Risk@80%=`0.03241`)
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: *Infeasible*
- **Risk@80% ≤ `0.040`**:
  - `ASC`: min USD/1k=`$18.3092` (`ASC_p0.85_Hetero`, AvgTok=`36,618.3`, Risk@80%=`0.03941`)
  - `ESC`: min USD/1k=`$19.7572` (`ESC_W2_Hetero`, AvgTok=`39,514.3`, Risk@80%=`0.03941`)
  - `Fixed_Verifier`: min USD/1k=`$22.3291` (`Fixed_Hetero_K4_p_adapt`, AvgTok=`44,551.7`, Risk@80%=`0.03177`)
  - `ModelSwitch+p_adapt_GateVote`: min USD/1k=`$18.6061` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, AvgTok=`37,146.3`, Risk@80%=`0.03570`)
  - `ModelSwitch+p_adapt_VoteOnly`: min USD/1k=`$17.1900` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, AvgTok=`34,323.0`, Risk@80%=`0.03342`)
  - `ModelSwitch_Weighted`: min USD/1k=`$33.9998` (`MS_Weighted_Q38toDS_k4+4_g0.75`, AvgTok=`67,999.6`, Risk@80%=`0.03429`)
  - `PACT_1Pass`: min USD/1k=`$30.9217` (`PACT_1Pass_t0.3_TPCS`, AvgTok=`61,739.1`, Risk@80%=`0.03430`)
  - `PACT_Dual`: min USD/1k=`$26.8151` (`PACT_Dual_t0.3_TPCS`, AvgTok=`53,478.3`, Risk@80%=`0.03665`)
  - `PACT_TriView`: min USD/1k=`$29.4237` (`PACT_TriView_t0.4_TPCS`, AvgTok=`58,675.1`, Risk@80%=`0.03759`)
  - `Ungated_SC`: min USD/1k=`$20.8080` (`Adap_Ungated_SC`, AvgTok=`41,616.0`, Risk@80%=`0.03941`)
  - `Ungated_VerVote`: min USD/1k=`$20.8391` (`B_NoGate_VerVote_p_adapt`, AvgTok=`41,616.0`, Risk@80%=`0.03905`)
- **Risk@80% ≤ `0.050`**:
  - `ASC`: min USD/1k=`$18.3092` (`ASC_p0.85_Hetero`, AvgTok=`36,618.3`, Risk@80%=`0.03941`)
  - `ESC`: min USD/1k=`$19.7572` (`ESC_W2_Hetero`, AvgTok=`39,514.3`, Risk@80%=`0.03941`)
  - `Fixed_Verifier`: min USD/1k=`$22.3291` (`Fixed_Hetero_K4_p_adapt`, AvgTok=`44,551.7`, Risk@80%=`0.03177`)
  - `ModelSwitch+p_adapt_GateVote`: min USD/1k=`$18.6061` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, AvgTok=`37,146.3`, Risk@80%=`0.03570`)
  - `ModelSwitch+p_adapt_VoteOnly`: min USD/1k=`$12.2333` (`MS_Vote_DS2Q38_k2+2_g1.00+p_adapt`, AvgTok=`24,409.8`, Risk@80%=`0.04285`)
  - `ModelSwitch_Weighted`: min USD/1k=`$18.0344` (`MS_Weighted_DS2Q38_k2+4_g1.00`, AvgTok=`36,068.8`, Risk@80%=`0.04878`)
  - `PACT_1Pass`: min USD/1k=`$30.9217` (`PACT_1Pass_t0.3_TPCS`, AvgTok=`61,739.1`, Risk@80%=`0.03430`)
  - `PACT_Dual`: min USD/1k=`$26.8151` (`PACT_Dual_t0.3_TPCS`, AvgTok=`53,478.3`, Risk@80%=`0.03665`)
  - `PACT_TriView`: min USD/1k=`$26.3825` (`PACT_TriView_t0.3_TPCS`, AvgTok=`52,617.3`, Risk@80%=`0.04032`)
  - `Ungated_SC`: min USD/1k=`$20.8080` (`Adap_Ungated_SC`, AvgTok=`41,616.0`, Risk@80%=`0.03941`)
  - `Ungated_VerVote`: min USD/1k=`$20.8391` (`B_NoGate_VerVote_p_adapt`, AvgTok=`41,616.0`, Risk@80%=`0.03905`)

#### C. Cost-at-Matched-Risk@80% 按端到端并行关键路径延迟（s/query）
- **Risk@80% ≤ `0.030`**:
  - `ASC`: min E2E_Lat=`502.367s` (`ASC_p0.95_Hetero`, Risk@80%=`0.02672`)
  - `ESC`: min E2E_Lat=`266.714s` (`ESC_W4_Hetero`, Risk@80%=`0.02672`)
  - `Fixed_Verifier`: min E2E_Lat=`216.768s` (`Fixed_Hetero_K8_Dual`, Risk@80%=`0.02532`)
  - `ModelSwitch+p_adapt_GateVote`: min E2E_Lat=`238.756s` (`MS_Gate_Q38toDS_k2+4_gt0.7+p_adapt`, Risk@80%=`0.02873`)
  - `ModelSwitch+p_adapt_VoteOnly`: min E2E_Lat=`234.273s` (`MS_Vote_Q38toDS_k4+4_g1.00+p_adapt`, Risk@80%=`0.02532`)
  - `ModelSwitch_Weighted`: *Infeasible*
  - `PACT_1Pass`: *Infeasible*
  - `PACT_Dual`: min E2E_Lat=`453.730s` (`PACT_Dual_t0.6_TPCS`, Risk@80%=`0.02886`)
  - `PACT_TriView`: *Infeasible*
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: *Infeasible*
- **Risk@80% ≤ `0.035`**:
  - `ASC`: min E2E_Lat=`379.390s` (`ASC_p0.90_Hetero`, Risk@80%=`0.03216`)
  - `ESC`: min E2E_Lat=`266.714s` (`ESC_W4_Hetero`, Risk@80%=`0.02672`)
  - `Fixed_Verifier`: min E2E_Lat=`186.630s` (`Fixed_Hetero_K4_p_adapt`, Risk@80%=`0.03177`)
  - `ModelSwitch+p_adapt_GateVote`: min E2E_Lat=`210.744s` (`MS_Gate_Q38toDS_k2+4_gt0.3+p_adapt`, Risk@80%=`0.03462`)
  - `ModelSwitch+p_adapt_VoteOnly`: min E2E_Lat=`196.227s` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, Risk@80%=`0.03342`)
  - `ModelSwitch_Weighted`: min E2E_Lat=`225.345s` (`MS_Weighted_Q38toDS_k4+4_g0.75`, Risk@80%=`0.03429`)
  - `PACT_1Pass`: min E2E_Lat=`376.585s` (`PACT_1Pass_t0.3_TPCS`, Risk@80%=`0.03430`)
  - `PACT_Dual`: min E2E_Lat=`453.730s` (`PACT_Dual_t0.6_TPCS`, Risk@80%=`0.02886`)
  - `PACT_TriView`: min E2E_Lat=`479.659s` (`PACT_TriView_t0.7_TPCS`, Risk@80%=`0.03241`)
  - `Ungated_SC`: *Infeasible*
  - `Ungated_VerVote`: *Infeasible*
- **Risk@80% ≤ `0.040`**:
  - `ASC`: min E2E_Lat=`284.491s` (`ASC_p0.85_Hetero`, Risk@80%=`0.03941`)
  - `ESC`: min E2E_Lat=`266.714s` (`ESC_W4_Hetero`, Risk@80%=`0.02672`)
  - `Fixed_Verifier`: min E2E_Lat=`186.630s` (`Fixed_Hetero_K4_p_adapt`, Risk@80%=`0.03177`)
  - `ModelSwitch+p_adapt_GateVote`: min E2E_Lat=`207.903s` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, Risk@80%=`0.03570`)
  - `ModelSwitch+p_adapt_VoteOnly`: min E2E_Lat=`196.227s` (`MS_Vote_Q38toDS_k2+2_g1.00+p_adapt`, Risk@80%=`0.03342`)
  - `ModelSwitch_Weighted`: min E2E_Lat=`225.345s` (`MS_Weighted_Q38toDS_k4+4_g0.75`, Risk@80%=`0.03429`)
  - `PACT_1Pass`: min E2E_Lat=`376.585s` (`PACT_1Pass_t0.3_TPCS`, Risk@80%=`0.03430`)
  - `PACT_Dual`: min E2E_Lat=`329.863s` (`PACT_Dual_t0.3_TPCS`, Risk@80%=`0.03665`)
  - `PACT_TriView`: min E2E_Lat=`355.370s` (`PACT_TriView_t0.4_TPCS`, Risk@80%=`0.03759`)
  - `Ungated_SC`: min E2E_Lat=`260.570s` (`Adap_Ungated_SC`, Risk@80%=`0.03941`)
  - `Ungated_VerVote`: min E2E_Lat=`260.891s` (`B_NoGate_VerVote_p_adapt`, Risk@80%=`0.03905`)
- **Risk@80% ≤ `0.050`**:
  - `ASC`: min E2E_Lat=`284.491s` (`ASC_p0.85_Hetero`, Risk@80%=`0.03941`)
  - `ESC`: min E2E_Lat=`266.714s` (`ESC_W4_Hetero`, Risk@80%=`0.02672`)
  - `Fixed_Verifier`: min E2E_Lat=`186.630s` (`Fixed_Hetero_K4_p_adapt`, Risk@80%=`0.03177`)
  - `ModelSwitch+p_adapt_GateVote`: min E2E_Lat=`207.903s` (`MS_Gate_Q38toDS_k2+2_gt0.3+p_adapt`, Risk@80%=`0.03570`)
  - `ModelSwitch+p_adapt_VoteOnly`: min E2E_Lat=`117.718s` (`MS_Vote_DS2Q38_k2+2_g1.00+p_adapt`, Risk@80%=`0.04285`)
  - `ModelSwitch_Weighted`: min E2E_Lat=`124.423s` (`MS_Weighted_DS2Q38_k4+4_g0.75`, Risk@80%=`0.04023`)
  - `PACT_1Pass`: min E2E_Lat=`376.585s` (`PACT_1Pass_t0.3_TPCS`, Risk@80%=`0.03430`)
  - `PACT_Dual`: min E2E_Lat=`329.863s` (`PACT_Dual_t0.3_TPCS`, Risk@80%=`0.03665`)
  - `PACT_TriView`: min E2E_Lat=`326.159s` (`PACT_TriView_t0.3_TPCS`, Risk@80%=`0.04032`)
  - `Ungated_SC`: min E2E_Lat=`260.570s` (`Adap_Ungated_SC`, Risk@80%=`0.03941`)
  - `Ungated_VerVote`: min E2E_Lat=`260.891s` (`B_NoGate_VerVote_p_adapt`, Risk@80%=`0.03905`)

#### D. 代表性策略端到端开销与延迟分解（含验证器前向 & GPU 折算成本）
| 策略 | AvgTok | Acc | AURC | Risk@80% | GenPar(s) | VerScored | VerGPU(ms) | E2E_Par(s) | VerLat% | GenUSD/1k | VerUSD/1k | E2E_USD/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `PACT_1Pass_t0.3_TPCS` | 61,739.1 | 0.9190 | 0.02946 | 0.03430 | 376.05 | 3.82 | 536.5 | 376.58 | 0.14% | $30.87 | $0.0522 | $30.92 |
| `PACT_1Pass_t0.5_TPCS` | 80,964.6 | 0.9199 | 0.02828 | 0.03241 | 463.17 | 5.83 | 819.1 | 463.99 | 0.18% | $40.48 | $0.0796 | $40.56 |
| `B_NoGate_VerVote_p_adapt` | 41,616.0 | 0.9186 | 0.03221 | 0.03905 | 260.57 | 2.28 | 320.4 | 260.89 | 0.12% | $20.81 | $0.0311 | $20.84 |
| `PACT_Dual_t0.5_TPCS` | 68,850.3 | 0.9106 | 0.02454 | 0.03551 | 404.45 | 4.45 | 1085.7 | 405.54 | 0.27% | $34.43 | $0.1055 | $34.53 |
| `PACT_TriView_t0.5_TPCS` | 66,696.1 | 0.9106 | 0.02792 | 0.03918 | 393.03 | 4.27 | 1042.5 | 394.07 | 0.26% | $33.35 | $0.1014 | $33.45 |
| `Fixed_Hetero_K4_p_adapt` | 44,551.7 | 0.9154 | 0.03374 | 0.03177 | 186.08 | 3.89 | 547.3 | 186.63 | 0.29% | $22.28 | $0.0532 | $22.33 |
| `Fixed_Hetero_K8_p_adapt` | 89,090.2 | 0.9192 | 0.04148 | 0.03165 | 214.87 | 7.79 | 1094.8 | 215.96 | 0.51% | $44.55 | $0.1064 | $44.65 |
| `Fixed_Hetero_K8_Tri` | 89,090.2 | 0.9091 | 0.02379 | 0.03165 | 214.87 | 7.79 | 1900.5 | 216.77 | 0.88% | $44.55 | $0.1848 | $44.73 |
| `MS_Weighted_DS2Q38_k2+4_g1.00` | 36,068.8 | 0.9163 | 0.04998 | 0.04878 | 125.43 | 0.00 | 0.0 | 125.43 | 0.00% | $18.03 | $0.0000 | $18.03 |
| `MS_Weighted_Q38toDS_k2+4_g1.00` | 36,815.6 | 0.9167 | 0.05493 | 0.05396 | 197.05 | 0.00 | 0.0 | 197.05 | 0.00% | $18.41 | $0.0000 | $18.41 |
| `MS_Vote_Q38toDS_k2+4_g1.00+p_adapt` | 36,815.6 | 0.9160 | 0.02527 | 0.03297 | 197.05 | 2.17 | 305.7 | 197.35 | 0.15% | $18.41 | $0.0297 | $18.44 |
| `MS_Gate_Q38toDS_k2+4_gt0.5+p_adapt` | 50,683.9 | 0.9164 | 0.02403 | 0.03152 | 228.78 | 4.00 | 561.6 | 229.34 | 0.24% | $25.34 | $0.0546 | $25.40 |
| `ESC_W2_Hetero` | 39,514.3 | 0.9173 | 0.04126 | 0.03941 | 281.01 | 0.00 | 0.0 | 281.01 | 0.00% | $19.76 | $0.0000 | $19.76 |
| `ASC_p0.90_Hetero` | 48,063.5 | 0.9169 | 0.03464 | 0.03216 | 379.39 | 0.00 | 0.0 | 379.39 | 0.00% | $24.03 | $0.0000 | $24.03 |
| `Adap_Ungated_SC` | 41,616.0 | 0.9168 | 0.04125 | 0.03941 | 260.57 | 0.00 | 0.0 | 260.57 | 0.00% | $20.81 | $0.0000 | $20.81 |

---

## Module 3 (WP-13)：唯一默认主方法 `PACT-1Pass` 全景锁定汇总

| 数据集 | 方案 | Avg Tok | Acc | AURC | E-AURC | Risk@80% | FC-ESR |
|---|---|---:|---:|---:|---:|---:|---:|
| `Hard-201` | `PACT_1Pass_TPCS` | 79,194.2 | 0.8549 | 0.06183 | 0.05039 | 0.05907 | 0.0365 |
| `Hard-201` | `PACT_1Pass_Kvalid` | 79,194.2 | 0.8549 | 0.06170 | 0.05026 | 0.05907 | 0.0365 |
| `Hard-201` | `PACT_Dual_TPCS` | 69,122.5 | 0.8578 | 0.05253 | 0.04153 | 0.07205 | 0.0715 |
| `Hard-201` | `PACT_TriView_TPCS` | 71,430.2 | 0.8596 | 0.05425 | 0.04354 | 0.06789 | 0.0617 |
| `BeyondAIME-100` | `PACT_1Pass_TPCS` | 68,428.8 | 0.8561 | 0.04069 | 0.02906 | 0.05887 | 0.0762 |
| `BeyondAIME-100` | `PACT_1Pass_Kvalid` | 68,428.8 | 0.8561 | 0.04047 | 0.02885 | 0.05700 | 0.0762 |
| `BeyondAIME-100` | `PACT_Dual_TPCS` | 64,476.8 | 0.8531 | 0.04484 | 0.03271 | 0.07875 | 0.0866 |
| `BeyondAIME-100` | `PACT_TriView_TPCS` | 66,742.1 | 0.8566 | 0.04447 | 0.03293 | 0.06987 | 0.0797 |
| `frozen200` | `PACT_1Pass_TPCS` | 41,634.4 | 0.9472 | 0.00610 | 0.00455 | 0.01081 | 0.0153 |
| `frozen200` | `PACT_1Pass_Kvalid` | 41,634.4 | 0.9472 | 0.00573 | 0.00418 | 0.01025 | 0.0153 |
| `frozen200` | `PACT_Dual_TPCS` | 41,166.1 | 0.9522 | 0.00528 | 0.00400 | 0.00931 | 0.0169 |
| `frozen200` | `PACT_TriView_TPCS` | 41,580.6 | 0.9422 | 0.00522 | 0.00337 | 0.00494 | 0.0169 |
| `DS_GLM_frozen200` | `PACT_1Pass_TPCS` | 32,351.9 | 0.9341 | 0.00480 | 0.00241 | 0.00031 | 0.0064 |
| `DS_GLM_frozen200` | `PACT_1Pass_Kvalid` | 32,351.9 | 0.9341 | 0.00378 | 0.00140 | 0.00006 | 0.0064 |
| `DS_GLM_frozen200` | `PACT_Dual_TPCS` | 32,351.1 | 0.9390 | 0.00521 | 0.00316 | 0.00550 | 0.0066 |
| `DS_GLM_frozen200` | `PACT_TriView_TPCS` | 32,389.5 | 0.9341 | 0.00589 | 0.00350 | 0.00600 | 0.0066 |
| `fresh2025` | `PACT_1Pass_TPCS` | 39,235.6 | 0.9833 | 0.00039 | 0.00011 | 0.00000 | 0.0028 |
| `fresh2025` | `PACT_1Pass_Kvalid` | 39,235.6 | 0.9833 | 0.00031 | 0.00003 | 0.00000 | 0.0028 |
| `fresh2025` | `PACT_Dual_TPCS` | 42,020.1 | 0.9833 | 0.00126 | 0.00098 | 0.00271 | 0.0028 |
| `fresh2025` | `PACT_TriView_TPCS` | 42,820.6 | 0.9833 | 0.00120 | 0.00092 | 0.00271 | 0.0028 |
| `GPQA-Diamond` | `PACT_1Pass_TPCS` | 80,964.6 | 0.9199 | 0.02828 | 0.02479 | 0.03241 | 0.0078 |
| `GPQA-Diamond` | `PACT_1Pass_Kvalid` | 80,964.6 | 0.9199 | 0.03002 | 0.02653 | 0.03873 | 0.0078 |
| `GPQA-Diamond` | `PACT_Dual_TPCS` | 68,850.3 | 0.9106 | 0.02454 | 0.02019 | 0.03551 | 0.0248 |
| `GPQA-Diamond` | `PACT_TriView_TPCS` | 66,696.1 | 0.9106 | 0.02792 | 0.02357 | 0.03918 | 0.0266 |
| `Llama_frozen200` | `PACT_1Pass_TPCS` | 47,125.6 | 0.9422 | 0.00429 | 0.00244 | 0.00344 | 0.0095 |
| `Llama_frozen200` | `PACT_1Pass_Kvalid` | 47,125.6 | 0.9422 | 0.00414 | 0.00229 | 0.00328 | 0.0095 |
| `Llama_frozen200` | `PACT_Dual_TPCS` | 48,302.1 | 0.9421 | 0.00595 | 0.00410 | 0.00719 | 0.0139 |
| `Llama_frozen200` | `PACT_TriView_TPCS` | 48,174.4 | 0.9422 | 0.00548 | 0.00363 | 0.00575 | 0.0137 |

### Global Platt vs Tier-Conditioned Platt（`Hard-201` 拟合 → `frozen200`）

| 方案 | 校准模式 | AURC | E-AURC | Risk@80% | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|
| `PACT_1Pass_TPCS` | `raw` | 0.00610 | 0.00455 | 0.01081 | 0.06511 | 0.04119 |
| `PACT_1Pass_TPCS` | `global_platt` | 0.00610 | 0.00455 | 0.01081 | 0.03063 | 0.03338 |
| `PACT_1Pass_TPCS` | `tier_conditioned_platt` | 0.00618 | 0.00463 | 0.01069 | 0.04739 | 0.03392 |
| `PACT_Dual_TPCS` | `raw` | 0.00528 | 0.00400 | 0.00931 | 0.07915 | 0.04258 |
| `PACT_Dual_TPCS` | `global_platt` | 0.00528 | 0.00400 | 0.00931 | 0.03462 | 0.03106 |
| `PACT_Dual_TPCS` | `tier_conditioned_platt` | 0.00533 | 0.00405 | 0.00900 | 0.03485 | 0.03069 |
| `PACT_TriView_TPCS` | `raw` | 0.00522 | 0.00337 | 0.00494 | 0.15690 | 0.06000 |
| `PACT_TriView_TPCS` | `global_platt` | 0.00522 | 0.00337 | 0.00494 | 0.03859 | 0.03551 |
| `PACT_TriView_TPCS` | `tier_conditioned_platt` | 0.00524 | 0.00339 | 0.00481 | 0.03346 | 0.03603 |