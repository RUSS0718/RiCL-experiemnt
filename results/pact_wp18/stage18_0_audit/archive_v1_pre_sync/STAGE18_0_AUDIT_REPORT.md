# WP-18 §18.0 统一判分差异、前置不变性与计费审计报告

- **UTC 时间**：`2026-12-14T15:37:05.967302+00:00` · **Git HEAD**：`110ca3eda8f23fea5e52c311f9ead40e226a1394`
- **核心哈希（SHA-256）**：`math_equivalence.py` = `dbf9e7fdfda4`｜旧审计 JSON = `014c427f9d37`｜`wp18_core.py` = `bbfcab7ef257`｜`wp16_evaluators.py` = `04909946527c`
- **逐题差异明细**：[`grading_version_diff_table.jsonl`](grading_version_diff_table.jsonl)（共 **`170`** 道任一版本间发生状态/簇/支持度/标签变化题）
- **只读与零违例状态**：`track2-frozen200`、`pact_wp17`、`pact_wp17_grading_audit` 与 `round1` 零修改；全量 `Lemma 1` 逐前缀（`k=1..8`）0 违例；`Exact-Stop` 在 `K4 / K6 / K8` 全检查点 **0 失配**。

## 1. 冻结数学判分与聚类规则（18.0 标准）

- **`units_and_angles`**：angle_mode='strict' converts explicit degree annotations (deg, degree(s), ^\circ) to radians only when compared against explicit angle/pi expressions; bare numbers (e.g. '90' vs '\pi/2') remain unequal (False/None). angle_mode='permissive_bare_deg' is retained strictly as an explicit sensitivity column.
- **`unordered_solution_sets`**：Top-level '{a, b}', comma-separated lists 'a, b', and top-level conjunction lists ('a and b', 'a \text{or} b') are compared bijectively with recursive structural support for tuple elements such as '(1,1), (3,3)'. Unspaced thousands-grouped numerals ('4,002,001') are never split; spaced lists ('153, 370, 371, 407') are never merged into integers.
- **`multi_solution_and_ambiguous_text`**：Ordered tuples '(a, b)' stay order-sensitive and distinct from sets. Named assignments ('a=2, b=-14') match key-by-key. Unparseable prose or mismatched text+math wrappers route conservatively to NEEDS_AUDIT (None), NEVER silent INCORRECT.
- **`bad_reference_keys`**：Audited bad reference keys (Round 1: 0010 -> 5/8, 0021 -> unbounded, 0057 -> 63) are corrected via explicit problem-blinded AUDIT_OVERRIDES; incomplete/missing-diagram items (0039, 0043, 0048, 0052) are excluded from Clean73/SelfContained76.
- **`truncation_rule`**：Traces with is_length_truncated=True or finish_reason in {'length', 'reasoning_capped'} or empty answer or skip_prm=True contribute 0.0 answer support while remaining in denominator K and full token/USD billing.
- **`tie_breaking_rule`**：Strictly causal prefix insertion order (earliest appearance wins exact ties in cluster weight sum), matching compute_tpcs_support.

## 2. 跨版本总体对比（`K4→K8, τ=0.40, m=1, p_adapt`）

| 队列（严格区分重叠边界） | 题数 (有Ref) | `orig` `J` / `G_C100` / `J:F-S,P-F,G-P` | `18.0 Strict` `J` / `G_C100` / `J:F-S,P-F,G-P` | `18.0 Angle-Perm` `J` / `G_C100` | `J` 保留原答案 (`v2_strict`) | K4/K6/K8 `Exact-Stop` 失配 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DevMath-711 (excl. frozen200)** | 711 (711) | `167` / `73.84` / `23,2,0` | `157` / `76.23` / `22,1,0` | `156` / `76.23` | `22/23` | **`0`** |
| **frozen200 (read-only)** | 200 (200) | `18` / `90.5` / `1,0,0` | `18` / `90.5` / `1,0,0` | `18` / `90.5` | `1/1` | **`0`** |
| **Pooled-Math-911 (historical; overlaps DevMath-711)** | 911 (911) | `185` / `77.5` / `24,2,0` | `175` / `79.36` / `23,1,0` | `174` / `79.36` | `23/24` | **`0`** |
| **Round1_Clean73** | 73 (73) | `9` / `83.56` / `2,1,0` | `6` / `90.41` / `2,0,0` | `6` / `90.41` | `2/2` | **`0`** |
| **Round1_SelfContained76** | 76 (76) | `11` / `80.26` / `2,1,0` | `8` / `89.47` / `3,0,0` | `8` / `89.47` | `3/3` | **`0`** |
| **Round1_Dev80_All** | 80 (80) | `12` / `76.25` / `2,1,0` | `9` / `85.0` / `3,0,0` | `9` / `85.0` | `3/3` | **`0`** |

## 3. 旧审计 (`014c427f9d37`) vs 当前 18.0 (`324bda256f60+fix`) 分队列核对

| 队列 | `N` (Ref) | 冤杀 `F→T` / 待审 `NA` / `T→F` | 旧审计 `J` / `G-F>0` | `18.0 Strict` `J` / `P-F` / `G-P` | 簇内正误矛盾 `mixed` | Exact-Stop 失配 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Hard-201` | 201 (201) | `3` / `38` / `0` | `59` / `1` | `59` / `1` / `0` | `0` | **`0`** |
| `frozen200` | 200 (200) | `1` / `33` / `0` | `18` / `0` | `18` / `0` / `0` | `0` | **`0`** |
| `fresh2025` | 60 (60) | `5` / `1` / `0` | `2` / `0` | `2` / `0` / `0` | `0` | **`0`** |
| `BlindDeepMath-100` | 100 (100) | `13` / `165` / `0` | `37` / `0` | `37` / `0` / `0` | `0` | **`0`** |
| `Blind2026-90` | 90 (90) | `6` / `9` / `0` | `17` / `0` | `17` / `0` / `0` | `0` | **`0`** |
| `P1_Blind120` | 120 (120) | `55` / `149` / `0` | `29` / `0` | `28` / `0` / `0` | `0` | **`0`** |
| `B1_New140` | 140 (140) | `58` / `56` / `0` | `15` / `0` | `14` / `0` / `0` | `0` | **`0`** |
| `Math_Omni_Disjoint` | 500 (500) | `63` / `273` / `7` | — | `101` / `0` / `0` | `0` | **`0`** |
| `Homogeneous_Qwen36_35B` | 200 (200) | `31` / `63` / `0` | — | `45` / `0` / `0` | `0` | **`0`** |
| `CrossModel_GLM53_MiniMaxM31` | 200 (200) | `26` / `98` / `0` | — | `34` / `2` / `0` | `0` | **`0`** |

## 4. 关键争议案例与结论变动独立数学复核

### `Hard-201 :: omnimath__test_03219`（`angle_bare_number_vs_radian`）
- **数学证明**：In triangle ABC with IG || AB and beta = 2*arctan(1/3), tan(beta/2)=1/3 => sin(beta)=3/5, cos(beta)=4/5. IG || AB implies r = h_c / 3 = (a sin beta)/3 = 2*Area/(a+b+c), yielding c = (a+b)/2 and alpha = 90 degrees = pi/2 radians.
- **18.0 严格规则**：Under angle_mode='strict', '\frac{\pi}{2}\text{ radians }(=90^\circ)' merges with '\frac{\pi}{2}', while bare '90' remains separate (no implicit bare-number degree unit conversion). Thus K4 has two competing clusters ('90' vs '\pi/2') -> enters J and flips in G.
- **敏感性规则**：Under angle_mode='permissive_bare_deg', bare '90' merges with '\pi/2', collapsing K4 into one unanimous cluster so the problem commits immediately at S and exits J.

### `P1_Blind120 :: omni_70_75__008`（`solution_set_and_conjunction`）
- **数学证明**：Powers-of-2 arithmetic-difference colouring Ramsey bound: for k=1 and k=2 colors, any colouring of Z forces arbitrarily long monochromatic arithmetic progressions whose consecutive differences are powers of 2; for k>=3, valid colourings exist that avoid a 2023-term monochromatic progression, so the exact solution set is {1, 2} ('1 \text{ and } 2').
- **18.0 严格规则**：Previously '1 \text{ and } 2' was not split on top-level '\text{and}', falsely grading 'k=1,2', '\{1,2\}', '1,2' as INCORRECT and '2 (i.e. k in {1,2})' as INCORRECT. Fixed in v2: 'k=1,2', '\{1,2\}', '1,2' -> CORRECT; ambiguous explanatory text -> NEEDS_AUDIT.
- **敏感性规则**：Identical to strict.

### `B1_New140 :: b260_omni_50_55__037`（`tuple_disjunction_equivalence`）
- **数学证明**：m^2 = 1! + ... + n! over positive integers: n=1 -> 1=1^2; n=2 -> 3 (no); n=3 -> 9=3^2; n=4 -> 33 (no); n>=5 -> last digit is 3 (since 5! divides tail => ends in 3 mod 10, impossible for squares). Exact solution set of ordered pairs is {(1,1), (3,3)}.
- **18.0 严格规则**：Previously '(1,1) \text{or} (3,3)' was NOT split on top-level '\text{or}' and unordered collection comparator did not recurse into tuples, creating a spurious cluster split against '(m,n)=(1,1),(3,3)' and '(1,1), (3,3)' and producing a false J and false G-F flip. Fixed in v2: all '(1,1), (3,3)' variants cluster together and grade CORRECT; problem commits at S with 0 false flip.
- **敏感性规则**：Identical to strict.

### `Math_Omni_Disjoint :: Math_Omni_Disjoint__0474`（`legacy_comma_list_stripping_bug`）
- **数学证明**：Reference answer is the 4-element unordered list of 3-digit Armstrong numbers '153, 370, 371, 407'. Traces recorded extracted_answer='153370371407' (a single 12-digit concatenation produced by legacy comma stripping).
- **18.0 严格规则**：Legacy grader stripped list commas and marked '153370371407' == '153, 370, 371, 407' as True (7 traces). Symbolic v2 strictly distinguishes spaced lists from unspaced thousands-grouped numbers and classifies '153370371407' vs '153, 370, 371, 407' as INCORRECT (provably_unequal).
- **敏感性规则**：Identical to strict.

## 5. 统一计费与账单核验摘要

- **Round 1 Dev-80（实测全账单）**：K8 主生成 `$1.85254` + PRM GPU (`86.538s`) `$0.01923` = **`$1.87177`**（重试浪费 `39343` tok，截断 `58` 条，`main_zero_usage = 0`）；Phase 5 (`zero_usage = 6`) 已计费下界 `$0.25216` vs 补计上界 `$0.26256`（最大差额 `+$0.01039`）。
- **WP-16/17 历史数学队列字段完整性**：`frozen200 / fresh2025 / BlindDeepMath-100 / Blind2026-90 / P1_Blind120 / B1_New140` 具备完整 `prompt_tokens / output_tokens / total_tokens / latency_s`（缺 PRM 毫秒与 `telemetry` 重试字段），`Hard-201` 仅含 `total_tokens`；历史队列预算对照默认以同批题 `K8 total_tokens` 为分母，Round 1 与新采集全程按冻结总成本 USD 核算。

## 6. 一键离线复现命令

```powershell
Set-Location D:\project\RiCL-woDAG-v2
.\.venv\Scripts\python.exe -B scripts\run_wp18_18_0_grading_audit.py
```
