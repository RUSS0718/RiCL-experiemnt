# P0.3 数学判分双盲审仲裁规则草案与签核清单

- **状态**：`PENDING_HUMAN_SIGNOFF`（**锁版前零策略差窥视**）
- **核心校验码**：`math_equivalence.py` SHA-256 = `b2cc191c73dd`

## 1. 待双人独立盲审范围（去重去标识版）

- 盲审包规模：**`39`** 独立题 / **`62`** 独立候选答案条（合并自 `117` 条原始候选观测；零 `problem_id`、零模型来源、零自动判分泄漏）。
- Pilot-300 `NEEDS_AUDIT` 轨迹：**`92`** 条（覆盖 **`25`** 题）
- Pilot-300 获胜簇含 `NEEDS_AUDIT`：`Full_PACT_H8` **`6`** 个 / `Fixed_K6_H6` **`6`** 个（去臂化并集 **`6`** 个）
- 跨层漏交案例：**`15`** 题（修订 T9 同构 **`9`** 题 + Pilot-300 **`6`** 题）
- 簇内正误冲突簇（禁止 OR 合并）：`{}`

## 2. 建议显式仲裁规则（供双人独立复核签核）

1. **千位逗号整数与约等于尾缀**：仅当逗号位于合法千分位分组（如 `\frac{43,046,721}{43,046,722}` 对 `3^{16}/(3^{16}+1)`）且非空格分隔多解列表时允许解析；末尾附带 `\approx ...` 仅当精确主体等价且近似值在四舍五入容差内时由人工或白名单裁定，否则保持 `NEEDS_AUDIT`。
2. **单位与计数词**：参考键与答案仅在标量后附带同义/隐含单位（如参考 `150 \text{ mL}` 对 `150`、参考 `\frac{149}{12}` 对 `\frac{149}{12}\text{ rolls}`）且题面已明确指定该单位时，规则需显式列清单位等价白名单；单位不一致（如 `\text{m}^2` vs `\text{cm}^2`）严禁判对。
3. **角度模式**：主判分锁 `angle_mode='strict'`（仅显式 `deg`/`^\circ` 互转，裸数字 `'90'` 不等价 `'\pi/2'`）；`permissive_bare_deg` 仅作敏感性对照。
4. **多解、集合与区间表示**：集合/无序并集与有序元组严格区分；区间/集合记法（如 `k\in\{-9/4, 9/4\}`）需确认与参考键数学对象完全同型。
5. **坏键与无图题**：发现参考键错误或缺失必需插图时记录入问题级 `AUDIT_OVERRIDES` / `EXCLUDED_BAD_KEY`，禁止针对单一策略选择性修正。
6. **禁止静默 OR 合并**：在线聚类严禁读取 `correct`；离线判分以实际提交规范答案为准，混合正误簇全部进入人工仲裁。

## 3. Pilot-300 单臂未决项上下界（保留分母 N=300，不提前计算新配对策略差）

| 冻结工作点 | 口径 | 接受数 (`N=300`) | 正确数 | 错数 | `C100` | 已答风险 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Full_PACT_H8_idx18` | `frozen_conservative_lower` | 262 | 252 | 10 | `84.00` | `3.82%` |
| `Full_PACT_H8_idx18` | `pending_optimistic_upper` | 262 | 258 | 4 | `86.00` | `1.53%` |
| `Fixed_K6_ExactStop_H6_idx16` | `frozen_conservative_lower` | 266 | 257 | 9 | `85.67` | `3.38%` |
| `Fixed_K6_ExactStop_H6_idx16` | `pending_optimistic_upper` | 266 | 263 | 3 | `87.67` | `1.13%` |

## 4. 人工签核栏

- **交互式本地盲审网页工作台（推荐，支持渲染数学公式、点击判定与一键导出 CSV/JSON）**：[`blind_review_tool.html`](blind_review_tool.html)
- **IDE Markdown 复核手册（含 39 题题面与 62 个候选表格）**：[`BLIND_REVIEW_WORKBOOK.md`](BLIND_REVIEW_WORKBOOK.md)
- **盲审 JSONL 包**：[`blind_review_pack.jsonl`](blind_review_pack.jsonl)（严格 9 字段 + 2 字段候选白名单）
- **独立评审 CSV 工作表**：[`blind_review_worksheet.csv`](blind_review_worksheet.csv)（62 条逐候选人工填写栏）
- **隔离私密对照表（签核前禁拆）**：`blind_review_private_mapping.json`
- **复核人 A**：`[待签核]` · **复核人 B**：`[待签核]` · **锁定决议**：`[待签核]`
