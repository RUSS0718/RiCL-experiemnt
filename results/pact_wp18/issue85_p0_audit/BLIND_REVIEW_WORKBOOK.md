# P0.3 数学判分双盲审逐题复核手册

- **盲审规模**：**`39`** 道独立题目 / **`62`** 个候选答案条目（确定性随机编号 `BRV_0001`–`BRV_0039`）
- **零泄漏约束**：仅由公开盲审字段生成，不含题目原始来源、模型名称或任何机器预先判定。
- **推荐联动工具**：浏览器直接打开 [`blind_review_tool.html`](blind_review_tool.html) 可点选按钮并导出标准 CSV / JSON；也可直接在本文件各题表格内填写复核判定。

## 一、判定代号与仲裁规则速查

- **判定代号**：`C` = `CORRECT`（数学等价/可接受） · `W` = `INCORRECT`（数学不等价/错解/拒绝回答） · `X` = `BAD_KEY_OR_UNSOLVABLE`（参考键疑似错误或题面缺少插图/无法求解）

| 规则编号 | 适用场景 | 仲裁原则 |
| :---: | :--- | :--- |
| `R1` | 千位逗号整数与 `\approx` 尾缀 | 合法千位逗号允许解析；带 `\approx` 仅当精确主体与参考键等价且近似值在四舍五入容差内可裁定 |
| `R2` | 单位与计数词 | 题面已明确指定单位且语义一致时仅允许同义/隐含单位省略或补充；量纲/换算不一致判 `W` |
| `R3` | 角度严格模式 | `angle_mode='strict'`，仅显式 `deg`/`^\circ` 互转；裸数字角度与弧度不等价 |
| `R4` | 多解、集合与区间表示 | 无序集合与有序元组严格区分；数学对象与区间边界须与参考键完全同型 |
| `R5` | 坏键或缺失插图/不可解 | 题面缺少必要图表或参考键有误时标 `X` 并在备注写明原因，做题级统一处置 |
| `R6` | 规范答案直判 | 仅对照当前题面与参考答案独立判断候选文本，不臆测上下文或模型身份 |

---

## 二、逐题盲审区

### BRV_0001（1 候选）

**题面：**

Each of four doors is randomly either open or closed. What is the probability that exactly two of the four doors are open?

- **参考答案（渲染预览）**：$rac{3}{8}$
- **参考答案（原始 LaTeX）**：`rac{3}{8}`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $\frac{3}{8}$ | `\frac{3}{8}` | | | |

### BRV_0002（1 候选）

**题面：**

In a town of $n$ people, a governing council is elected as follows: each person casts one vote for some person in the town, and anyone that receives at least five votes is elected to council. Let $c(n)$ denote the average number of people elected to council if everyone votes randomly. Find \lim _{n \rightarrow \infty} c(n) / n.

- **参考答案（渲染预览）**：$1-65 / 24 e$
- **参考答案（原始 LaTeX）**：`1-65 / 24 e`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $1-\frac{65}{24e} \approx 0.00365985$ | `1-\frac{65}{24e} ↵ \approx 0.00365985` | | | |

### BRV_0003（1 候选）

**题面：**

Rachel has two indistinguishable tokens, and places them on the first and second square of a $1 \times 6$ grid of squares. She can move the pieces in two ways: If a token has a free square in front of it, then she can move this token one square to the right. If the square immediately to the right of a token is occupied by the other token, then she can 'leapfrog' the first token; she moves the first token two squares to the right, over the other token, so that it is on the square immediately to the right of the other token. If a token reaches the 6th square, then it cannot move forward any more, and Rachel must move the other one until it reaches the 5th square. How many different sequences of moves for the tokens can Rachel make so that the two tokens end up on the 5th square and the 6th square?

- **参考答案（渲染预览）**：$42$
- **参考答案（原始 LaTeX）**：`42`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $42$ | `42` | | | |

### BRV_0004（1 候选）

**题面：**

Natalie and Harpreet are the same height. Jiayin's height is 161 cm. The average (mean) of the heights of Natalie, Harpreet and Jiayin is 171 cm. What is Natalie's height?

- **参考答案（渲染预览）**：$176 \text{ cm}$
- **参考答案（原始 LaTeX）**：`176 \text{ cm}`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $176$ | `176` | | | |

### BRV_0005（1 候选）

**题面：**

Find the maximal value of
\[S = \sqrt[3]{\frac{a}{b+7}} + \sqrt[3]{\frac{b}{c+7}} + \sqrt[3]{\frac{c}{d+7}} + \sqrt[3]{\frac{d}{a+7}},\]
where $a$, $b$, $c$, $d$ are nonnegative real numbers which satisfy $a+b+c+d = 100$.

[i]

- **参考答案（渲染预览）**：${\frac{8}{\sqrt[3]{7}}}$
- **参考答案（原始 LaTeX）**：`{\frac{8}{\sqrt[3]{7}}}`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $\frac{8}{\sqrt[3]7}$ | `\frac{8}{\sqrt[3]7}` | | | |

### BRV_0006（4 候选）

**题面：**

What is the value of \( z \) in the carpet installation cost chart?

- **参考答案（渲染预览）**：$1261.40$
- **参考答案（原始 LaTeX）**：`1261.40`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $\text{Insufficient information; the chart is required.}$ | `\text{Insufficient information; the chart is required.}` | | | |
| `CAND_002` | \text{\(z\) cannot be determined without the chart} | `\text{\(z\) cannot be determined without the chart}` | | | |
| `CAND_003` | $\text{Insufficient information without the chart}$ | `\text{Insufficient information without the chart}` | | | |
| `CAND_004` | \text{\(z\) cannot be determined from the information provided.} | `\text{\(z\) cannot be determined from the information provided.}` | | | |

### BRV_0007（2 候选）

**题面：**

Four congruent rectangles and a square are assembled without overlapping to form a large square. Each of the rectangles has a perimeter of 40 cm. What is the total area of the large square?

- **参考答案（渲染预览）**：$400 \mathrm{~cm}^{2}$
- **参考答案（原始 LaTeX）**：`400 \mathrm{~cm}^{2}`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $400\text{ cm}^2$ | `400\text{ cm}^2` | | | |
| `CAND_002` | $400 \text{ cm}^2$ | `400 \text{ cm}^2` | | | |

### BRV_0008（1 候选）

**题面：**

What is the total surface area, in square inches, of a cube with a volume of $1$ cubic foot?

- **参考答案（渲染预览）**：$864 \mbox{ inches}^2$
- **参考答案（原始 LaTeX）**：`864 \mbox{ inches}^2`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $864$ | `864` | | | |

### BRV_0009（2 候选）

**题面：**

How many times does the letter "e" occur in all problem statements in this year's HMMT February competition?

- **参考答案（渲染预览）**：$1661$
- **参考答案（原始 LaTeX）**：`1661`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $\text{Cannot be determined from the information given}$ | `\text{Cannot be determined from the information given}` | | | |
| `CAND_002` | $\text{Not determinable from the given information}$ | `\text{Not determinable from the given information}` | | | |

### BRV_0010（5 候选）

**题面：**

Yannick is playing a game with 100 rounds, starting with 1 coin. During each round, there is a $n \%$ chance that he gains an extra coin, where $n$ is the number of coins he has at the beginning of the round. What is the expected number of coins he will have at the end of the game?

- **参考答案（渲染预览）**：$1.01^{100}$
- **参考答案（原始 LaTeX）**：`1.01^{100}`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $(1.01)^{100} \approx 2.7048 \text{ coins}$ | `(1.01)^{100} \approx 2.7048 \text{ coins}` | | | |
| `CAND_002` | $(\frac{101}{100})^{100} \approx 2.7048$ | `(\frac{101}{100})^{100} \approx 2.7048` | | | |
| `CAND_003` | $(\frac{101}{100})^{100} \approx 2.70$ | `(\frac{101}{100})^{100} \approx 2.70` | | | |
| `CAND_004` | $(1.01)^{100} \approx 2.7048$ | `(1.01)^{100} \approx 2.7048` | | | |
| `CAND_005` | $1.01^{100} \approx 2.70$ | `1.01^{100} \approx 2.70` | | | |

### BRV_0011（1 候选）

**题面：**

The square $A R M L$ is contained in the $x y$-plane with $A=(0,0)$ and $M=(1,1)$. Compute the length of the shortest path from the point $(2 / 7,3 / 7)$ to itself that touches three of the four sides of square $A R M L$.

- **参考答案（渲染预览）**：$\frac{2}{7} \sqrt{53}$
- **参考答案（原始 LaTeX）**：`$\frac{2}{7} \sqrt{53}$`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $\frac{2\sqrt{53}}7$ | `\frac{2\sqrt{53}}7` | | | |

### BRV_0012（1 候选）

**题面：**

Betty has a $3 \times 4$ grid of dots. She colors each dot either red or maroon. Compute the number of ways Betty can color the grid such that there is no rectangle whose sides are parallel to the grid lines and whose vertices all have the same color.

- **参考答案（渲染预览）**：$408$
- **参考答案（原始 LaTeX）**：`408`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $408$ | `408` | | | |

### BRV_0013（1 候选）

**题面：**

A sequence consists of the digits $122333444455555 \ldots$ such that each positive integer $n$ is repeated $n$ times, in increasing order. Find the sum of the 4501st and 4052nd digits of this sequence.

- **参考答案（渲染预览）**：$13$
- **参考答案（原始 LaTeX）**：`13`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $13$ | `13` | | | |

### BRV_0014（2 候选）

**题面：**

In the star shown, the sum of the four integers along each straight line is to be the same. Five numbers have been entered. The five missing numbers are 19, 21, 23, 25, and 27. Which number is represented by \( q \)?

- **参考答案（渲染预览）**：$27$
- **参考答案（原始 LaTeX）**：`27`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $\text{Insufficient information—the star diagram is required.}$ | `\text{Insufficient information—the star diagram is required.}` | | | |
| `CAND_002` | $\text{The star diagram is required to determine }q$ | `\text{The star diagram is required to determine }q` | | | |

### BRV_0015（1 候选）

**题面：**

Luca mixes 50 mL of milk for every 250 mL of flour to make pizza dough. How much milk does he mix with 750 mL of flour?

- **参考答案（渲染预览）**：$150 \text{ mL}$
- **参考答案（原始 LaTeX）**：`150 \text{ mL}`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $150$ | `150` | | | |

### BRV_0016（1 候选）

**题面：**

Mark has a cursed six-sided die that never rolls the same number twice in a row, and all other outcomes are equally likely. Compute the expected number of rolls it takes for Mark to roll every number at least once.

- **参考答案（渲染预览）**：$\frac{149}{12}$
- **参考答案（原始 LaTeX）**：`\frac{149}{12}`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $\frac{149}{12}\text{ rolls}$ | `\frac{149}{12}\text{ rolls}` | | | |

### BRV_0017（1 候选）

**题面：**

Jing purchased eight identical items. If the total cost was $\$ 26$, what is the cost per item, in dollars?

- **参考答案（渲染预览）**：$\frac{26}{8}$
- **参考答案（原始 LaTeX）**：`\frac{26}{8}`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | \$3.25 | `\$3.25` | | | |

### BRV_0018（1 候选）

**题面：**

Consider a $2 \times n$ grid of points and a path consisting of $2 n-1$ straight line segments connecting all these $2 n$ points, starting from the bottom left corner and ending at the upper right corner. Such a path is called efficient if each point is only passed through once and no two line segments intersect. How many efficient paths are there when $n=2016$ ?

- **参考答案（渲染预览）**：$\binom{4030}{2015}$
- **参考答案（原始 LaTeX）**：`\binom{4030}{2015}`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $2^{2015}$ | `2^{2015}` | | | |

### BRV_0019（3 候选）

**题面：**

After the Guts round ends, HMMT organizers will collect all answers submitted to all 66 questions (including this one) during the individual rounds and the guts round. Estimate $N$, the smallest positive integer that no one will have submitted at any point during the tournament. An estimate of $E$ will receive $\max (0,24-4|E-N|)$ points.

- **参考答案（渲染预览）**：$139$
- **参考答案（原始 LaTeX）**：`139`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | \text{\(N\) cannot be determined from the given information; it requires the tournament submissions.} | `\text{\(N\) cannot be determined from the given information; it requires the tournament submissions.}` | | | |
| `CAND_002` | \text{\(N\) cannot be determined from the information given; it must be found from the submitted answers.} | `\text{\(N\) cannot be determined from the information given; it must be found from the submitted answers.}` | | | |
| `CAND_003` | \text{\(N\) is data-dependent; the best possible submission is }E=N\pm1,\text{ giving }20\text{ points.} | `\text{\(N\) is data-dependent; the best possible submission is }E=N\pm1,\text{ giving }20\text{ points.}` | | | |

### BRV_0020（2 候选）

**题面：**

For positive integers $a$ and $b$ such that $a$ is coprime to $b$, define $\operatorname{ord}_{b}(a)$ as the least positive integer $k$ such that $b \mid a^{k}-1$, and define $\varphi(a)$ to be the number of positive integers less than or equal to $a$ which are coprime to $a$. Find the least positive integer $n$ such that $$\operatorname{ord}_{n}(m)<\frac{\varphi(n)}{10}$$ for all positive integers $m$ coprime to $n$.

- **参考答案（渲染预览）**：$240$
- **参考答案（原始 LaTeX）**：`240`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $273$ | `273` | | | |
| `CAND_002` | $240$ | `240` | | | |

### BRV_0021（1 候选）

**题面：**

The sequence $\{a_n\}_{n\geq 0}$ of real numbers satisfies the relation:
\[ a_{m+n} + a_{m-n} - m + n -1 = \frac12 (a_{2m} + a_{2n})  \]
for all non-negative integers $m$ and $n$, $m \ge n$. If $a_1 = 3$ find $a_{2004}$.

- **参考答案（渲染预览）**：$4018021$
- **参考答案（原始 LaTeX）**：`4018021`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $a_{2004}=4018021$ | `a_{2004}=4018021` | | | |

### BRV_0022（1 候选）

**题面：**

Find the area of the region between a circle of radius 100 and a circle of radius 99.

- **参考答案（渲染预览）**：$199 \pi$
- **参考答案（原始 LaTeX）**：`199 \pi`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $199\pi$ | `199\pi` | | | |

### BRV_0023（1 候选）

**题面：**

Let $A B C$ be a triangle with $A B=A C=\frac{25}{14} B C$. Let $M$ denote the midpoint of $\overline{B C}$ and let $X$ and $Y$ denote the projections of $M$ onto $\overline{A B}$ and $\overline{A C}$, respectively. If the areas of triangle $A B C$ and quadrilateral $A X M Y$ are both positive integers, find the minimum possible sum of these areas.

- **参考答案（渲染预览）**：$1201$
- **参考答案（原始 LaTeX）**：`1201`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $1201$ | `1201` | | | |

### BRV_0024（2 候选）

**题面：**

Yannick has a bicycle lock with a 4-digit passcode whose digits are between 0 and 9 inclusive. (Leading zeroes are allowed.) The dials on the lock is currently set at 0000. To unlock the lock, every second he picks a contiguous set of dials, and increases or decreases all of them by one, until the dials are set to the passcode. For example, after the first second the dials could be set to 1100,0010 , or 9999, but not 0909 or 0190 . (The digits on each dial are cyclic, so increasing 9 gives 0 , and decreasing 0 gives 9.) Let the complexity of a passcode be the minimum number of seconds he needs to unlock the lock. What is the maximum possible complexity of a passcode, and how many passcodes have this maximum complexity? Express the two answers as an ordered pair.

- **参考答案（渲染预览）**：$(12,2)$
- **参考答案（原始 LaTeX）**：`(12,2)`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $(10,210)$ | `(10,210)` | | | |
| `CAND_002` | $(12, 2)$ | `(12, 2)` | | | |

### BRV_0025（2 候选）

**题面：**

Kelvin the Frog likes numbers whose digits strictly decrease, but numbers that violate this condition in at most one place are good enough. In other words, if $d_{i}$ denotes the $i$ th digit, then $d_{i} \leq d_{i+1}$ for at most one value of $i$. For example, Kelvin likes the numbers 43210, 132, and 3, but not the numbers 1337 and 123. How many 5-digit numbers does Kelvin like?

- **参考答案（渲染预览）**：$14034$
- **参考答案（原始 LaTeX）**：`14034`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $14034$ | `14034` | | | |
| `CAND_002` | $13026$ | `13026` | | | |

### BRV_0026（2 候选）

**题面：**

Narsa buys a package of 45 cookies on Monday morning. How many cookies are left in the package after Friday?

- **参考答案（渲染预览）**：$15$
- **参考答案（原始 LaTeX）**：`15`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $\text{There is not enough information to determine the number of cookies left.}$ | `\text{There is not enough information to determine the number of cookies left.}` | | | |
| `CAND_002` | $\text{Insufficient information}$ | `\text{Insufficient information}` | | | |

### BRV_0027（1 候选）

**题面：**

For a given integer $n\ge 2$, let $a_0,a_1,\ldots ,a_n$ be integers satisfying $0=a_0<a_1<\ldots <a_n=2n-1$. Find the smallest possible number of elements in the set $\{ a_i+a_j \mid 0\le i \le j \le n \}$.

- **参考答案（渲染预览）**：$3n$
- **参考答案（原始 LaTeX）**：`3n`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $3n$ | `3n` | | | |

### BRV_0028（1 候选）

**题面：**

Manya has a stack of $85=1+4+16+64$ blocks comprised of 4 layers (the $k$ th layer from the top has $4^{k-1}$ blocks). Each block rests on 4 smaller blocks, each with dimensions half those of the larger block. Laura removes blocks one at a time from this stack, removing only blocks that currently have no blocks on top of them. Find the number of ways Laura can remove precisely 5 blocks from Manya's stack (the order in which they are removed matters).

- **参考答案（渲染预览）**：$3384$
- **参考答案（原始 LaTeX）**：`3384`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $3384$ | `3384` | | | |

### BRV_0029（2 候选）

**题面：**

Four teams play in a tournament in which each team plays exactly one game against each of the other three teams. At the end of each game, either the two teams tie or one team wins and the other team loses. A team is awarded 3 points for a win, 0 points for a loss, and 1 point for a tie. If $S$ is the sum of the points of the four teams after the tournament is complete, which of the following values can $S$ not equal?

- **参考答案（渲染预览）**：$11$
- **参考答案（原始 LaTeX）**：`11`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $S\in\{12,13,14,15,16,17,18\}; \text{so }S\text{ cannot equal any value outside this set.}$ | `S\in\{12,13,14,15,16,17,18\}; \text{so }S\text{ cannot equal any value outside this set.}` | | | |
| `CAND_002` | $S\in\{12,13,14,15,16,17,18\},\text{ so }S\text{ cannot equal any value outside this set.}$ | `S\in\{12,13,14,15,16,17,18\},\text{ so }S\text{ cannot equal any value outside this set.}` | | | |

### BRV_0030（1 候选）

**题面：**

A cube has edges of length $n$, where $n$ is an integer. Three faces, meeting at a corner, are painted red. The cube is then cut into $n^{3}$ smaller cubes of unit length. If exactly 125 of these cubes have no faces painted red, determine the value of $n$.

- **参考答案（渲染预览）**：$6$
- **参考答案（原始 LaTeX）**：`6`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $6$ | `6` | | | |

### BRV_0031（2 候选）

**题面：**

A tightrope walker stands in the center of a rope of length 32 meters. Every minute she walks forward one meter with probability $3 / 4$ and backward one meter with probability $1 / 4$. What is the probability that she reaches the end in front of her before the end behind her?

- **参考答案（渲染预览）**：$3^{16} / (3^{16}+1)$
- **参考答案（原始 LaTeX）**：`3^{16} / (3^{16}+1)`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $\frac{43,046,721}{43,046,722}$ | `\frac{43,046,721}{43,046,722}` | | | |
| `CAND_002` | $\frac{43,046,721}{43,046,722} \approx 0.9999999768$ | `\frac{43,046,721}{43,046,722} ↵ \approx 0.9999999768` | | | |

### BRV_0032（1 候选）

**题面：**

Tessa has a unit cube, on which each vertex is labeled by a distinct integer between 1 and 8 inclusive. She also has a deck of 8 cards, 4 of which are black and 4 of which are white. At each step she draws a card from the deck, and if the card is black, she simultaneously replaces the number on each vertex by the sum of the three numbers on vertices that are distance 1 away from this vertex; if the card is white, she simultaneously replaces the number on each vertex by the sum of the three numbers on vertices that are distance \sqrt{2} away from this vertex. When Tessa finishes drawing all cards of the deck, what is the maximum possible value of a number that is on the cube?

- **参考答案（渲染预览）**：$42648$
- **参考答案（原始 LaTeX）**：`42648`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $42648$ | `42648` | | | |

### BRV_0033（2 候选）

**题面：**

There are $2022$ equally spaced points on a circular track $\gamma$ of circumference $2022$. The points are labeled $A_1, A_2, \ldots, A_{2022}$ in some order, each label used once. Initially, Bunbun the Bunny begins at $A_1$. She hops along $\gamma$ from $A_1$ to $A_2$, then from $A_2$ to $A_3$, until she reaches $A_{2022}$, after which she hops back to $A_1$. When hopping from $P$ to $Q$, she always hops along the shorter of the two arcs $\widehat{PQ}$ of $\gamma$; if $\overline{PQ}$ is a diameter of $\gamma$, she moves along either semicircle.

Determine the maximal possible sum of the lengths of the $2022$ arcs which Bunbun traveled, over all possible labellings of the $2022$ points.

[i]Kevin Cong[/i]

- **参考答案（渲染预览）**：$2042222$
- **参考答案（原始 LaTeX）**：`2042222`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $2042222$ | `2042222` | | | |
| `CAND_002` | $2043230$ | `2043230` | | | |

### BRV_0034（2 候选）

**题面：**

Let $\mathcal{R}$ denote the circular region bounded by $x^{2}+y^{2}=36$. The lines $x=4$ and $y=3$ partition $\mathcal{R}$ into four regions $\mathcal{R}_{1}, \mathcal{R}_{2}, \mathcal{R}_{3}$, and $\mathcal{R}_{4}$. $\left[\mathcal{R}_{i}\right]$ denotes the area of region $\mathcal{R}_{i}$. If $\left[\mathcal{R}_{1}\right]>\left[\mathcal{R}_{2}\right]>\left[\mathcal{R}_{3}\right]>\left[\mathcal{R}_{4}\right]$, compute $\left[\mathcal{R}_{1}\right]-\left[\mathcal{R}_{2}\right]-\left[\mathcal{R}_{3}\right]+\left[\mathcal{R}_{4}\right]$.

- **参考答案（渲染预览）**：$48$
- **参考答案（原始 LaTeX）**：`48`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $72\arccos(\frac{2}{3}) - 36\pi - 16\sqrt{5}$ | `72\arccos(\frac{2}{3}) - 36\pi - 16\sqrt{5}` | | | |
| `CAND_002` | $24\pi - 72\arccos\frac{2}{3} - 18\sqrt{3} + 16\sqrt{5} + 48$ | `24\pi - 72\arccos\frac{2}{3} - 18\sqrt{3} + 16\sqrt{5} + 48` | | | |

### BRV_0035（1 候选）

**题面：**

Emma goes to the store to buy apples and peaches. She buys five of each, hands the shopkeeper one $\$ 5$ bill, but then has to give the shopkeeper another; she gets back some change. Jonah goes to the same store, buys 2 apples and 12 peaches, and tries to pay with a single $\$ 10$ bill. But that's not enough, so Jonah has to give the shopkeeper another $\$ 10$ bill, and also gets some change. Finally, Helen goes to the same store to buy 25 peaches. Assuming that the price in cents of each fruit is an integer, compute the least amount of money, in cents, that Helen can expect to pay.

- **参考答案（渲染预览）**：$1525$
- **参考答案（原始 LaTeX）**：`1525`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $1525$ | `1525` | | | |

### BRV_0036（2 候选）

**题面：**

Ewan writes out a sequence where he counts by 11s starting at 3. Which number will appear in Ewan's sequence?

- **参考答案（渲染预览）**：$113$
- **参考答案（原始 LaTeX）**：`113`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $3+11n (n=0,1,2,\ldots)$ | `3+11n  (n=0,1,2,\ldots)` | | | |
| `CAND_002` | $\{3,14,25,36,47,58,\ldots\}, \text{where }a_n=3+11(n-1)$ | `\{3,14,25,36,47,58,\ldots\}, \text{where }a_n=3+11(n-1)` | | | |

### BRV_0037（1 候选）

**题面：**

Find all real numbers $k$ such that $r^{4}+k r^{3}+r^{2}+4 k r+16=0$ is true for exactly one real number $r$.

- **参考答案（渲染预览）**：$\pm \frac{9}{4}$
- **参考答案（原始 LaTeX）**：`\pm \frac{9}{4}`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $k\in\{-\frac{9}{4},\frac{9}{4}\}$ | `k\in\{-\frac{9}{4},\frac{9}{4}\}` | | | |

### BRV_0038（2 候选）

**题面：**

Six friends ate at a restaurant and agreed to share the bill equally. Because Luxmi forgot her money, each of her five friends paid an extra \$3 to cover her portion of the total bill. What was the total bill?

- **参考答案（渲染预览）**：\$90
- **参考答案（原始 LaTeX）**：`\$90`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $90$ | `90` | | | |
| `CAND_002` | \$90 | `\$90` | | | |

### BRV_0039（2 候选）

**题面：**

Find the sum of the ages of everyone who wrote a problem for this year's HMMT November contest. If your answer is $X$ and the actual value is $Y$, your score will be $\max (0,20-|X-Y|)$

- **参考答案（渲染预览）**：$258$
- **参考答案（原始 LaTeX）**：`258`

| 候选编号 | 渲染预览 | 原始 LaTeX | 判定 (`C/W/X`) | 规则 (`R1-R6`) | 备注 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `CAND_001` | $\text{Cannot be determined from the given information}$ | `\text{Cannot be determined from the given information}` | | | |
| `CAND_002` | $\text{Not determinable from the information given}$ | `\text{Not determinable from the information given}` | | | |

---

## 三、G0 签核与复核回执

- **复核人 A**：`[待填写]` · **复核人 B**：`[待填写]` · **最终锁定结论**：`[待签核]`
- 若已通过网页工作台导出 CSV/JSON 或直接编辑上表，请把复核结果与“是否同意进入 Layer 2”一并回复。
