# 规则层在 HMM 宏状态上的诊断

日期：2026-12-05  
对象：`probes/architecture_learned_macro.py` 的 HMM 宏状态 + `RulePlanner`，对照同一宏状态上训练的 Q。

## 0. 结论

HMM 已经把宏状态做到 Q 能稳定使用的程度（Q macro 6-seed `0.817`），
但规则层没有同步受益（rule `0.575`）。

本轮诊断确认：

1. **不是宏规则覆盖不足**：规则策略访问到的状态，`missing_macro_rule_rate = 0.00`；
2. **不是单纯的 reliability/fallback 问题**：support≥3 的 Q fallback 只在
   seed4 恢复到 1.0，seed3/5 仍然失败；
3. **核心是宏条件欠定**：同一个 `(HMM state, cue)` 下，Q 仍会因连续宏状态
   （进度/phase/alignment）选择不同动作；规则条件只有 `(state, cue)`，
   无法区分；
4. 因此同一条件下存在多条不同 effect/requirement 的宏规则，
   selector 只能按 goal effect 选，容易选错 phase。

一句话：

> 规则层不是“没有规则”，而是“规则条件不够细，无法表达 HMM 状态内部的
> 连续 phase/progress 差异”。

## 1. 诊断方法

`probes/architecture_rule_q_diagnosis.py`：

- 对每个 seed，构建与 Phase B probe 相同的：
  - MacroEncoder；
  - GaussianHMM（K=6, sticky=5）；
  - causal HMM segmenter（persistence=2）；
  - frame/macro rule bank；
- 在同一个宏状态上训练 Q macro；
- 比较：
  - Q-only；
  - rule-only；
  - rule-first + Q fallback（support≥1/2/3）；
  - rule 与 Q 的动作一致率；
  - 当前 macro key 是否有规则（missing rate）。

## 2. 结果

| seed | Q macro | rule | rule-Q 动作一致率 | missing rate | hybrid support≥1 | ≥2 | ≥3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.70 | 1.00 | 0.79 | 0.00 | 1.00 | 1.00 | 1.00 |
| 3 | 1.00 | 0.60 | 0.45 | 0.00 | 0.60 | 0.60 | 0.60 |
| 4 | 1.00 | 0.50 | 0.40 | 0.00 | 0.50 | 0.50 | 1.00 |
| 5 | 1.00 | 0.40 | 0.57 | 0.00 | 0.40 | 0.40 | 0.40 |

观察：

- seed1：rule 比 Q 好，动作一致率 0.79；
- seed3/4/5：Q 1.0，rule 0.4–0.6，动作一致率 0.40–0.57；
- 所有 visited 状态都有宏规则（missing=0）；
- hybrid support≥3 只在 seed4 恢复到 1.0；
- 说明高 support 规则仍可能是错的，问题不在“规则太少/不可靠”。

## 3. 同一 HMM state+cue 下的 Q 动作分布

用 Q macro 策略采样，按 `(HMM state, cue)` 分组：

| seed | groups | mixed groups | states in mixed groups |
|---:|---:|---:|---:|
| 3 | 3 | 1 | 48/80 |
| 4 | 2 | 1 | 40/80 |
| 5 | 3 | 1 | 24/92 |

具体混合组：

```text
seed3: (state=5, cue=0): Q action 1 x24, action 0 x24
seed4: (state=2, cue=0): Q action 1 x20, action 0 x20
seed5: (state=5, cue=0): Q action 1 x18, action 0 x6
```

这说明：

- 同一个离散宏 key 下，连续宏状态仍决定动作；
- 规则条件 `(HMM state, cue)` 不能表达这个差异；
- 同一条件下必须存在多条不同 effect/requirement 的规则，
  而 selector 只能按 goal effect 选，无法可靠区分 phase/progress。

## 4. 为什么 hybrid 没有普遍恢复

`RulePlanner` 只在：

- 没有规则；
- 或规则执行失败

时回退到 Q。

但诊断显示：

- missing rate = 0；
- 高 support 规则也可能执行成功，只是 effect/requirement 选错 phase；
- 因此“规则-first + Q fallback”不会触发 Q，错误规则继续执行。

这就是 seed3/5 即使 support≥3 仍不恢复的原因。

## 5. 根因

> 宏规则条件欠定：`(HMM state, cue)` 不是足够的 phase 表示。

Q 使用完整的连续宏状态（z、HMM state、max、cue）可以区分；
规则层只用了离散 state+cue，丢失了 phase/progress 信息。

这不是 HMM 分段质量问题（HMM 已让 Q 达到 0.817），
而是 **规则条件表示** 问题。

## 6. 下一步选项

### 选项 A：给宏条件增加慢/连续 phase 特征

- 用学到的 slow feature / alignment / progress 作为宏条件的一部分；
- 不能用每步变化的 `max_pos` 直接当 key（P0 已证明会断链）；
- 需要稳定、缓慢变化、在 phase 内近似常数的特征；
- 或者使用 `VectorCondition` 对 `(HMM state, cue, alignment)` 做条件，
  而不是单一离散 key。

### 选项 B：用 Q 作为 readout/teacher 诱导宏规则

- 在 HMM 宏状态上查询 Q 的 best action / value；
- 按 `(HMM state, cue, progress bucket)` 诱导宏规则；
- 规则成为 Q 策略的结构化压缩，而不是从 cluster 片段独立学习；
- 这符合“Q 是 readout，规则层是结构化先验/压缩”的定位；
- 风险：规则层可能只是 Q 的查找表，失去独立学习意义。

### 选项 C：Q macro 为主，规则层为 veto/prior

- 不要求 rule-only 超过 Q；
- 用规则层提供 phase 约束、可解释结构或 veto；
- Q 负责连续控制；
- 需要定义规则层在什么条件下覆盖 Q。

## 7. 建议

先不要继续加宏规则或 HMM 变体。  
优先做 **选项 A 的最小验证**：

1. 选一个稳定慢特征（HMM posterior 的某个分量、alignment、
   或 learned slow feature），加入宏条件；
2. 检查同一 `(HMM state, cue, slow feature)` 下 Q 动作是否还混合；
3. 如果混合显著下降，再重训宏规则；
4. 如果仍混合，说明需要选项 B（Q 诱导规则）或 C（Q 为主）。

验收标准：

- 同一宏条件下的 Q 动作混合率显著下降；
- rule-Q 动作一致率上升；
- rule 在 seed3/4/5 至少接近 Q，且不破坏 seed1；
- 仍然 opt-in，默认栈不变。

## 8. 结论

> HMM 分段是正结果；规则层的瓶颈已经从“宏状态提取”转移为
> “宏条件表示”。当前 `(HMM state, cue)` 条件在同一状态下仍混合
> 50–60% 的 Q 动作，所以规则层不可能稳定复现 Q。下一步应先细化
> 宏条件或让 Q 作为 readout 诱导规则，而不是继续增加规则数量。

## 9. 选项 A 最小验证：HMM belief VQ

按选项 A，把 **HMM belief 的 K=4 VQ** 加入宏状态和宏条件：

- HMM forward filter 给出 6D belief；
- KMeans(K=4) 对 belief 做 VQ；
- 宏 key 从 `(HMM state, cue)` 改为
  `(HMM state, cue, belief_cluster)`；
- 宏事件仍由 HMM state 变化/terminal 触发，belief 只作为条件。

### 9.1 离线可分性

在 mixed group 内检查 Q 动作：

| seed | key | Q actions | belief K=4 purity |
|---:|---|---|---:|
| 3 | (5,0) | 24/24 | 1.00 |
| 4 | (2,0) | 20/20 | 1.00 |
| 5 | (5,0) | 18/6 | 1.00 |

belief VQ 能把之前混合的 Q 动作分开。

### 9.2 闭环结果

3-seed（150 episodes/20 eval）：

| 方法 | seed 0 | seed 1 | seed 2 | mean |
|---|---:|---:|---:|---:|
| rule | 0.55 | 1.00 | 0.55 | 0.700 |
| Q raw | 0.55 | 0.60 | 0.65 | 0.600 |
| Q macro | 1.00 | 1.00 | 1.00 | 1.000 |

rule 均值从 HMM-only 的 0.575 提升到 0.700，但仍远低于 Q macro。

### 9.3 新问题：硬 belief key 太脆

seed3 单独诊断：

```text
macro rules        24
Q macro            1.00
rule               0.00
rule-Q agreement   0.38
missing rate       0.50
hybrid ≥1/2/3      1.00
```

关键：

- 精确 `(HMM state, cue, belief_cluster)` key 让 50% 的 visited 状态
  没有宏规则；
- hybrid 全部恢复到 1.00，是因为没有规则时回退到 Q；
- belief 本身有用（Q macro 1.0），但作为**硬 key** 太细，
  泛化不到未见 belief cluster；
- seed0 rule 0.80，seed3 rule 0.00，说明覆盖不稳定。

### 9.4 结论

> belief VQ 是有效的慢特征，但“精确 belief key”是错误用法。
> 正确方向是 **soft / generalizing 宏条件**：
> - base condition 仍用 `(state, cue)`，保证覆盖；
> - belief/alignment 作为**软条件/评分/最近邻**，而不是硬 key；
> - 或者用带半径的 `VectorCondition`，而不是精确 tuple 匹配。

下一步：

1. 设计 soft macro condition：
   - base `(state, cue)` 规则；
   - belief/alignment 作为 selector 的软评分或 nearest-centroid；
   - 缺失时回退到最近 belief 规则，而不是无规则；
2. 验收：
   - `missing_macro_rule_rate` 回到 0；
   - rule-Q 动作一致率上升；
   - rule 在 seed3/4/5 接近 Q，且不破坏 seed1；
3. 在 soft condition 成立前，不继续加 belief 桶数、HMM 变体或宏规则。
