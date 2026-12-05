# Phase B v0 诊断

日期：2026-12-05  
对象：`probes/architecture_learned_macro.py` 的宏特征学习与宏规则闭环。

## 0. 结论

Phase B v0 的失败不是“特征里没有 phase/goal 信息”，也不是“规则数量不够”。

诊断把问题分成四层：

1. **特征层**：历史特征线性可解码 phase/goal（约 `0.92`），信息存在；
2. **预测层**：多 horizon 预测 `z` 仍可解码 `0.82/0.83`，有信息损失但不是主因；
3. **宏状态/事件层**：cluster 变化与真实宏事件严重不对齐（匹配 28/88，伪事件 45），这是核心质量瓶颈；
4. **规则条件/选择层**：probe 里 frame/macro 条件包含会变化的 `max_pos`，且 selector 只按“效果接近最终 goal”选规则，导致规则在一步后丢失或选到 no-op/错误 phase 的规则。

结论：

> 当前 rule planner 0.0 不能全部归因于宏特征质量。  
> 先修 probe 的条件稳定性和 selector 语义，再判断宏特征/事件分段到底还剩多少限制。

## 1. 特征层诊断

用同一批历史特征做线性 probe（held-out episodes）：

| 目标 | 历史特征线性 probe | 多 horizon `z` 线性 probe |
|---|---:|---:|
| phase | 0.926 | 0.818 |
| goal | 0.920 | 0.834 |
| phase + goal | 0.920 | 0.834 |

说明：

- `[position, cue]` 的历史窗口确实包含 phase/goal 信息；
- 多 horizon 预测丢掉约 9–10 个百分点，但没有把信息完全丢掉；
- 因此“特征完全不可分”不是主要原因。

## 2. 宏事件对齐诊断

在 held-out episodes 上比较：

```text
真实宏事件 = hidden (phase, goal) 发生变化的 step
cluster 事件 = smoothed cluster 发生变化的 step
```

结果：

```text
真实事件      88
cluster 事件  73
±1 步匹配     28
漏掉          60
伪事件        45
```

只有约 32% 的真实宏事件被 cluster 变化匹配；约 62% 的 cluster 事件是伪事件。

这说明：

- k-means cluster 不是“慢/事件对齐”的长程状态；
- cluster 变化频繁，包含大量普通帧变化；
- 宏规则从 cluster 跳变学习时，会学到很多非宏事件的片段；
- 这是当前宏状态质量的核心问题。

## 3. 宏规则 requirement 诊断

3-seed 负结果中，每 seed 接受 17–26 条宏规则。以 seed 0（150 episodes）为例：

```text
accepted 26
requirements:
  0.0  12
  1.0   6
  0.5   4
  0.25  2
  0.75  2
```

分类：

- 18 条 requirement 在最终目标位置 `0/1`；
- 4 条在 gate `0.5`；
- 4 条在其他位置 `0.25/0.75`。

问题：

- 大多数规则是“到最终目标”的 effect，而不是“phase0 → gate”的宏转移；
- 宏规则条件/事件没有稳定地区分 phase0 和 phase1；
- 学到的规则集合偏向 goal effect，而不是完整的阶段转移链。

## 4. 条件稳定性诊断

### 4.1 frame condition

原始 probe 的 frame condition 包含：

```text
[position, cluster, max_pos, cue]
```

但 frame effect 只更新 position，executor 不会重新计算 `max_pos`。  
因此第一步后 `max_pos` 仍是旧值，下一步的 frame condition 不再匹配。

实际 trace：

```text
start: pos 0.0, max 0.0, cluster 3
frame step 0: selects rule 1, pos -> 0.25
frame step 1: pos 0.25, max 0.0, cluster 3
              no frame rule matches
```

对照实验：

```text
只用 [position, cue] 的 frame bank
  -> 从 0.0 连续走到 1.0，成功到达 requirement
```

所以 frame rule 0.0 失败的一个直接原因是 **condition 包含不会被 frame effect 更新的变量**。

### 4.2 macro condition

macro condition 使用：

```text
macro_key = (cluster, cue, max_pos)
```

`max_pos` 在 phase 内也会变化（0.0 → 0.25 → 0.5），因此宏规则被“每个位置”切开：

```text
start key (3, 1, 0.0): 有宏规则，selected rule req=1.0
step 1 key (3, 1, 0.25): 没有宏规则 -> fallback action 0
```

结果：agent 走一步后宏规则消失，回退动作把它拉回起点，形成循环。

这不是宏特征纯度问题，而是 **宏条件不应该包含帧级、每步变化的变量**。

## 5. Selector 语义诊断

在 cue=0、起点 `(3, 0, 0.0)` 的 trace：

```text
selected macro rule req = 0.0
plan = [0]
```

原因：

- selector 用“rule.effect 与最终 goal 宏特征的接近程度”打分；
- 该规则 effect 最接近最终 goal，但 requirement=0.0 是当前 already satisfied 的 no-op；
- 没有 requirement 可达性/phase 一致性/reliability 约束；
- 结果 agent 停在起点。

另一条 cue=1 trace：

```text
selected macro rule req = 1.0
plan = [1,1,1,1]  # 第一步有效
step 1 key changed -> no macro rule -> fallback
```

说明 selector 需要区分：

- “effect 接近最终 goal”；
- “这条宏规则是否适用于当前 macro phase”；
- “requirement 是否是下一步可执行的宏事件”。

当前 selector 只看前者。

## 6. 宏规则 reliability 诊断

当前 `compose_if_better` 的 held-out 验证只决定 accept/reject，  
但不会把验证结果写回 rule 的 support/success。

因此所有 accepted macro rules 的 reliability 都是 Laplace prior `0.5`。  
selector 在多个同条件规则之间没有“哪条更可靠”的信息，只能靠 effect 接近 goal。

这也是 cue=0 选到 no-op 规则的直接原因之一。

## 7. Q 对照

3-seed：

```text
Q raw + memory        0.60 / 0.50 / 0.70
Q learned macro state 0.40 / 0.50 / 1.00
```

说明：

- 学到的宏状态里确实有对控制有用的信息；
- Q 也不是稳定满分，任务本身是部分可观测/小数据；
- 但 rule planner 0.0 不能只用“特征差”解释，条件和选择语义本身有明确 bug。

## 8. 根因排序

1. **P0：frame/macro condition 包含会变化的帧级变量 `max_pos`**
   - frame effect 不更新它，macro 条件每步变化；
   - 直接导致 chain 断裂、宏规则丢失。
2. **P0：selector 只按 effect 接近最终 goal 选规则**
   - 会选到 requirement 为 no-op 或错误 phase 的规则；
   - 缺少 requirement 可达性、phase 一致性、reliability。
3. **P1：cluster 事件与真实宏事件不对齐**
   - 28/88 matched，45 spurious；
   - 宏规则从错误事件学习，规则集合偏向 goal effect。
4. **P1：accepted macro rule 没有 reliability/support**
   - 验证结果没有写回；
   - 多规则竞争时没有可靠性信号。
5. **P2：多 horizon `z` 有信息损失**
   - 0.92 → 0.83；
   - 不是当前 0.0 的主因，但会影响宏状态质量。
6. **P2：数据预算/任务部分可观测**
   - Q 也不稳定；
   - 不是唯一原因。

## 9. 下一步建议

### 第一步：修 probe 条件/选择语义（不是 Phase B v1 特征）

1. frame condition 只使用稳定微/上下文特征：
   - `position`、`cue`；
   - 不包含 `max_pos`、cluster 等每步变化或未更新的变量。
2. macro condition 只使用稳定宏特征：
   - cluster + cue；
   - 不包含 `max_pos`；
   - `max_pos` 可以作为诊断/特征，但不作为宏 key。
3. macro rule 验证结果写回 reliability/support：
   - 多个 held-out 片段评估；
   - accepted 规则累计 success/support；
   - selector 使用 reliability。
4. selector 增加 requirement 可达性/phase 一致性：
   - 当前 macro phase 下，requirement 是否在可执行范围内；
   - 是否是从当前 phase 到下一 phase 的合法转移；
   - 不只是 effect 接近最终 goal。

### 第二步：重跑，再判断宏特征是否是剩余瓶颈

修完条件/选择后重跑：

- 如果 rule planner 明显改善：
  - 宏特征/事件分段仍是次要问题；
  - 继续做 Phase B v1 的 slow/change-point/VQ。
- 如果仍然失败：
  - cluster 事件不对齐是主瓶颈；
  - 先做 Phase B v1，再谈宏规则。

### 第三步：Phase B v1（只有需要时）

- 慢特征/时间连续性；
- change-point / event detection；
- VQ + persistence/hysteresis；
- 先评估 cluster purity、宏事件对齐率、宏转移预测；
- 过门后再接宏规则。

## 10. 结论

一句话：

> Phase B v0 的 0.0 不是单一原因。  
> 特征里有 phase/goal 信息；真正的 P0 是 condition 不稳定和 selector 选错 phase/requirement。  
> 在修掉这两类语义问题之前，继续做 slow feature/事件分段会把两个问题混在一起，无法判断收益来源。

## 11. 修复后的结果（2026-12-05）

已修：

- frame condition 改为 `[position, cue]`，不再包含 `max_pos`/cluster；
- macro key 改为 `(cluster, cue)`，不再包含每步变化的 `max_pos`；
- macro held-out 验证从单片段改为多片段，并把 success/total 写回
  rule 的 support/successes；
- `MacroSelector` 过滤：
  - requirement 已满足的 no-op 规则；
  - effect cluster 不变且非 terminal 的规则；
- 增加 **terminal 宏事件**：
  - 真实 done/phase2 时即使 cluster 不变，也记录宏转移；
  - 宏规则 effect 标记 terminal/goal；
  - 修复“cluster 在 0.75 变化、真正 goal 在 1.0，最后 0.25
    没有宏事件”的问题。

3-seed 修复后：

| 方法 | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| rule planner | 0.55 | 0.55 | 0.55 |
| Q raw + memory | 0.55 | 0.60 | 0.65 |
| Q learned macro state | 0.45 | 0.35 | 1.00 |

对比修复前：

- rule 从 `0.00/0.00/0.00` → `0.55/0.55/0.55`；
- seed1 从 `0.00` → `0.55`；
- terminal 宏事件修复了最终 goal 步骤；
- 但 rule 仍低于 Q。

剩余瓶颈：

- gate 相位变化（phase0 → phase1）没有被 cluster 事件捕捉；
- cue=0 需要先到 gate 再回 0，当前宏规则缺少稳定的
  “phase0 → gate” 事件；
- cluster 事件仍只有约 `28/88` 与真实宏事件匹配；
- 这是 P1：宏事件分段/慢特征问题，不是条件/选择语义问题。

结论：

> P0 已修完并显著改善（0.0 → 0.55），但规则层仍未超过 Q。
> 下一步应进入 Phase B v1：用 slow feature / change-point 检测
> gate 这类相位事件，而不是继续改 selector 或加宏规则。

## 12. Phase B v1：sticky HMM 分段（2026-12-05）

v1 用 **sticky diagonal-Gaussian HMM** 对 `z` 序列做宏状态/事件分段：

```text
K = 6
sticky = 5.0
persistence = 2
causal forward filter at runtime
```

离线诊断（Viterbi，held-out）：

```text
purity vs hidden (phase, goal)  0.783
真实宏事件                       88
HMM 状态事件                     118（persist 2）
±1 匹配                          71
miss                             17
spurious                         51
```

对比 v0 k-means：

```text
v0: matched 28 / missed 60 / spurious 45
v1: matched 71 / missed 17 / spurious 51
```

事件召回明显改善，spurious 略高；purity 从约 0.69 提升到 0.78（Viterbi）。

接入规则闭环后（causal forward filter，6-seed，150 episodes/20 eval）：

| 方法 | mean success | mean steps |
|---|---:|---:|
| rule planner | 0.575 | 9.55 |
| Q raw + memory | 0.517 | 9.80 |
| Q on HMM macro state | 0.817 | 6.42 |

Per-seed rule：

```text
0.55 / 1.00 / 0.55 / 0.50 / 0.45 / 0.40
```

对比 kmeans P0 修复后的 0.55/0.55/0.55：

- HMM 让 rule 均值略升（0.55 → 0.575）；
- seed1 达到 1.00；
- 但 per-seed 对 Q raw 是 3 胜、1 平、2 负，未达到 5/6；
- **Q on HMM macro state 达到 0.817**，显著高于 rule 层。

新的诊断：

> HMM 分段已经把宏状态做到“Q 能稳定使用”的程度；
> 当前瓶颈从宏状态/事件提取，转移到了 **离散宏规则的学习/选择**。

原因候选：

1. 宏规则仍然只从状态变化/terminal 事件学习，覆盖不完整；
2. 宏规则的 requirement/effect 组合仍然是局部片段，没有形成完整的
   phase 转移链；
3. selector 仍然主要按 goal effect 打分，缺少“下一阶段”约束；
4. 规则层没有 Q 那样的连续价值读出作为兜底。

下一步：

1. 在 HMM 宏状态上诊断 rule 层的失败点：
   - 哪些 phase 转移没有宏规则；
   - selector 是否选错 effect/requirement；
   - rule vs Q 在同一状态下的动作差异；
2. 评估 **Q macro 作为 readout/fallback**，而不是把规则层当作唯一决策；
3. 若规则层仍不能覆盖完整 phase 链，再考虑：
   - 从 Q/连续价值中提取宏规则；
   - 或把规则层定位为 Q 的结构化先验，而不是替代品。

结论：

> Phase B v1 的分段是正结果（事件对齐和 Q macro 都明显改善），
> 但规则层没有同步受益。现在应诊断“规则层为什么用不好好的宏状态”，
> 而不是继续改 HMM 或继续加宏规则。

规则层诊断见 [phase-b-rule-diagnosis.md](phase-b-rule-diagnosis.md)。
