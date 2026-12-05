# 分层长程状态与层级能力学习

日期：2026-12-05  
范围：长程状态（macro state）的表示、特征学习、分层能力学习，以及它与离散规则转移的关系。

## 0. 目标与边界

本文解决三个问题：

1. 长程状态是什么，如何与帧级状态共存；
2. 系统如何自己提取长程状态特征，而不是手写 phase/goal 标签；
3. 系统如何自己学习分层能力：几层、每层抽象什么、何时增加/合并/删除。

边界：

- 这是设计，不是默认栈改动；
- 现有 `State` / `NodeBank` / `RuleBank` / `FittedQ` 保留；
- 新机制必须 opt-in，先在 probe 上验证；
- 不允许任务专用阶段名或手写宏状态进入 core。

## 1. 分层状态

### 1.1 状态定义

```text
S_t = (z_t^0, z_t^1, ..., z_t^L)

z_t^0: 帧级/微状态
  - 位置、速度、当前观测特征
  - 每步更新

z_t^l (l>=1): 长程状态
  - 比 z_t^{l-1} 更慢、更抽象
  - 只在事件/边界或更新间隔到达时跳变
```

每一层不是“同一向量的一个标签”，而是独立的：

```text
LayerState:
  level
  vector: 连续长程特征
  symbols: 离散 phase / active goal / regime
  age: 距上次跳变的时间
  confidence
  active_goal
  alignment: 目标对齐/进度/剩余时间/成功概率
```

### 1.2 为什么连续 + 离散

- `phase`、`active_goal`、`regime` 是离散变量，转移是跳变；
- `goal alignment`、`progress`、`remaining time`、`success probability`
  是连续变量，缓慢变化；
- 长程转移是：

```text
(z_t^l, event, goal) -> z_{t+1}^l
```

其中离散符号跳变，连续变量平滑更新。

### 1.3 长程状态包含什么

至少包含：

1. **phase / regime**：当前处于哪个长程阶段；
2. **active goal**：当前对齐的目标；
3. **goal alignment**：到目标的进度、距离、成功概率、剩余时间；
4. **context**：长期上下文/任务变量；
5. **option / skill identity**：当前正在执行的宏动作；
6. **confidence / uncertainty**：长程状态的可靠性。

这些内容不是手工填的，而是由学习目标选择出来的（见第 2 节）。

## 2. 学习长程状态特征

### 2.1 输入与编码器

输入是最近一段历史：

```text
history = (o_{t-k}, ..., o_t) 或 (z_{t-k}^0, ..., z_t^0)
```

每层一个编码器：

```text
f_l(history) -> h_t^l        连续慢特征
q_l(history) -> c_t^l        离散 phase / active goal
z_t^l = (h_t^l, c_t^l, alignment_t^l)
```

- 低层用短窗口、短 horizon；
- 高层用长窗口、长 horizon；
- `q_l` 用 VQ / categorical bottleneck，保证宏状态是离散跳变。

### 2.2 学习目标

长程状态特征由多目标损失学习：

```text
L_l = L_pred(H_l)
    + λ_slow   * L_slow
    + λ_goal   * L_goal
    + λ_ib     * L_ib
    + λ_vq     * L_vq
    + λ_event  * L_event
```

#### 1. 多 horizon 预测 `L_pred(H_l)`

- 用 `z_t^l` 预测 `H_l` 步之后的观测/结果/目标达成；
- 高层 `H_l` 更长；
- 只有能预测长程结果的特征才值得进入长程状态。

#### 2. 慢特征 `L_slow`

```text
L_slow = || z_{t+1}^l - z_t^l ||^2
```

- 鼓励长程状态在事件之间保持稳定；
- 只在检测到边界时允许跳变；
- 防止长程状态退化成微状态的复制。

#### 3. 目标对齐 `L_goal`

- 预测当前 active goal 的：
  - 进度；
  - 剩余时间；
  - 成功概率；
  - 目标是否切换。
- 长程状态必须和“下一步目标对齐”相关，而不只是压缩历史。

#### 4. 信息瓶颈 `L_ib`

- 压缩低层历史；
- 保留长程预测信息；
- 惩罚长程状态与微状态的高互信息/高线性相关，避免复制微状态。

#### 5. 离散瓶颈 `L_vq`

- `q_l` 输出离散 code；
- VQ commitment + codebook entropy；
- 让 phase/active goal 成为可选择的离散符号；
- 宏转移变成离散符号跳变，而不是连续漂移。

#### 6. 事件/边界 `L_event`

- 从预测误差/特征变化检测边界；
- 边界前状态稳定，边界后状态跳变；
- 边界检测器学习“何时更新长程状态”，而不是固定步长。

### 2.3 什么算“长程特征”

系统应自己判断一个特征是否属于长程层，标准是：

1. **慢**：长时间自相关，事件之间变化小；
2. **长程预测**：能预测比微状态更远的未来；
3. **目标相关**：能预测 active goal 的进度/成功/切换；
4. **离散/事件性**：在边界跳变，适合离散规则；
5. **可控制/可利用**：高层能通过 requirement 影响它。

这些标准不是手工规则，而是损失项和 gate 的组合。

### 2.4 防退化

- 防止长程状态变成常数：预测损失 + 方差/熵正则；
- 防止复制微状态：信息瓶颈 + 与微状态去相关；
- 防止 codebook 塌缩：VQ 熵/commitment；
- 防止边界过多：边界稀疏惩罚；
- 防止层数膨胀：held-out 增益 + 复杂度代价。

## 3. 学习分层能力

### 3.1 从一层开始

初始只有：

```text
z^0 = 微状态
```

长程层不是预定义的，系统按需增加。

### 3.2 增加一层的条件

当出现以下情况时，增加 `z^{L+1}`：

1. 当前最高层在长 horizon 上的预测/控制误差仍然高；
2. 新层的抽象在 held-out 长程结果上有增益；
3. 低层序列可以被压缩成一个更高层转移，且预测/控制不差；
4. 复杂度代价（层数、规则数、样本）可接受。

形式化 gate：

```text
accept new layer if:
  held_out_long_horizon_error(l+1) < error(l) - margin
  or held_out_goal_success/sample_efficiency improves
  and complexity_cost is justified
```

### 3.3 删除/合并/拆分

- 删除：某层没有 held-out 增益，或与低层冗余；
- 合并：低层规则序列在 held-out 上稳定达成同一个高层效果，收成高层规则；
- 拆分：高层规则在条件下的效果方差/误差高，按宏状态特征拆分条件；
- 层数不是固定的，层级是增长/收缩的图。

### 3.4 时间尺度如何确定

每层有自己的：

```text
horizon H_l
update interval / event threshold
receptive window
```

- 由 held-out 长程预测/控制选择；
- 高层 horizon 长、更新慢；
- 低层 horizon 短、更新快；
- 边界由事件检测器学习，不是固定 stage 标签。

### 3.5 层级能力包括什么

系统要自己学会：

1. **提取什么长程特征**：哪些变量慢、可预测、与目标对齐；
2. **分几层**：何时增加/删除层；
3. **每层的时间尺度**：horizon、更新间隔、窗口；
4. **何时发生宏转移**：事件/边界检测；
5. **宏转移的效果**：`z^l -> z^l'`；
6. **宏转移的 requirement**：投影到低层的目标/约束；
7. **哪些低层序列可以合并**：held-out 组合门；
8. **何时回退**：没有合适规则时回退到连续模型/Q。

## 4. 长程规则与帧规则

### 4.1 规则契约

```text
FrameRule:
  condition: z^0 + 当前 requirement
  effect:    z^0'
  action:    primitive action

MacroRule_l:
  condition: z^l (+ 低层摘要/事件)
  effect:    z^l'
  requirement: 投影到 z^{l-1} 的临时目标/约束
  children:  实现这次转移时用过的低层规则（证据）
  reliability / cost
```

### 4.2 关键区分

- `effect` 是长程状态的变化，不是帧目标；
- `requirement` 是 effect 在低层的投影；
- `children` 是执行证据，不是固定脚本；
- 低层可以重新选择规则来满足同一个 requirement；
- 宏规则可以从不同的低层序列中抽象出来。

### 4.3 层级索引

```text
level 0: frame
level 1: stage
level 2: macro
...
level L: 最高层/任务目标
```

- 规则在 level `l` 上选择；
- 高层规则产生 `requirement` 给 level `l-1`；
- 帧规则最终产生动作；
- 最高层接收 active goal / 任务目标。

## 5. 控制器

每个真实 step：

```text
1. 更新 z^0
2. 如果边界/事件到达，更新 z^1..z^L
3. 从最高可用层选择与 active goal 对齐的规则
4. 把 effect 投影成 requirement，下发一层
5. 低层选择规则/动作
6. 执行，观察真实反馈
7. 更新规则 reliability/effect；imagined 不写
8. 无匹配规则时回退到连续 world model/Q
```

要点：

- 高层不直接决定动作；
- 高层只在事件/边界更新，低层按帧运行；
- requirement 是临时的，随宏规则选择出现/消失；
- 宏效果达成后，长程状态跳变，再选择下一条宏规则；
- 反馈逐层上报：帧误差、requirement 达成、宏效果达成。

## 6. 学习信号分工

| 层 | 学习信号 | 更新对象 |
|---|---|---|
| 帧级 | next-state error | frame rule effect |
| 阶段/宏级 | 宏状态转移误差、requirement 是否达成 | macro rule effect/reliability |
| 目标对齐 | 进度/成功/剩余时间 | alignment head |
| 边界 | 预测误差/特征变化 | event detector |
| 层级 | held-out 长程预测/控制增益 | 增/删/合并/拆分 |
| 选择 | regret/成功率 | rule score/reliability |

原则：

- 只用真实 transition 更新；
- 误差接近零不更新；
- 组合/分层必须过 held-out gate；
- 高层学习信号来自真实 `z^l -> z^l'` 跳变，不是任意帧片段；
- 低层信号来自帧转移误差；
- 所有新机制 opt-in，默认栈不变。

## 7. 数据与接口

```text
LayeredState:
  micro: LayerState
  macro: list[LayerState]

LayerState:
  level
  vector: 连续长程特征
  symbols: 离散 phase/active goal
  age
  confidence
  active_goal
  alignment

MacroStateEncoder:
  fit(transitions)
  encode(history) -> LayerState
  update(observation)

Segmenter:
  detect(sequence) -> boundaries
  features(boundary) -> event descriptor

MacroRule:
  level
  condition
  effect: z^l'
  requirement: projection to z^{l-1}
  children
  reliability
  cost

FrameRule:
  condition
  effect: z^0'
  action

HierarchyController:
  step(state, goal) -> rule/action

LayerGrowthGate:
  evaluate(candidate_layer) -> bool
```

兼容策略：

- 现有扁平 `State` 保留；
- `LayeredState` 先放在 `State.info["layers"]` 或独立 opt-in 对象；
- `RuleBank` / `RuleExecutor` / `RulePlanner` 继续复用，增加层/requirement 字段；
- 默认 `System` 不启用。

## 8. 最小实现路径

### Phase A：显式分层状态

- 在 probe 中引入 `LayeredState`；
- 环境提供持久 `s_macro`（phase/active goal/alignment），不再由 position 阈值推导；
- 宏规则从真实 `s_macro -> s_macro'` 跳变学习；
- requirement 由宏状态 effect 投影到帧层；
- 先验证“长程状态转移 + 低层 requirement”闭环。

### Phase B：学习长程特征

- 用多 horizon 预测 + 慢特征 + 目标对齐 + VQ 学习 `z^l`；
- 用学到的 `z^l` 替代手写 phase/cue；
- 评估长程状态预测、phase/active goal 识别、goal alignment；
- 与显式宏状态版本对照。

### Phase C：学习分层

- 加入边界检测器和层增长 gate；
- 从一层开始，按 held-out 长程增益增加/删除层；
- 学习每层 horizon/更新间隔；
- 验证组合/合并/拆分。

### Phase D：规则与规划整合

- 宏规则条件/effect 使用学到的 `z^l`；
- requirement 下发到低层；
- `RulePlanner` 使用长程规则和 active goal；
- 与 flat Q、edge continuous + Q、固定层级对照。

### Phase E：opt-in System

- 通过 3-seed screen + 6-seed confirmation 后，才考虑接入 `System`；
- 默认 `NodeBank + RBF + world lookahead` 不变。

## 9. 评估

必须区分：

1. **长程状态质量**
   - phase/active goal 识别；
   - goal alignment 预测；
   - 长 horizon 结果预测；
   - 边界检测准确率。

2. **宏转移质量**
   - `z^l -> z^l'` 预测误差；
   - 宏转移成功率；
   - requirement 达成率。

3. **分层质量**
   - 层数；
   - 每层 horizon/更新率；
   - 压缩增益；
   - held-out 长程增益。

4. **控制**
   - success/return/steps；
   - 样本效率；
   - 与 flat Q、edge continuous、固定层级对照。

5. **消融**
   - 去掉 slow / prediction / goal / VQ / event 各自的影响；
   - 固定层数 vs 学习层数；
   - 手写宏状态 vs 学习宏状态；
   - 匹配数据预算。

## 10. 风险

1. **宏状态塌缩**：常数或复制微状态；需要预测/慢特征/信息瓶颈。
2. **层数膨胀**：需要 held-out 增益 + 复杂度代价。
3. **边界不稳定**：需要稀疏/滞后/多尺度边界检测。
4. **跨层信用分配**：需要每层 eligibility 和 outcome-based gating。
5. **非平稳**：宏状态/规则可靠性需要衰减/重验。
6. **目标表示**：active goal/alignment 需要通用表示，不能任务特判。
7. **评估混淆**：数据预算、任务难度、手写宏状态必须分开。
8. **默认栈风险**：所有新机制 opt-in，默认不动。

## 11. 与当前实现的关系

当前：

- `State` 是扁平向量；
- `Rule.level` 只是层级标签；
- CueGate 的 stage 由 position 推导；
- 宏规则 effect 是 gate/goal 的帧目标；
- children 是帧规则 ID，执行时不重放。

所以当前宏规则是：

> option-like 长程子目标，不是 `s_macro -> s_macro'` 的长程状态转移。

本文的设计是下一步：

1. 显式 `LayeredState` / `MacroState`；
2. `MacroRule.effect` + `requirement` 分离；
3. 从真实宏状态跳变学习；
4. 学习长程特征、边界、层数；
5. 最后才接入 opt-in planner/System。

一句话：

> 长程状态不是手写的 stage，而是系统从多 horizon 预测、慢特征、目标对齐和离散瓶颈中自己学出来的多层状态；长程转移是这个状态层的跳变，帧规则只是执行层。

## 12. Phase A 实现状态（2026-12-05）

Phase A 已落地：显式分层状态 + 持久宏状态 + 从真实宏状态跳变学习宏规则。

### 12.1 核心契约扩展

`core/arch/rules.py`：

- `RuleEffect` 新增 `indices`：
  - macro effect 只更新宏坐标；
  - frame effect 只更新微坐标；
- `Rule` 新增 `requirement`：
  - `effect` 是长程状态变化；
  - `requirement` 是投影到低层的帧级目标/约束；
- `RuleExecutor` composite：
  - 用 `requirement` 作为低层 request；
  - requirement 达成后，把宏 `effect` 应用到当前状态；
  - 旧规则 `requirement=None` 保持原行为；
- `RuleLearner.observe` 支持 `effect_indices`：
  - 帧规则只从微坐标学习 delta；
  - 宏变化不会被误写进帧规则。

验证：

- 新增 3 条核心测试（effect indices、macro requirement、learner effect indices）；
- `tests.test_architecture` 89/89 通过。

### 12.2 Phase A probe

`probes/architecture_layered_state.py`：

```text
state = [position, phase, goal_id, alignment, cue]

position  : micro
phase     : 0 approach, 1 return, 2 done
goal_id   : 0 gate, 1 origin, 2 right, 3 done
alignment : progress toward active goal
cue       : 0/1
```

- `phase/goal_id` 是持久宏状态，只在 gate/goal 事件跳变；
- 帧规则只学 position delta；
- 宏规则从真实 `s_macro -> s_macro'` 跳变学习：
  - condition: `(phase, goal_id, cue)`；
  - effect: 宏状态 target；
  - requirement: 跳变时的 position；
  - children: 段内帧规则证据；
- held-out 验证：
  - 用帧规则从 held-out 段起点执行到 requirement；
  - 检查 held-out 宏跳变与 candidate effect 一致；
- 6/6 seeds 均接受 4/4 条宏规则（2 phase × 2 cue），每 seed 24 条帧规则。

### 12.3 6-seed 结果

| 方法 | success | mean steps |
|---|---:|---:|
| rule planner | 1.000 | 4.00 |
| Q | 0.892 | 5.30 |
| one-step lookahead | 0.642 | 8.30 |
| edge continuous + Q | 0.558 | 9.30 |

Per-seed：

- rule：6/6 都是 `1.00`；
- Q：5/6 是 `1.00`，seed 2 为 `0.35`；
- rule 对 Q：5 平 1 胜 0 负；
- **严格改进只有 1/6，非劣 6/6**；
- 任务小且离散，规则层数据预算仍高于 Q，不能据此改默认栈。

### 12.4 当前边界

Phase A 验证了：

- `effect` / `requirement` 分离；
- 宏 effect 只更新宏坐标，帧 effect 只更新微坐标；
- 宏规则可以从真实宏状态跳变学习；
- 层级 executor 能先满足 requirement，再应用宏 effect。

Phase A 还没有验证：

- 长程状态特征本身是学出来的（Phase B）；
- 边界检测和层数增长（Phase C）；
- 非离散记忆型/部分可观测任务；
- 与 Q 匹配数据预算后的优势。

下一步：

1. Phase B：用多 horizon 预测 + 慢特征 + 目标对齐 + VQ 学 `phase/active goal/alignment`，替代手写的 `(phase, goal_id, cue)`；
2. Phase C：学习边界检测和层增长/删除；
3. 匹配数据预算，换非离散任务；
4. 再讨论 opt-in System 接入。

### 12.5 Phase B v0（2026-12-05，负结果）

Phase B v0 尝试用“多 horizon 预测 + k-means”学宏状态，替代手写 phase/goal：

- 任务 `CueGatePOMDP`：agent 只观察 `[position, cue]`，phase/goal/alignment 隐藏；
- 历史特征：最近窗口 + min/max/mean + cue + 二阶交互；
- 线性多 horizon predictor 预测未来 position/success/done；
- `z` 取预测向量，标准化后 k-means（K=8）；
- cluster 做 persistence=2 平滑；
- 规则状态：`[position, z..., cluster, max_pos, cue]`；
- 帧规则只学 position delta；宏规则按 `(pre_key, post_key)` 从真实 cluster 跳变学习；
- 宏规则 effect = 宏特征，requirement = 跳变 position。

3-seed 结果：

| 指标 | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| cluster purity vs hidden (phase, goal) | 0.619 | 0.706 | 0.665 |
| rule planner success | 0.00 | 0.00 | 0.00 |
| Q on raw obs + memory | 0.60 | 0.50 | 0.70 |
| Q on learned macro state | 0.40 | 0.50 | 1.00 |
| accepted macro rules | 26 | 17 | 20 |

诊断：

- 学到的 cluster **不是慢/事件对齐的宏状态**；
- cluster 变化频繁且混杂，不等于真正的 phase 跳变；
- goal-conditioned selector 会选到“效果看起来接近目标、但 requirement 不是正确宏事件”的伪规则；
- Q 用同一套学到的宏状态能部分工作，说明特征里有信息；
- 但离散 cluster + 宏规则的选择/分段不够可靠。

结论：

> Phase B v0 是负结果。当前的多 horizon 线性预测 + k-means 不足以产生可用于离散宏规则的稳定长程状态；问题在宏特征和事件分段，不在规则数量。

下一步不是继续加宏规则，而是 Phase B v1：

1. 慢特征/时间连续性目标，抑制 cluster 抖动；
2. 事件/change-point 检测，区分“宏事件”和“普通帧变化”；
3. VQ/离散瓶颈 + persistence/hysteresis；
4. 先评估：cluster purity、宏事件对齐率、宏转移预测；
5. 只有宏状态质量过门，再接宏规则和 planner；
6. 保持 opt-in，默认栈不变。

详细诊断见 [phase-b-diagnosis.md](phase-b-diagnosis.md)。

P0 修复后（2026-12-05）：

- frame condition 改为 `[position, cue]`；
- macro key 改为 `(cluster, cue)`；
- macro 验证结果写回 reliability/support；
- selector 过滤 no-op / 非 terminal 的同 cluster 规则；
- 增加 terminal 宏事件（done/phase2）；
- 3-seed rule 从 `0.00/0.00/0.00` → `0.55/0.55/0.55`，
  seed1 从 `0.00` → `0.55`；
- 但 Q raw 为 `0.55/0.60/0.65`，rule 仍未超过 Q；
- 剩余瓶颈是 gate 相位事件没有被 cluster 捕捉（cue=0 需要
  gate→return），即 P1 宏事件分段问题；
- 下一步进入 Phase B v1：slow feature / change-point 检测，
  不再继续改 selector 或加宏规则。

### 12.6 Phase B v1：sticky HMM 分段（2026-12-05）

`probes/architecture_learned_macro.py` 新增 `GaussianHMM` /
`HMMSegmenter`：

- 对多 horizon `z` 序列拟合 sticky diagonal-Gaussian HMM；
- K=6，sticky=5，persistence=2；
- 运行时用 causal forward filter，而不是 Viterbi；
- 宏状态、宏 key、帧条件、terminal 事件沿用 v0.1 的规则层。

离线诊断（Viterbi，held-out）：

```text
purity vs hidden (phase, goal)  0.783
真实宏事件                       88
HMM 状态事件                     118
±1 匹配                          71
miss                             17
spurious                         51
```

对比 v0 k-means：

```text
v0: matched 28 / missed 60 / spurious 45
v1: matched 71 / missed 17 / spurious 51
```

事件召回明显改善；spurious 略高。

6-seed 规则闭环（causal forward filter，150 episodes/20 eval）：

| 方法 | mean success | mean steps |
|---|---:|---:|
| rule planner | 0.575 | 9.55 |
| Q raw + memory | 0.517 | 9.80 |
| Q on HMM macro state | 0.817 | 6.42 |

per-seed rule：

```text
0.55 / 1.00 / 0.55 / 0.50 / 0.45 / 0.40
```

结论：

- HMM 让 rule 均值从 0.55 升到 0.575，seed1 到 1.00；
- 但 per-seed 对 Q raw 只有 3 胜 1 平 2 负，未达到 5/6；
- **Q on HMM macro state 达到 0.817**，说明宏状态已经足够好，
  规则层没有把这份状态用好；
- 当前瓶颈从“宏状态/事件提取”转移到“离散宏规则的学习/选择”。

下一步：

1. 在 HMM 宏状态上诊断 rule 层失败点：
   - 哪些 phase 转移没有宏规则；
   - selector 是否选错 effect/requirement；
   - rule 和 Q 在同一状态下的动作差异；
2. 评估 Q macro 作为 readout/fallback；
3. 如果规则层仍不能覆盖完整 phase 链，把它定位为 Q 的结构化
   先验，而不是替代品；
4. 不再继续加 HMM 变体或宏规则，先诊断规则层。

规则层诊断结果见 [phase-b-rule-diagnosis.md](phase-b-rule-diagnosis.md)：

- 规则策略访问到的状态 `missing_macro_rule_rate = 0.00`；
- rule-Q 动作一致率只有 `0.40–0.79`；
- 同一 `(HMM state, cue)` 下，Q 仍有 `24/80`、`40/80`、`24/92`
  个状态需要不同动作；
- 说明宏条件欠定，不是规则覆盖或 reliability 问题；
- 只有 support≥3 的 fallback 在 seed4 恢复到 1.0，seed3/5 仍失败；
- 下一步应选 A（慢/连续 phase 特征加入宏条件）、B（Q 诱导宏规则）
  或 C（Q macro 为主，规则层作 veto/prior），不要继续加宏规则。

### 12.7 选项 A：HMM belief VQ（2026-12-05）

把 HMM belief 的 K=4 VQ 加入宏条件（`state+cue+belief_cluster`）：

- 离线 mixed group 内 Q 动作 purity 达到 `1.00`；
- Q macro 3-seed 从 `0.633` 提升到 `1.000`；
- rule 3-seed `0.55/1.00/0.55`，mean `0.700`；
- 但 seed3 精确 belief key 的 `missing_macro_rule_rate=0.50`，
  rule `0.00`，hybrid 全部靠 Q fallback 到 `1.00`；
- 说明 belief 是有效慢特征，但**精确 belief key 太脆**，
  泛化不到未见 belief cluster。

结论：

> 条件需要 soft/generalizing：
> base 用 `(state, cue)` 保证覆盖，belief/alignment 作为软评分
> 或最近邻，而不是硬 tuple key。

下一步：

1. 设计 soft macro condition；
2. 验收 `missing_macro_rule_rate` 回到 0、rule-Q 一致率上升、
   seed3/4/5 接近 Q 且不破坏 seed1；
3. 在 soft condition 成立前，不继续加 belief 桶数、HMM 变体或宏规则。
