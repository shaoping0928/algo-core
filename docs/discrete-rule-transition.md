# 离散规则转移与层级请求

日期：2026-12-05  
范围：`core/arch` 的转移层设计。本文不评价单个 toy 的指标，只定义转移能力应该由什么结构承担。

## 0. 结论

当前系统把“状态转移”分散在多个连续近似器和统计旁路里：

- `RidgeWorldModel`：全局一步回归；
- `EdgeBank`：局部边统计；
- `FittedQ`：隐式价值转移；
- `TerminationModel`：终止概率头；
- `Planner`：动作序列枚举或 rollout。

这些组件可以估计转移的**效果**，但没有一个组件承担“**从状态和目标中检索离散转移规则**”这件事。

本文的定义是：

> 状态转移不是 `next_state = f(state, action)` 的连续回归，而是
> `rule = select(level, state, desired_outcome)` 的离散规则选择。
> 宏观规则提出临时需求，阶段规则和帧级规则在各自层级选择规则来满足这个需求。
> 其中长程转移是长程状态层 `s_macro → s_macro'` 的转移；
> 帧级规则只负责把 `s_micro` 拉到该转移投影出的临时 requirement。

## 1. 核心定义

### 1.1 转移是规则选择

在层级 `l` 上：

```text
输入：
  s_l = 当前静态状态
        = 微观当前帧特征 + 宏观阶段信息
  g_l = 期望转移结果
        = 目标状态 / 目标区域 / 终止条件 / 约束

规则库：
  R_l = { r | condition_l(r) 匹配 s_l,
              effect_l(r) 支持 g_l }

选择：
  r* = argmax_{r in R_l} score(r | s_l, g_l)

执行：
  若 r* 是 primitive：执行动作或帧级转移
  若 r* 是 composite：把子目标 g_{l-1} 下发给低层
```

转移的核心不是拟合一个全局函数，而是：

1. 维护一个离散规则集合；
2. 根据当前状态匹配规则条件；
3. 根据期望结果匹配规则效果；
4. 在候选规则中做离散选择；
5. 选择结果产生下一层请求或直接执行。

### 1.2 为什么不是连续回归

连续全局模型可以拟合平均效果，但不能表达：

- 当前状态该用哪条规则；
- 两条规则效果冲突时选哪条；
- 规则的条件边界在哪里；
- 高层目标如何约束低层选择；
- 一组低层规则何时可以收成一个高层规则。

`RidgeWorldModel` 输出的是条件期望，`FittedQ` 输出的是价值，`EdgeBank.mean_delta` 输出的是局部平均 delta。  
它们都可以作为规则的**效果估计器**，但不能替代**规则选择器**。

### 1.3 规则是离散的

离散意味着：

- 候选集合有限；
- 每条规则有明确的条件和效果；
- 选择是 top-k / argmax，而不是连续 blending；
- 规则可以创建、更新、拆分、合并、剪枝；
- 规则可以有层级和子规则。

### 1.4 长程状态与帧状态

系统的状态理解是分层的：

```text
s = (s_macro, s_micro)

s_macro: 长程状态
  - 当前阶段/phase
  - 当前目标/active goal
  - 目标对齐/goal alignment
  - 长期上下文/regime
  - 只在宏事件发生时跳变

s_micro: 临时状态
  - 位置、速度、当前帧特征
  - 每一步都变化
```

对应两种转移：

```text
长程转移:  s_macro → s_macro'
帧级转移:  s_micro → s_micro'
```

长程转移不是“很多帧转移连起来”，也不是“帧规则序列的合并”。
它是长程状态变量本身的跳变。帧规则只是执行层，用来满足长程转移
投影出的临时要求。

规则契约因此要分两层：

```text
MacroRule:
  condition: s_macro (+ 必要的 s_micro 摘要/事件)
  effect:    s_macro'
  requirement: 由 s_macro' 投影出的帧级目标/约束
  children:  实现这次长程转移时用过的帧规则（证据，不是脚本）
  reliability / cost

FrameRule:
  condition: s_micro + 当前 requirement
  effect:    s_micro'
```

层级关系：

```text
s_macro --MacroRule--> s_macro'
   │
   └─ 投影出 requirement
        │
        └─ FrameRule 序列把 s_micro 拉到 requirement
```

关键区分：

- `children` 是执行证据，不是宏规则定义；
- `requirement` 是宏状态转移在帧空间的投影，不是宏转移本身；
- 宏规则可以复用不同的帧规则来满足同一个 requirement；
- 宏规则的学习信号应来自真实 `s_macro → s_macro'` 跳变，而不是
  任意帧片段；
- 当前扁平 `State` 上的 `level` 标签不等于状态分层。

分层长程状态如何表示、如何自己学习特征和层数，见
[layered-long-horizon-state.md](layered-long-horizon-state.md)。

## 2. 层级结构

```text
宏观层
  目标 g3
    → 选择宏观规则 r3（条件：宏观阶段状态；效果：g2）
    → 向阶段层提出临时需求 g2

阶段层
  需求 g2 + 当前阶段状态 s2
    → 选择阶段规则 r2（条件：阶段上下文；效果：g1）
    → 向帧层提出临时需求 g1

帧层
  需求 g1 + 当前帧状态 s1
    → 选择帧规则 r1（条件：当前帧特征；效果：s'）
    → 执行动作
```

反馈方向相反：

```text
帧层：g1 是否达成？next-state 误差是多少？
阶段层：g2 是否达成？子规则序列是否稳定？
宏观层：g3 是否达成？宏观规则是否可靠？
```

高层不直接决定低层动作，而是提出**临时需求/子目标/约束**；低层在规则库中选择能满足这个需求的离散规则。  
这就是“高层指导低层”。

这里的 `g` 应是长程状态层的结果（阶段、active goal、goal alignment），
不是帧状态目标。帧目标只是 `g` 投影到帧层后的 `requirement`。

### 2.1 规则选择分数

一个通用的选择分数可以写成：

```text
score(r | s, g) =
    condition_match(r, s)
  * outcome_match(r.effect, g)
  * reliability(r)
  / cost(r)
```

其中：

- `condition_match`：当前状态与规则条件的匹配程度；
- `outcome_match`：规则效果与期望结果的匹配程度；
- `reliability`：规则历史成功率/支持度/预测误差；
- `cost`：执行代价、时间、风险。

选择是离散的：取 top-k 或 argmax；没有合适规则时回退到连续先验或 abstain。

### 2.2 组合与拆分

组合：

```text
低层规则序列 r1, r2, ..., rk
  → 在 held-out 真实片段上稳定达成高层效果 g
  → 收成一条高层 composite rule
```

拆分：

```text
一条规则在高误差/高方差条件下效果不稳定
  → 条件太宽
  → 按状态特征/阶段上下文拆分条件
```

组合和拆分都必须由**未见真实片段上的预测/达成效果**决定，而不是由训练集拟合度决定。

## 3. 当前系统对照

| 你的定义 | 当前代码 | 差距 |
|---|---|---|
| 离散规则库 | `EdgeBank` 的 typed edge | edge 不是规则：没有层级、目标条件、composite/children |
| 规则条件 | node mask / region / state vector | 没有显式条件谓词和阶段上下文 |
| 规则效果 | `mean_delta`、outcome | 没有“期望结果”的匹配 |
| 规则选择 | `edges_of` 过滤 + 连续 planner 打分 | 没有 goal-conditioned 离散检索 |
| 层级请求 | 无 | 没有 `TransitionRequest` / subgoal |
| 宏观/阶段/帧 | `NodeRegions` 是空间区域 | 没有层级语义 |
| 规则组合 | slot growth 的 control gate | 不是“低层序列满足高层效果”的组合门 |
| 规则学习 | 批量 edge 统计；local learner opt-in | 没有 create/update/split/compose/prune 生命周期 |

### 3.1 各组件定位

- `EdgeBank`：最接近 primitive rule store，但缺少条件、层级、目标匹配和 composite；
- `RidgeWorldModel`：全局连续先验/fallback，不是规则库；
- `FittedQ`：价值读出/规则打分先验，不是转移所有者；
- `TerminationModel`：规则终止效果/约束的一个头，不是独立转移系统；
- `NodeRegions` / `SlotNodeBank`：规则条件的状态因子和区域上下文；
- `Memory`：规则条件里的阶段信息/历史上下文；
- `Planner`：应该是规则选择器/展开器，而不是动作序列枚举器。

## 4. 当前设计流程的问题

### 4.1 学习侧和决策侧用了不同的转移负责人

```text
学习侧：RidgeWorldModel + EdgeBank 统计
决策侧：FittedQ（隐式转移）
局部侧：LocalTransitionLearner（opt-in）
终止侧：TerminationModel（opt-in）
```

学习侧在学显式 next-state，决策侧主要读隐式 Q。  
局部 edge 修正不会改变默认决策；Q 和 world model 冲突时没有可靠性仲裁。

### 4.2 没有目标条件检索

当前规则/边只能回答：

```text
当前状态 s，动作 a，平均会变成什么？
```

不能回答：

```text
当前状态 s，期望结果 g，应该选哪条规则？
```

所以 `EdgeBank` 只能作为效果统计，不能作为目标导向的规则选择器。

### 4.3 没有层级请求

当前 planner 是扁平的：

- Q 直接选动作；
- 或 world model rollout 选动作序列；
- 没有“宏观规则提出临时需求”的机制。

长程转移只能靠更长 horizon、更大 replay、更强全局 Q，而不是靠高层目标约束低层规则选择。

### 4.4 slot growth 解决的是状态因子，不是规则

`SlotNodeBank` 的增长是“发现新的状态坐标”。  
这可以改善规则的条件表示，但它不创建规则，也不解决规则检索。

### 4.5 local error correction 解决的是效果精度，不是规则选择

`LocalTransitionLearner` 让已有 edge 的 `mean_delta` 更准。  
它不决定当前该用哪条规则、规则之间如何竞争、高层需求如何下发。

### 4.6 edge-aware planner 的负结果说明什么

之前的 edge-aware planner 把 edge 当成“连续一步预测”，再和 Q blending。  
它没有离散规则选择、没有目标条件、没有层级。  
负结果否定的是这个具体实现，不是“规则转移”这个方向。

## 5. 需要新增的抽象

### 5.1 `Rule`

```text
Rule:
  id
  level: frame / stage / macro
  condition: 状态谓词（微观特征 + 宏观阶段）
  effect: 目标状态 / delta / 终止条件 / 约束
  primitive_action: 可选
  children: 可选（composite rule）
  reliability: support / success / error
  cost
```

约束：

- 条件和效果必须是通用的状态/结果表示，不能出现任务专用词汇；
- `level` 是通用层级标记，不是任务阶段名；
- `children` 是规则引用，不是任务动作序列。

当前参考实现是扁平 `State` 上的版本：`level` 只表示层级，`effect`
是同一个状态空间里的 target/delta。真正的长程规则需要把效果拆成：

```text
MacroRule:
  condition: s_macro (+ s_micro 摘要/事件)
  effect:    s_macro'
  requirement: s_micro target/constraint

FrameRule:
  condition: s_micro + 当前 requirement
  effect:    s_micro'
```

详见 1.4 和 12.1。

### 5.2 `RuleBank`

```text
RuleBank:
  add(rule)
  match(level, state) -> candidate rules
  retrieve(level, state, desired_outcome) -> ranked rules
  update(rule, real_outcome)
  compose(children) -> candidate rule
  split(rule, condition_refinement)
  prune()
```

规则库需要有索引，否则候选集随规则数量线性增长。

### 5.3 `TransitionRequest`

```text
TransitionRequest:
  level
  desired_outcome
  constraints
  deadline / horizon
  parent_rule
```

高层规则产生 request，低层规则消费 request。  
request 是“临时需求”，不是永久目标；它随高层规则的选择而出现和消失。

### 5.4 `RuleSelector`

```text
select(level, state, request) -> rule or fallback
```

选择逻辑：

1. 按条件和层级过滤候选；
2. 按期望结果匹配排序；
3. 按 reliability/cost 调整；
4. 取 top-k 或 argmax；
5. 没有合适规则时回退到连续先验或 abstain。

### 5.5 `RuleLearner`

生命周期：

```text
create  从真实高误差/新结果片段创建规则
update  用真实效果更新 effect/reliability
split   条件太宽、效果方差高时拆分
compose 低层序列稳定达成高层效果时组合
prune   低支持/低可靠/失效规则
```

### 5.6 `Hierarchy / Executor`

```text
Executor:
  step(level, state, request):
    rule = select(level, state, request)
    if rule is None:
      return fallback(level, state, request)
    if rule.primitive:
      outcome = execute(rule)
    else:
      subgoal = rule.effect
      outcome = step(level - 1, state, subgoal)
    learner.update(rule, outcome, request)
    return outcome
```

执行结果逐层上报；只有真实执行才写入规则/资格迹，imagined rollout 不写入。

## 6. 学习信号分工

| 层级 | 学习信号 | 更新对象 |
|---|---|---|
| 帧级 | next-state error | primitive rule 的 effect |
| 阶段级 | 子目标是否达成 | stage rule 的 reliability / children |
| 宏观级 | 宏观目标是否达成 | macro rule 的 reliability / composition |
| 选择层 | 选择后悔/成功率 | rule score / retrieval index |
| 组合层 | held-out 预测是否变好 | 是否把低层序列收成高层规则 |

原则：

- 每一层只消费本层可观测的局部量；
- 高层通过 request 影响低层，不直接改写低层 effect；
- 反馈沿层级回传，资格迹有界；
- 误差接近零的片段不创建/不修改规则；
- 只有真实发生、误差高的片段进入长期规则库。

## 7. 与现有组件的关系

不是推翻现有组件，而是重新定位：

- `EdgeBank` → primitive rule store 的原型；
- `RidgeWorldModel` → 没有规则匹配时的连续 fallback/先验；
- `FittedQ` → 规则打分/动作选择的 value readout；
- `TerminationModel` → 规则的终止效果/约束；
- `NodeRegions` / `SlotNodeBank` → 规则条件的节点/区域因子；
- `Memory` → 规则条件里的阶段信息/历史上下文；
- `Planner` → 规则选择器/展开器，而不是动作序列枚举器。

## 8. 最小实现路径

先做一个通用的两层 vertical slice，不要求一次实现完整宏观层。

### 8.1 帧级规则

- 条件：当前帧状态特征；
- 效果：下一帧状态 delta / terminal；
- 选择：按当前状态 + 目标匹配打分；
- 学习：真实高误差 transition 创建/修正规则；
- 验证：可预测 transition 不改规则；高误差只改相关规则；imagined 不写。

### 8.2 阶段级规则

- 条件：阶段上下文；
- 效果：阶段结果/子目标；
- children：帧级规则序列；
- 学习：只有低层序列在 held-out 真实片段上稳定达成阶段目标，才组合成阶段规则；
- 验证：组合后在未见片段上预测/达成不差于拆开。

### 8.3 请求与反馈

- 高层发出 `TransitionRequest`；
- 低层选择规则并执行；
- 反馈逐层上报；
- 选择失败/高误差时，优先修正规则条件或拆分规则，而不是全局调参。

### 8.4 对照基线

- 全局 ridge + Q；
- edge 连续预测 + Q；
- 离散规则选择 + 层级请求。

### 8.5 评估指标

- 规则检索准确率；
- held-out next-state/阶段结果预测；
- 宏观目标达成率；
- 样本效率；
- 规则数量和组合复杂度；
- 选择后悔/abstain 比例。

## 9. 风险与开放问题

1. **规则爆炸**：需要条件索引、层级限制、可靠性剪枝和效果共享。
2. **跨层信用分配**：需要每层资格迹和 outcome-based gating，不能只用全局 TD。
3. **条件表示**：条件应该是状态因子/区域/阶段上下文的通用谓词，不能是任务专用分支。
4. **效果表示**：目标状态、区域、终止条件、约束需要统一表示。
5. **层级边界**：宏观/阶段/帧的边界不能硬编码任务阶段，应该由预测/结果稳定性学习或配置。
6. **目标表示**：desired outcome 需要通用化，不能只为单个 toy 设计。
7. **非平稳性**：规则可靠性要随上下文变化，需要衰减/重新验证。
8. **探索**：新规则如何发现；何时拆分/组合；如何避免局部最优。
9. **fallback**：没有规则匹配时，回退到连续模型/Q；何时 abstain。
10. **默认栈**：所有新机制 opt-in，默认 `NodeBank + RBF + world lookahead` 不变。

## 10. 非目标

- 不为任何单个 toy 写专用规则或分支；
- 不把 slot growth 当作规则转移的验证；
- 不把 edge-aware continuous forecast 当作规则选择；
- 不一次性替换所有现有组件；
- 不把 experimental profile 设为默认；
- 不在未定义规则契约前继续增加 feature/edge 机制。

## 11. 下一步

1. 冻结 `Rule / RuleBank / TransitionRequest / RuleSelector` 契约；
2. 实现帧级 + 阶段级两层 vertical slice；
3. 在确定性小任务上验证规则检索、误差修正、组合门和 imagined safety；
4. 与全局 ridge + Q、edge 连续预测 + Q 做对照；
5. 通过 3-seed screen / 6-seed confirmation 后再讨论默认栈；
6. 之后再进入 memory/substrate 统一和尺度不变性。

## 12. 实现状态（2026-12-05）

第一层契约和两层 vertical slice 已落地为 `core/arch/rules.py`：

- `RuleCondition`：`AlwaysCondition`、`VectorCondition`、`ContextCondition`；
- `RuleEffect`：`target` / `delta` / `terminal` / `goal`，支持
  `desired_mask` 只比较关注的结果坐标；
- `Rule`：level、condition、effect、primitive action、children、
  support/success/error、cost；
- `RuleBank`：按 level 索引、capacity/eviction、match/retrieve、
  update、compose、split、prune、orphan composite 清理；
- `TransitionRequest`：level、desired、desired_mask、terminal/goal、
  context、deadline、parent_rule；
- `RuleSelector`：condition match × outcome match × reliability × cost，
  离散 top-k/argmax；
- `RuleExecutor`：primitive 执行；composite 把 effect 变成低层 request，
  按 duration/deadline 循环；`learn=False` 不写规则；
- `RuleLearner`：无匹配规则时按 condition factory 创建；匹配时更新
  reliability/effect；提供 `compose_if_better`、`split`、`prune`。

验证：

- 新增 13 条规则层测试，覆盖条件/效果、目标条件选择、
  desired_mask、reliability/cost、容量/剪枝、primitive 执行、
  imagined safety、composite 两层展开、规则创建/强化、组合门、
  `FixedGoal` 和 `RulePlanner` 的 goal-conditioned 计划/回退；
- `tests.test_architecture` 85/85 通过；
- 新增 `core/arch/rule_planner.py`：
  - `TransitionGoal` / `FixedGoal`：把期望结果变成根
    `TransitionRequest`；
  - `RulePlanner`：实现 `Planner` 接口，用规则层生成
    `Plan(actions, states)`，`learn=False` 不写规则；
  - 层级规划是 receding-horizon：计划只需达到当前宏规则的 effect，
    不要求一次计划满足最终 goal；执行第一个动作后重新规划；
  - 规则未匹配或选中规则 effect 未达到时回退到现有 Q/lookahead
    planner；
- 新增 `probes/architecture_rule_transition.py`：`StagedGate` probe
  （位置 + stage，过 gate 后反向回到原点），用真实 transition 学习
  帧级规则，手设两条阶段宏规则（stage 0 到 gate、stage 1 回原点），
  再用 `RulePlanner` 执行；
- 新增 `probes/architecture_rule_macro.py`：`CueGate` probe
  （位置 + stage + cue，过 gate 后按 cue 决定向左/右回终点）：
  - 帧级规则从真实 transition 学出，6/6 seeds 均为 24 条；
  - 从真实成功 stage 片段收集候选，用 `compose_if_better` +
    held-out 验证，6/6 seeds 均接受 4 条宏规则（2 stage × 2 cue），
    失败候选被拒绝；
  - 6-seed 结果：rule `1.000/4.00`、Q `0.742/6.07`、
    one-step lookahead `0.742/6.07`、edge `0.475/8.20`
    （success/mean steps）；
  - rule 6/6 seeds 成功；Q 3/6 seeds 达到 1.0，另 3 个 seeds 为
    `0.40/0.50/0.55`；rule 对 Q 是 3 胜 3 平 0 负，对 edge 是 6/6；
  - **严格改进只有 3/6，未达到 5/6 采纳门槛；非劣是 6/6**；
  - **解释边界**：规则层的数据预算高于 Q（约 1280 vs 900
    transitions），任务小且离散；这证明规则层和宏学习闭环在该任务上
    成立，不等于通用优越性，也不能据此改默认栈；
- probe 3-seed 早期结果：rule `1.000/4.00`、Q `1.000/4.00`、
  lookahead `0.667/6.67`（seed 2 失败）；每 seed 14 条帧规则、
  2 条复合规则；
- 任务对 Q 和规则层已饱和，不能据此声称规则层优于 Q；lookahead 的
  失败也只作为 one-step world lookahead 的不稳定信号；
- **边界**：帧级规则和宏规则都已经从真实片段学出；但 held-out
  验证仍是小样本、离散任务，宏规则条件仍由 segmenter 提供
  `(stage, cue)` 键，不是完全无监督发现；
- 新增 1 条 receding-horizon 测试，`tests.test_architecture`
  86/86 通过；
- 尚未接入 `System`/factory，默认栈不变。

### 12.1 概念修正：当前宏规则还不是长程状态转移

当前实现的 `Rule` 仍建立在同一个扁平 `State` 上，`level` 只是
层级标签。probe 中的宏规则是：

- `condition = (stage, cue)`；
- `effect = gate/goal 的帧状态目标`；
- `children = 帧规则 ID`；
- `duration = segment 长度`。

执行时，宏规则的 `effect` 变成低层
`TransitionRequest(desired=帧目标)`，低层重新选择帧规则；
`children` 不会被逐条重放。

因此它是：

- **学习上**：帧片段合并；
- **执行上**：option-like 长程子目标；
- **不是**：`s_macro → s_macro'` 的长程状态转移。

CueGate 的 `stage` 目前还是从 position 推导出来的，不是独立的、
持久的长程状态变量。所以当前 6-seed 结果验证的是
“帧规则学习 + 宏组合门 + 层级子目标执行”，不是
“长程状态层转移”。

真正的长程状态转移需要：

1. 显式 `MacroState` / `MicroState`，而不是扁平 `State` + level 标签；
2. `MacroRule.effect = s_macro'`，`requirement` 单独表示帧级投影；
3. 宏规则从真实 `s_macro → s_macro'` 跳变学习，而不是任意帧片段；
4. `children` 只作为执行证据/option policy prior，不是规则定义；
5. CueGate 的 stage/goal alignment 变成持久宏状态，而不是
   position 阈值。

这些是下一步的契约修改，不是继续加 probe。

下一步：

1. 先改状态与规则契约：`MacroState` / `MicroState`、
   `MacroRule.effect` / `requirement`、`FrameRule.effect`；
2. 把 CueGate 改成显式持久宏状态（phase/active goal/alignment）；
3. 从真实宏状态跳变学习宏规则，再验证帧级 requirement；
4. 匹配 rule 与 Q 的数据预算，换非离散记忆型任务；
5. 继续用 edge 连续预测 + Q 作为对照；
6. 再决定是否把 `RuleExecutor` / `RulePlanner` 作为 opt-in planner
   接入 `System`。

更新（2026-12-05）：

- Phase A 已落地：`RuleEffect.indices`、`Rule.requirement`、
  executor 的“先 requirement、后宏 effect”、learner 的
  `effect_indices`；`probes/architecture_layered_state.py` 用持久
  `phase/goal/alignment/cue` 宏状态验证了真实 `s_macro → s_macro'`
  跳变学习（6/6 seeds 4/4 宏规则通过 held-out 验证）。
- Phase B v0（多 horizon 线性预测 + k-means 学宏状态）是负结果：
  cluster purity vs hidden `(phase, goal)` 仅 `0.62–0.71`，
  rule planner success `0.00`，Q 用同一宏状态 `0.40/0.50/1.00`。
  说明宏特征/事件分段是瓶颈，不能直接用于离散宏规则。
- 下一步先做 Phase B v1：慢特征、change-point 事件检测、
  VQ/persistence，并先评估 cluster purity / 宏事件对齐率 / 宏转移
  预测，过门后再接规则层。

## 13. 双向特征搜索

### 13.1 目标

所有层级的规划都应同时进行两种搜索，并在可达的中间状态上会合：

- 正向搜索：从当前已激活的状态特征出发，沿实际学习的动作条件转移展开，估计后续特征、阶段、代价和不确定度。
- 反向搜索：从期望结果及其组成特征出发，沿学习到的组合依赖和转移前驱关系回溯，找出可替代的前置特征集合及其支持度。

两种搜索共享特征与转移表示。它们作用于帧、阶段或更高层时只改变时间尺度和聚合范围，不更改规则语义。任务适配层只提供原生观测、动作和真实反馈，不提供任务命名的特征捷径。

### 13.2 特征与组合关系

搜索图维护以下数据：

    Feature
      id, activation, temporal_scope, confidence, provenance

    Composition
      target_feature <- (source_feature_1, ..., source_feature_n)
      support, precision, context, temporal_scope

    Transition
      (source_feature_set, action_or_rule) -> destination_feature_set
      support, success, cost, duration, context

特征提取分为两个互相衔接的过程：

1. 静态组合：对同一时刻提取到的节点、关系和派生量做共现/组合，提出高阶特征候选。组合候选先进入影子统计，须在独立轨迹上有增量预测信息后才进入可用索引。
2. 时间转移：只用真实相邻观测学习已提交的前驱到后继；想象分支只能查询模型，不更新支持、可靠度或信用。

组成关系与时间转移要分开存储。例如“终点特征由多个同时条件组成”是组成边，“当前特征经某动作转成前置特征”是时间边。二者不能压成一个无类型的共现权重。

### 13.3 双向展开与会合

给定当前特征分布 p0、终点特征目标 G、展开深度 H 和预算 B：

1. 将终点需求按受支持的 Composition 展开为若干前置特征集合。每个集合保留逻辑条件、可靠度、代价和证据来源。
2. 从 p0 正向展开受支持的 Transition，保留逐步候选分布、累积代价、路径和置信度。
3. 正向候选与反向前沿在相同的特征/阶段表示上会合，生成满足路径前缀、目标进展、支持度及风险约束的路径候选。
4. 对未匹配特征、低支持关系和范围外输入显式保留未知概率；按证据不足而降低置信或停止展开，不把未知当作可达。
5. 将会合路径转换为短程需求。低层评价当前动作的预测后继能否进入至少一条受支持的前沿，以及该动作降低了多少到目标的预期剩余代价。
6. 每次提交真实动作后重算当前激活特征，并按有限预算滚动规划；未提交的 imagined transitions 不写入学习数据。

推荐路径效用为：

    U(path) =
        goal_value * P(reach goal | path)
      - transition_cost(path)
      - risk(path)
      - uncertainty_penalty(path)

P(reach goal | path) 由沿路径转移可靠度和目标/组合匹配校准得到。单层局部增益不能独立冒充终点成功率。确定性实验可用支持度校准的经验概率，部分可观测任务需传播状态/特征分布。

### 13.4 反馈与信用

每次真实提交记录一个有界 episode-local decision trace：

    goal feature
      -> selected composition and predecessor features
      -> forward/backward meeting nodes
      -> considered and selected rules/actions
      -> predicted outcome, confidence, cost
      -> observed features and native outcome

得到终点、未到达、负反馈或轨迹被截断后，按实际证据结算：

- 终点预测误差更新被测试的目标/组合及前驱转移可靠度。
- 状态预测误差更新实际来源与目标特征之间的转移效果。
- 已提交的动作规则按有界资格迹分摊延迟信用，按时间距离、路径归属与预测因果支持递减。
- 未执行动作、未观测路径以及仅由想象产生的节点不获得正负信用。
- censored/外部中止样本不当作目标失败，单独记录未知结局。

意外度只由校准后的预测概率确定，例如 -log(max(p_observed, epsilon))，再通过有界单调函数影响学习率。不要直接指数放大原始 reward/pain，以免量纲和极端值造成不稳定。成功/失败的信用沿其实际依赖路径传播，不扩大到整段历史中的无关节点。

### 13.5 跨层契约

    MacroGoal(feature set)
      -> bidirectional search over macro transitions
      -> StageDemand(required feature set, confidence, deadline)
      -> bidirectional search over stage transitions
      -> FrameDemand(required feature set, confidence, deadline)
      -> primitive rule selection

各层调用同一 FeatureGraph 与搜索契约，提交的数据附带 level/scope。子层完成、超时或预测被真实观测推翻时，父层按其 goal trace 更新并决定继续、替换目标或 abstain。父层信号应能改变同一短程候选池的估值，不能只影响 beam retention；主指标同时记录目标预测校准、会合覆盖、候选排序变化、目标到达和副作用。

### 13.6 垂直切片计划

1. 契约与只读索引：新增 typed FeatureComposition、FeatureTransition、FeatureFrontier、SearchTrace。从现有规则和节点转移构建索引，先只读，不改默认行为。
2. 单层 bidirectional probe：用真实留出轨迹，固定起点和终点特征，记录前向/后向前沿、会合点、未匹配比例、概率校准、搜索开销。对照 forward-only 和 backward-only，并使用打乱转移的负对照。
3. 价值到动作的闭环：固定候选动作与世界模型，让双向路径效用只改变候选估值；在未参与规则学习的轨迹上比较候选排序、实际终点命中、代价和风险。记录每个分数变化的完整证据路径。
4. 延迟反馈：在单独运行中只对真实提交路径结算信用；用惊喜/反馈相反的配对轨迹验证正负方向、信用边界和下次决策变化。不得用同一批轨迹同时拟合前驱索引和宣称泛化收益。
5. 层间传播：先阶段到帧，再评估宏观到阶段。用相同候选、相同预算和任务无关表示；只有各阶段独立过门才接入 System。

验收每一步必须保存足够复现的逐决策轨迹：起点特征、反向组成展开、正向转移展开、交点、分数分项、候选顺序、提交动作、真实特征、反馈与实际更新。收益指标不能替代这份机制轨迹。

### 13.7 首轮边界

当前 StageGuidance 将需求表示为一个指定帧目标的距离增益，尚未实现从终点特征反向查组合和前驱索引。CueGate 的有序 waypoint 结果只说明目标需求可以改变底层动作，不能作为双向特征搜索的验收结果。首轮应先实现显式特征图与单层会合，不从已有的 CueGate 成绩推断长程预测已具备。
