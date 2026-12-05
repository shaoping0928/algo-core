# Runtime wiring audit and next phase

日期：2026-12-05  
范围：`core/arch` 的端到端运行流程，不评价单个 toy 的指标优劣。

## 0. 结论

当前组件的契约已经比较完整，世界模型、Q、edge/region 统计也都从数据学习；
但运行时仍然是：

```text
collect -> batch fit -> evaluate
```

而不是框架设想的：

```text
predict -> error -> eligibility trace -> local correction
-> consolidate -> choose decision source
```

因此最近 slot growth 的正结果只能说明“结构增长机制在特定结构上可用”，
不能说明预测误差闭环已经跑通。下一阶段应先修运行接线，而不是继续增加
node/feature/edge 机制。

## 1. 框架原本的运行流程

外层是十段流程：

```text
输入 -> 节点 -> 记忆 -> 特征 -> 转移 -> 规则 -> 策略 -> 预知 -> 执行 -> 反馈
```

真正的学习核心是里面的修正回路：

1. 在真实下一步到来前，用当前转移图预测下一状态。
2. 真实状态到来后，计算 `next_state - predicted_state`。
3. 资格迹标出刚刚参与这次预测的节点/边。
4. 只沿这些痕迹回传误差；误差接近零时不更新。
5. 只有真实发生、误差高的片段进入长期结构；rollout 不写入。
6. 组合/增长只有在未见的真实片段上改善预测时才保留。
7. Q 读取和模型 lookahead 并行；按近期预测可靠性选择来源，不可靠则
   abstain。

`docs/learning-alignment.md` 的关键要求是：节点关联图、转移、记忆、决策反馈
应共用同一套节点/边底座；记忆是同一底座上的快/中/慢时间尺度，而不是旁边
另外挂一个 memory 向量。

## 2. 当前代码的实际运行流程

`System.run()` 是轮级批量循环：

```text
Round r:
  collect_round()
    env.reset; encoder.reset; memory.reset/update
    for t:
      state = encoder.encode(obs, history) + memory.vector()
      node_bank.annotate(state)        # node mask / slot candidate stats
      action = epsilon_greedy(planner)
      predicted = world.predict(...)    # only for predictive memory
      next_obs, signal, done = env.step(action)
      memory.correct/update
      Transition(obs, action, next_obs, signal, prediction_error)
      encoder.observe(transition)

  replay.extend/trim -> training
  optional slot growth
  fit()
    encode_transitions():
      reset encoder/memory per episode
      state / next_state
      node_error = |predicted - next_state|
      NodeRegions.observe
      EdgeBank.observe_state_transition
    world.fit(encoded)                  # ridge batch
    value.fit(encoded)                  # FittedQ batch
  evaluate()
    greedy policy rollout
```

实际结果：

- 世界模型不是在线按 `prediction_error` 修正，而是每轮 ridge 批量拟合；
- 节点/边不是每步局部修正，而是在 `encode_transitions` 中批量统计；
- `prediction_error` 主要服务 `BeliefFilter`，或者只被存进 transition；
- 没有 eligibility trace，也没有“只更新参与预测的边”；
- slot growth 是轮级结构适配，不是预测误差驱动的巩固；
- association edge 仍按共现更新，和预测误差无关；
- memory 是独立向量，不是同一节点/边底座上的快/中/慢痕迹；
- 决策固定选择 Q 或 lookahead，没有来源可靠性门。

## 3. 十段流程对照

| 阶段 | 框架意图 | 当前实现 | 差距 |
|---|---|---|---|
| 输入 | 观测进入系统 | `env.reset/step` | 基本接通 |
| 节点 | 单值节点、局部区域、关联 | `Node/SlotNodeBank/NodeRegions` | 关联 recall 缺失 |
| 记忆 | 同一底座上的快/中/慢痕迹 | `WindowMemory/BeliefFilter` 独立向量 | 结构上是旁路 |
| 特征 | 从节点/边读出可学习特征 | RBF/quadratic；`NodeFeatureMap` 手工特征 | feature 路径已关闭 |
| 转移 | 学 next-state，误差回传 | ridge 批量拟合；`EdgeBank` 统计 | 没有在线误差修正 |
| 规则 | 风险、终止、约束 | `RiskAwareQPlanner`/outcome；`TerminationModel` 未接线 | 规则分散 |
| 策略 | Q 或模型，按可靠性选择 | Q/one-step lookahead | 没有 source abstain |
| 预知 | 多步预测、rollout | 默认 one-step；`RolloutPlanner` 只在 MC 栈 | 长程未接线 |
| 执行 | 真实动作 | `env.step` | 接通 |
| 反馈 | 误差沿痕迹局部修正 | 存 transition / batch fit | 核心缺口 |

## 4. 当前的接线问题

### P0-1：评估轨迹污染 slot growth 统计

`SlotNodeBank.annotate()` 每次调用都会更新 inactive slot 的候选统计；
`System.evaluate()` 也会调用 `state()`，因此评估状态进入 candidate stats。

最小复现：

```text
evaluate 前 candidate count = 0
evaluate 2 个 world 后 count = 4
```

影响：

- growth 由训练 + 评估混合分布决定；
- 独立 confirmation 的策略分布会反过来影响下一轮 growth；
- slot 结果不是干净的训练数据决策。

修复方向：把 candidate tracking 从 `annotate` 的隐式副作用改成显式训练数据
接口，或在 evaluate 中关闭 tracking。

### P0-2：预测误差没有驱动局部修正

当前：

```text
prediction_error -> stored / belief correction
world model -> per-round ridge fit
edge/node -> batch statistics in encode_transitions
```

框架要求：

```text
prediction_error -> eligibility trace -> local edge/node update
```

这是运行时最核心的缺口。

### P0-3：horizon / termination / objective 未统一

- `SystemConfig.horizon` 只被 `build_reference_system()` 的
  `RolloutPlanner` 使用；
- `build_reference_q_system()` 的 `lookahead=True` 是 one-step
  `RiskAwareQPlanner`；
- `TerminationModel` 只导出和测试，没有进入 factory/loop/planner；
- Q `risk_weight`、planner `risk_weight`、`ScalarObjective`、world outcome
  各自独立。

结果：框架的“预知”和“规则”阶段没有形成一条统一决策链。

### P1-1：history 是死通道

`System` 构造 action history 并传给 encoder/world/planner，但：

- `IdentityEncoder.encode()` 忽略 history；
- `RidgeWorldModel._features()` 只使用 state + action + bias；
- Q/one-step planner 不使用 history。

当前历史信息完全依赖 memory 通道；`max_history` 在 reference stack 中无效。

### P1-2：`Encoder.fit` 从未被调用

`Encoder` 契约有 `fit(transitions)`，但 `System.fit()` 只调用
`world.fit`、`value.fit`。`collect_round()` 只调用 `encoder.observe`。
学习的 encoder 无法按轮 batch fit。

### P1-3：Value/Planner 协议不完整

- `ValueModel` 只有 `fit` / `intensities`，但 Q planner 依赖
  `hasattr(value, "q_values")`；
- `WorldModel` 协议没有 `predict_signal` / `outcomes`；
- `TerminationModel` 不在任何接口契约中。

组件替换仍依赖 duck typing。

### P1-4：observed mask 与 encoder 宽度没有统一 invariant

`SlotNodeBank` 可以 mask 部分 observed slot；predictive memory 下
`_predicted_observed` 数量可能与 `encoder.dim` 不一致，导致
`BeliefFilter.correct` 契约冲突。当前 probe 多用非 predictive memory 绕过。

### P1-5：绝对尺度阈值

`NodeRegions.birth_distance`、`birth_error`、slot `min_variance`、
`min_diff` 都是绝对数值。不同坐标尺度下，同一机制行为不同。通用学习系统
需要相对 running scale 或由 held-out gate 选择。

### P2：experimental profile 仍在 core

`build_slot_growth_system()` 的默认值：

```text
quadratic / replay 1500 / start_round 1 / top_groups 8 / post_validate
```

是实验预算/调参结果，不是通用规则。应明确标记为 experimental profile，
不应作为默认能力。

## 5. 当前证据状态

- `tests.test_architecture`：72/72 通过；
- Phase 1 完成：growth candidate stats 已与 evaluation 隔离；独立 seed base
  `40000`/`50000` 的 12-seed × 100-world 复核与修复前一致，
  MultiCue `0.485/0.951/0.766`、RegimeBandit `0.497/1.000/1.000`，
  control vs none 均 `12/0/0`；
- Phase 2 完成（机制）：局部预测误差修正 opt-in；LineWalk 误差
  `0.297 -> 0.031`，PointMass 保持有限；
- Phase 3 完成 horizon/termination 接线：默认仍 one-step；PointMassGoal
  3-seed reduced screen 中 H3 均值高于 H1，但只有 1/3 seed 成功，未采纳；
- MultiCue / RegimeBandit 的 slot growth 有独立确认收益；
- CueWalk 中等收益；CueDelay delay=5 不稳定；PointMassGoal 连续控制
  仍为负结果；
- 默认仍是 legacy `NodeBank + RBF + world lookahead`；
- slot growth、local error correction、multi-step planner 均 opt-in。

## 6. 下一阶段编码计划

原则：

- 只做通用机制，不为单个 toy 加分支或特判；
- 新机制 opt-in，默认栈不动；
- 每个阶段先写最小回归测试，再跑跨任务确认；
- 评估/训练/结构增长的数据源必须分离；
- 不把 selection world 的指标当确认结果。

### Phase 1：测量与状态增长隔离

目标：growth candidate stats 只来自训练数据。

任务：

1. 把 slot candidate tracking 从 `SlotNodeBank.annotate()` 的隐式副作用中
   拆出，改成显式接口，例如：
   - `SlotNodeBank.track_candidates(state)`；
   - 只在训练 `encode_transitions` / collect 时调用；
   - `System.evaluate()` 不调用。
2. 避免 gate encode 与 fit encode 对同一训练 transition 重复计数。
3. 增加测试：
   - evaluate 前后 candidate count 不变；
   - 训练 encoding 仍然更新；
   - 同一 replay row 不重复计数。
4. 重跑 MultiCue / RegimeBandit 的 12-seed independent confirmation。

验收：

- candidate stats 与 evaluation 完全隔离；
- 现有 58 条测试通过；
- confirmation 结论保持或明确记录变化。

完成情况（2026-12-05）：

- `SlotNodeBank.annotate()` 已变为无副作用，新增显式
  `track_candidates(state)`；
- `System` 只在训练路径跟踪，按 `(episode, step, role)` 去重
  （`state` 与 `next_state` 各一次），`begin_training_round()` 按轮重置；
- `evaluate`、gate 候选组重编码、imagined 状态均不更新统计；
- 新增 4 条回归测试，`tests.test_architecture` 62/62 通过；
- 独立 seed base 40000/50000 的 12-seed × 100-world 复核与修复前一致：
  MultiCue `0.485/0.951/0.766`，RegimeBandit `0.497/1.000/1.000`，
  control vs none 均 `12/0/0`。

### Phase 2：最小预测误差局部修正回路

目标：实现一个可测试的 vertical slice，不要求替换整个 world model。

任务：

1. 在真实 transition 上计算 `prediction_error`（已有 `StateTransition`
   字段）。
2. 为 edge/node 增加有界 eligibility trace（真实 transition 才写入）。
3. 只在误差超过阈值时更新参与预测的 edge/node；误差接近零不更新。
4. 保证 imagined rollout 不写入 trace/edge。
5. 增加确定性测试：
   - 可预测 transition -> 相关边不变；
   - 高误差 transition -> 相关边改变，无关边不变；
   - imagined rollout -> 图不变。
6. 先在 `LineWalk`/`PointMass` 的确定性小样本上验证。

验收：

- 局部修正规则可单独测试；
- 不影响默认 batch 栈；
- 有明确的 trace 上界/遗忘机制。

完成情况（2026-12-05）：

- 新增 `core/arch/local_error.py`：
  - `EligibilityTrace`：有界（`max_items`）、指数衰减、最小权重裁剪；
  - `LocalTransitionLearner`：active source 沿 `action` edge 预测下一状态，
    真实预测写入 trace；
- 误差超过阈值时，只修正本次预测参与的 `source -> target` edge；
  `EdgeBank.correct_transition` 用 delta 规则更新 `mean_delta`，
  `support` 记录修正次数；
- `real=False` 的 imagined prediction 不写 trace/edge；
- `SystemConfig.local_error_correction` opt-in，默认关闭；开启时
  `collect_round` 在线学习，`encode_transitions` 跳过 batch edge 统计，
  避免同一 edge bank 混用两种更新；
- 新增 5 条回归测试，`tests.test_architecture` 67/67 通过；
- 小样本 probe：LineWalk error `0.297 -> 0.031`（阈值 `0.05` 以下停止），
  PointMass `max 0.0285` 且有限；报告
  `results/architecture_local_error.json`（忽略）。

### Phase 3：horizon / termination / objective 接线

目标：让“预知”和“规则”进入同一条决策链。

任务：

1. 把 `horizon` 传入 Q 栈：
   - 扩展现有 `RolloutPlanner` 或在 `RiskAwareQPlanner` 上增加多步；
   - 不做 task-specific planner。
2. 将 `TerminationModel`/outcome head 接入 opt-in planner 路径。
3. 统一 objective 的 risk/goal/done 输入，避免 Q、planner、outcome 三套
   权重。
4. 在 LineWalk/PointMassGoal 上比较 1/3/6-step，记录预测误差和 return。

验收：

- `horizon>1` 确实影响 planner；
- termination 预测可被 planner 消费；
- 默认配置不变。

完成情况（2026-12-05，horizon/termination 机制完成）：

- `RiskAwareQPlanner` 新增 `horizon` 与 `termination`：
  - `horizon=1` 保持原 one-step 公式；
  - `horizon>1` 用 greedy Q 在 world model 中 rollout，terminal Q 作为
    bootstrap；
  - `TerminationModel` 的 done/pain/goal 概率可替代一步 outcome head，
    参与 veto 与终止 bootstrap 抑制；
- `SystemConfig.multi_step_planner` opt-in，默认 False；
  `build_reference_q_system(lookahead=True)` 默认仍向 planner 传
  `horizon=1`，默认栈与现有 experimental profile 不变；
- `termination=True` 构建 `TerminationModel`，`System.fit` 训练它并传给
  planner；post-growth rollback 恢复 termination；
- 新增 5 条测试，`tests.test_architecture` 72/72 通过；
- 3-seed screen（每 seed 10 world）：
  - LineWalk / CueDelay 在 1/3/6 均饱和 `1.0`；
  - PointMassGoal reduced budget：H1 `0.067/0.500/5.829`、
    H3 `0.233/0.333/10.684`、H6 `0.000/0.733/4.214`
    （success/pain/return）；
  - H3 只有 1/3 seed 成功，不能作为采纳证据；多步 planner 保持
    opt-in，采纳前需要 6-seed 确认 `≥5/6` 同向。
- 仍未完成：Q risk、planner risk、`ScalarObjective` 的权重仍分散，
  “统一 objective” 留到下一小步。

### Phase 4：memory 与 substrate 统一

目标：把 memory 从旁路向量逐步收敛到同一节点/边底座的时间尺度。

任务：

1. 明确快/中/慢三档在 node/edge 上的表示；
2. 先实现慢状态的 write/keep gate；
3. 保留 `WindowMemory/BeliefFilter` 作为兼容实现；
4. 验证 memory 统一不会破坏现有 belief/控制。

### Phase 5：尺度不变性

目标：去掉绝对阈值依赖。

任务：

1. 为每个 node 维护 running scale；
2. region/slot/local-error 阈值改为相对尺度；
3. 同一配置跨不同坐标范围的 toy 验证；
4. 不引入任务特定单位。

## 7. 非目标

- 不再增加静态 node/region/edge 特征组；
- 不再把 cross-node edge 当 planner 替代品；
- 不把 slot-growth profile 设为默认；
- 不为 CueWalk/CueDelay/MultiCue/Regime 写专用分支；
- 不在未修评估污染前继续用 growth 指标做采纳决策。

## 8. 下一步

优先开始 Phase 1，然后 Phase 2。

Phase 1 是测量正确性，Phase 2 是框架核心回路。  
只有这两个完成后，才值得继续讨论 slot growth、node feature 或默认 profile。
