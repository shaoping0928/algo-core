# 当前状态、配置与机制说明

<a id="runtime-attention"></a>
## 2026-12-24　追踪注意过程与启用注意摘要

默认关闭。下面的配置在已有系统上启用旁路追踪。将 `feedback` 改为 `True` 后，决策器还可以从当前变化、已兑现的预测偏差和先前操作结果中学习条件。

```python
from core.arch import AdaptiveRuntime, AttentionConfig

attention = AttentionConfig(width=8, capacity=256, feedback=False)
runtime = AdaptiveRuntime(attention=attention)
system.enable_action_decisions(runtime)
rows = system.collect_round(32)
for row in rows:
    decision = row.info.get("action_decision")
    if decision:
        print(row.episode, row.step, decision["attention"]["nominations"])
```

`width` 限制原生提名数量和习得依赖的记录样本量。已学规则仍可读取名单之外的节点。`capacity` 控制保留多少个名称的历史基线和长期平均的时间尺度，独立于运行器的经验容量。当前仍会扫描已展开的标量输入。

需要逐步回查时，创建系统时使用 `SystemConfig(experience_tree=True, provenance="attention")`。用 `system.experience_tree.provenance.events(row.info["fact_ref"].index)` 取得收据，查看 `runtime` 路径下的 `details["attention"]`。行动和训练要分别创建运行器。参见[记录字段与对照实验](attention-audit-2026-12-24.md)。

## 2026-12-24　自主选择训练对象和经验

```python
from core.arch import AdaptiveRuntime

system.enable_training_decisions(AdaptiveRuntime(budget=3, cost=.05, seed=0))
history = system.run()
decisions = [row["training_decision"] for row in history]
system.enable_training_decisions(None)
```

默认关闭。只影响 `run()` 的训练安排，直接调用 `fit()` 保持原义。可以同时开启下方的行动决策，两个入口使用各自的运行器实例。训练决策读取已发生的行动统计，后续行动可读到 `training.selected.*` 和 `training.cost`。旧运行器检查点仍可用于原入口，动态绑定需要包含 `call` 的新运行器。

默认效用为下一批新经验的每步平均净信号。可通过 `enable_training_decisions(runtime, score=fn)` 传入返回有限实数的评分函数，参数是下一批新采集记录的独立副本。运行器另计操作费。评估结果不参与结算。没有后续证据时 `utility` 和 `feedback_round` 留空。

按轮查看 `training_decision` 的 `targets`、`sources`、`spans` 和 `steps`。启用来源记录后，已结算的训练选择还可用 `system.training_provenance.events(decision["receipt"][1])` 查看当时的节点、各选项的估计和真实帧地址。该日志按次运行创建。参见[实验、复现及限制](adaptive-training-2026-12-24.md)。

## 2026-12-24　按需使用旧规划和自主学习

新模式默认关闭。在已有系统上只需挂载一个自适应运行器。

```python
from core.arch import AdaptiveRuntime

runtime = AdaptiveRuntime(budget=3, cost=.05, exploration=.15, capacity=256, window=32)
system.enable_action_decisions(runtime)
```

与下方第一版共用挂载接口。传入 `AdaptiveRuntime` 时，先由运行器决定是否调用原策略，不要求配置观察列或提供专用学习算子。输入动态登记为节点，实际选择接受一次真实反馈。训练行的 `action_decision.plan_called` 记录原策略是否执行，未调用时 `initial` 为空。评估详情中的 `direct` 和 `plan_calls` 统计两种路径。没有既往决策经验时，默认使用可调用的原策略。传入 `None` 恢复原入口。

操作过程和选择依据可通过下方 P0 记录查看。详见[架构变化、复现与已知限制](adaptive-runtime-2026-12-24.md)。该模式仍在实验，控制任务可能明显退化。

<a id="decision-runtime"></a>

## 2026-12-24　可选的连续操作与动作修订

构建系统后调用 `system.enable_action_decisions(runtime)`，传入 `None` 可卸载。默认关闭。每个决策流使用自己的 `DecisionRuntime`。现有策略先给出动作，运行器可保留或修改。主动探询优先，内部控制复核保持独立，普通评估冻结运行器。训练只对已提交的真实动作结算一次当前步的 `dopamine - pain`。操作计价单列，环境得分保持原定义。

训练轨迹见 `row.info["action_decision"]`。开启下方来源记录后，可从实际动作沿 `runtime` 记录回查初答、操作版本、候选估值、成本和结果。显式启用 `feedback=True` 后，上次已结算的样本跨回合保留，冻结评估期间不推进。需要独立的新流时挂载新实例。[接口、边界和实验](decision-runtime-2026-12-24.md)。

<a id="operation-provenance"></a>

## 2026-12-24　经验与操作的来源引用

日志默认关闭。给每条独立事实流选择唯一名称。主机使用已有经历树，独立查询使用自己的控制器。两种配置按所在入口选择。

```python
from core.arch import InternalControlConfig, SystemConfig

host_config = SystemConfig(experience_tree=True, provenance="host-run-1", provenance_capacity=256)
query_control = InternalControlConfig(provenance="queries-run-1", log_capacity=256)
```

将 `query_control` 传入 `DiscoveryConfig(control=query_control)` 即可为独立指针控制器开启记录。单独开启记录不会自动启用条件研究或反省。主机通过 `system.experience_tree.provenance` 查询，独立查询通过最新的 `model.rules.internal_control.provenance` 查询。两者同时配置时，阶段查询优先归入主机帧，避免重复发布。

主机日志容量按帧计，独立查询日志容量按已结算题数计。两者都支持 `events(index)`、`get(ref)`、`status(ref)` 和 `users(ref)`。经历树保存时一并保存窗口内的来源记录。详见[实例与复现](operation-provenance-2026-12-24.md#6-使用与复现)。

<a id="node-reasoning-config"></a>

## 2026-12-24　记忆读取和节点关联传播

`SystemConfig.node_reasoning` 默认为 `None`。下面是[连续控制四组对照](node-passive.md)的全开配置。复现其余三组时只切换 `passive_inputs` 和 `association_spread`，保留自适应感知和路径探索。

```python
from core.arch import NodeReasoningConfig, SystemConfig

config = SystemConfig(node_reasoning=NodeReasoningConfig(
    internal_sensing="adaptive",
    sequence_exploration=True,
    passive_inputs=True,
    association_spread=True,
    spread_limit=32,
))
```

| 配置项 | 默认值 | 作用 |
|---|---|---|
| `passive_inputs` | `False` | 提供目标和操作数的节点活动、同局与阶段运动摘要、已有电路快照。无同局历史时禁用历史读取。 |
| `association_spread` | `False` | 在活跃观测节点之间按关联边同步传播一跳。没有可用边时不产生传播信号。 |
| `spread_limit` | `32` | 每帧所有规则合计的访边上限，每个目标最多 4 条入边。 |
| `budget` | `3` | 每条规则单次决策的读取和计算次数上限，停止不消耗预算。 |

规则只更改影子预测。模型拟合后，调用 `system.evaluate(worlds=8, details=True)`，在返回结果的 `node_reasoning` 中查看影子 `mse` 与正式预测 `baseline_mse`。上述配置还会报告 `operations`、`empty_reads`、`passive_links` 等计数。操作计数不包含传播或候选验证，比较总开销时需另计耗时。

<a id="sequential-config"></a>

## 2026-12-23　连续内部决策与精算预算

[`DemandPredictor`](../core/arch/demand_prediction.py) 的 `sequential_cost=None` 保留原有按需精算流程。设为非负数即可启用连续选择，包括零成本。以下示例可直接运行。

```python
from core.arch import DemandPredictor, OutcomeQuery

query = OutcomeQuery("positive", ("x",), lambda x: x > 0)
model = DemandPredictor([query], sequential_cost=.05, seed=41)
coarse = {"x": {"lo": -1, "hi": 1}}
fine = {"x": lambda: {"sensor": 1}}
report = model.predict(coarse, refine=fine, budget=1, learn=True)
feedback = model.settle({"x": 1})
print(report.answers, [s.action.kind for s in report.trace.steps])
print([row.signal for row in feedback.transitions])
```

- `budget` 限制本次精算的调用次数。每次精算消耗一单位预算，停止免费。粗读和已验证的直接回答沿用原有入口。
- `learn=True` 时先试未见动作，之后默认探索概率为 0.15。每次学习请求用 `settle(observed)` 结算，或用 `cancel()` 放弃反馈。默认效用取各问得分均值，答对 +1、答错 −1、弃答 0。传入 `utility` 可指定扣除操作成本前的实测效用。
- 冻结时省略 `learn`，完全未见的状态会停止。检查 `report.trace.steps[-1].reason` 可区分按估值停止、从未见过、预算用完或无操作可选。
- 其他宿主可直接使用 [`SequentialDecisionPolicy`](../core/arch/sequential_decision.py) 的 `run(observe, execute, budget=...)`。它依赖宿主给出的离散读数和合法操作，尚未替换主循环的规则池管理。详见[实验边界与逐步轨迹](sequential-internal-decisions-2026-12-23.md)。

## 2026-12-23　规则保留、决策改良与评价时机

`PointerSearchConfig.discovery`、`DiscoveryConfig.retention` 和 `RetentionConfig.evaluation` 都默认为 `None`。下面的配置开启即时换规和延迟复核，允许已验证的条件改写即时选择，并让系统学习该用多长的观察窗口给改进器反馈。

```python
from core.arch import (
    DiscoveryConfig, EvaluationConfig, InternalControlConfig,
    PointerSearchConfig, RetentionConfig,
)

retention = RetentionConfig(
    mode="live", horizon=8, defer=True, exploration=0.0,
    improvement="live",
    evaluation=EvaluationConfig(
        mode="live", ages=(2, 4, 8, 16), followup=8, background=True,
    ),
)
search = PointerSearchConfig(
    max_hops=1, evaluation="incremental",
    discovery=DiscoveryConfig(control=InternalControlConfig(), retention=retention),
)
```

将 `search` 传给 `ReferenceRuleController(path_search=search)`，或在阶段回忆宿主中使用 `StageRecallConfig(search=search)`。示例只配置决策流程。完整探针另设规则池容量、原始算子、训练流和预热检查点，见[复现命令](feedback-timing-2026-12-23.md#复现)。

| 配置 | 作用 |
| --- | --- |
| `RetentionConfig.mode` | 默认 `"shadow"` 只比较。`"live"` 在预热完成后允许实际干预。 |
| `horizon` | 默认 16。实验显式设为 8，决定原策略结算窗口。启用选时时必须包含在 `ages` 中。 |
| `defer` | 默认关闭。开启后可以先看一个新事实，再对同一对路径复核。 |
| `lookahead` | 默认 `"off"`。可单独开启[后继状态推演](internal-lookahead-2026-12-23.md)，本例保持关闭。 |
| `improvement` | 默认 `"off"`。`"shadow"` 让候选条件参与比较，`"live"` 允许[验证后的版本](decision-improvement-2026-12-23.md)改变即时决策。 |
| `EvaluationConfig.mode` | 默认 `"shadow"` 仍用原窗口反馈。`"live"` 采用所选前缀的归一化收益。仅适用于允许执行、已预热、非探索的即时决策，且需要开启 `improvement`。 |
| `background` | 默认开启。原窗口结束后主池可继续决策，两条隔离分支跟踪至 `max(ages) + followup`。关闭后主池等待整个比较结束。 |

在示例中，主池在后续第 8 题释放，第 16 题是最后可选时点，第 17 至 24 题检验先前的判断。最多同时跟踪一次长评价。后台忙时其他决定仍可执行和训练原策略，不能再获得独立的改进器反馈。这个开销与采样限制是目前保持默认关闭的原因。

## 2026-12-16 补充　直接 FittedQ 的两槽试验

两个独立开关均默认关闭。将下列配置传给 `build_reference_q_system(..., registers=registers)` 可以复现组合探索单开组。

```python
from core.arch import RegisterConfig

registers = RegisterConfig(
    slots=2, budget=2, placement="learned", scope="adaptive",
    second="adaptive", reinterpret=True, feedback="history",
    concept_lag=5, value_concepts=4,
    explore_pairs=True, accumulate=False,
)
```

`explore_pairs` 控制互补内容的探索、信用回溯与组合读取。`accumulate` 允许一次读取和一次原槽写回完成逐分量累加。试验开关要求两槽、两次操作、自适应双读、学习式替换，以及 `history` 或 `joint` 信用估计。复现结果需使用[实验脚本中的训练环境与种子](register-combine.md#复现)。最新任务见[内部决策看板](current-tasks.md#register-next)。

## 历史配置与控制任务结果

日期：2026-12-08  
范围：`core/arch` search stack（CartPole / Flappy / Pendulum / DelayedCartPole）  
用途：把当前实现、默认配置、机制解释、实验结果和待查问题集中到一处，方便后续定位。

---

## 0. 一句话状态

- **CartPole**：generic 默认 5-seed `456.3` / pain `.14`；terminal 峰值 5-seed `485.7`、10-seed `459.8`。
- **Flappy**：generic 默认 seeds 0–2 `1550.4` / median `1847.2` / seed0 `1975.3`；seed100 为 `1301–1429`。旧归档 2000 是单 seed。
- **Pendulum lag0**：`400/400/400`。
- **DelayedCartPole lag2**：`386.4`（per-seed `[376.5, 282.7, 500.0]`）。
- **测试**：`101/101` 通过。
- **2026-12-09 验证**：CartPole 456.3；Flappy seeds0–2 1678.7（seed0/2 cap）；seed100 1125.7；Pendulum 400；DelayedCartPole 394.6 → **无任务级回归**。
- **远端更新**：已拉取 5 个 commit（boundary rule credit/派生精化、TD value_target、residual value_model、td_risk 截断 bootstrap、planner early-break Q_risk、taxonomy 未 fit 检查、cold-start reset）。
- **结论**：没有任务级失效；Flappy 剩余差距主要是 seed 方差、单 seed 基线不可比，以及 generic 折中 vs 每任务峰值。

---

## 1. 代码入口与数据流

```
env collector (collect_round)
  -> StateTransition rows
  -> System.fit
       -> RidgeWorldModel.fit
       -> LocalForestValue.fit
            -> boundary rules
            -> pain forest / ridge risk
            -> value forest
  -> SequenceSearchPlanner.plan
       -> world.predict / value.predict_batch
       -> risk cost + value cost
  -> System.evaluate
```

关键文件：

| 文件 | 作用 |
|---|---|
| `core/arch/loop.py` | `SystemConfig`、`System.run`、`collect_round`、`fit`、`evaluate`、`reset_run_state` |
| `core/arch/factory.py` | `build_search_system`、默认参数、组件接线 |
| `core/arch/forest_field.py` | `LocalForestValue`：risk/value head、rules/forest/gated、ridge risk、TD、drift |
| `core/arch/boundary_rules.py` | `BoundaryRuleSet`：纯合取规则、阈值、margin |
| `core/arch/sequence_planner.py` | beam search、risk/value 聚合、early break、fine steps |
| `core/arch/reference.py` | `DiverseColdStartBehavior`、`EpsilonGreedy`、`PlannerPolicy` |
| `core/arch/stage_bridge.py` | stage belief（当前 CartPole 默认关闭） |
| `probes/architecture_cartpole_risk_*` | risk 根因、校准、消融 |
| `probes/architecture_cross_task_regression.py` | Flappy/Pendulum/DelayedCartPole 回归 |

### 失败边界的开关与特征身份

- `build_search_system(..., use_boundary_rules=False)` 默认关闭失败和预期失败规则。需要使用时显式传入 `True`。直接创建 `LocalForestValue` 的默认值仍为 `True`。TD 和折扣痛苦目标不启用这两组规则。旧检查点若保存了关闭标志，载入后遵守该标志。
- 规则通过筛选前的特征列编号绑定操作数。列扩展、重排时保留条件、支持量、信用和使用记录。缺列时暂停整条合取规则，每个规则集最多暂存 `max_rules` 条。恢复时在新布局中检验反例。这要求上游特征列含义稳定，不支持在同一列编号下静默替换特征定义。
- 未命中不会清空已有知识。真实反例可降低信用，收紧阈值后至少需要一个真实正例才能派生新规则。评估期间不增加使用次数。

---

## 2. 库默认配置（`build_search_system`）

这些是**代码默认值**，不是所有实验都使用；实验配置见第 3 节。

```text
step_stride = 2
beam_width = 64
n_trees = 24
max_depth = 6
min_leaf = 2

pain_horizon = 1
risk_weight = 100.0
sum_pain_weight = 0.5
risk_stat = "max_plus_sum"          # max | sum | max_plus_sum
risk_target = "horizon"             # horizon | discounted_pain | td
risk_model = "forest"               # forest | linear | quadratic
risk_ridge = 1e-2
risk_combine = "gated"              # fallback | max | rules_only | gated
risk_forest_threshold = 0.8
risk_action = False
td_iters = 4
td_damping = 1.0

value_weight = 1e-4
value_aggregation = "blend"         # sum | terminal | blend
value_blend = 0.25
value_gamma = None                  # None -> config.gamma
value_target = "mc"                 # mc | td
value_td_iters = 4
value_td_damping = 0.5
value_td_truncated = "bootstrap"    # bootstrap | mc
value_model = "forest"              # forest | residual | quadratic
value_ridge = 1.0
value_trees = 0                     # 0 -> n_trees
value_depth = 0                     # 0 -> max_depth
augment_quadratic = False

drop_terminal = True
drop_decreasing_drift = False
diverse_cold_start = True
cold_start_mode = "alternate"       # random | first | alternate
cold_start_low = 0.02
cold_start_high = 0.35
ridge = 1e-6
robust_mad = 8.0
pain_gamma = 0.80
precursor_weight = 0.0
ensemble_rounds = 3
max_pos_weight = 150.0
```

`SystemConfig` 库默认：

```text
rounds=3, steps_per_round=300, max_episode_steps=50,
horizon=3, gamma=0.99, epsilon=0.2, epsilon_decay=0.5,
min_epsilon=0.05, seed=0, max_history=4, replay_size=0
```

注意：**库默认 `horizon=3` / cap=50 是 smoke 级**；真实实验都显式覆盖（见下）。

---

## 3. 实验配置

### CartPole（DelayedCartPole lag=0, cap=500）

```text
rounds=4, steps_per_round=500, max_episode_steps=500
horizon=12, gamma=.98
epsilon=.25, epsilon_decay=.65, min_epsilon=.05
max_history=0
replay_size=2000
seed=0..9

build_search_system:
  beam_width=64, step_stride=2, ridge=1e-6,
  drop_terminal=True, robust_mad=8.0,
  pain_horizon=1, pain_gamma=.99, precursor_weight=0,
  value_weight=.01, risk_weight=100, sum_pain_weight=.5,
  n_trees=24, max_depth=6, ensemble_rounds=3, max_pos_weight=150,
  risk_target="horizon", td_iters=0,
  risk_model="forest", risk_combine="gated", risk_forest_threshold=.8
```

Generic 默认额外：

```text
value_aggregation="blend", value_blend=.25
cold_start_mode="alternate"
```

### Flappy（lag=3）

```text
rounds=4, steps_per_round=500, max_episode_steps=2000
horizon=8（旧基线）/ 12（generic 回归）
gamma=.98, epsilon=.25/.65/.05
max_history=4
replay_size=2000
train seed=100（归档基线）/ 0,1,2（回归）
eval_seed_base=2_000_000
```

旧归档基线（`architecture_flappy_compare.py`）：

```text
value_aggregation="sum"
risk_combine="rules_only"
cold_start_mode="first"（当时是固定 action 0 偏向）
```

当前 generic：

```text
value_aggregation="blend", value_blend=.25
risk_combine="gated", threshold=.8
cold_start_mode="alternate"
```

### Pendulum（lag=0, cap=400）

```text
rounds=4, steps_per_round=500, max_episode_steps=400
horizon=8/12, gamma=.98, action_space=(0,1,2)
max_history=4
```

### DelayedCartPole（lag=2, cap=500）

```text
rounds=4, steps_per_round=500, max_episode_steps=500
horizon=12, gamma=.98
max_history=4
env lag=2（wrapper lag=0）
```

---

## 4. 机制解释

### 4.1 Forest risk：1-step pain + boundary rules + gated forest

`LocalForestValue.fit` 默认 `risk_target="horizon"`：

```python
end = min(n, idx + pain_horizon)     # pain_horizon=1
pains_out.append(max(pains[idx:end]))
```

- 目标只在失败 transition 上为 1；
- `BoundaryRuleSet` 从 `(state, 1-step pain)` 学纯合取规则（零假阳性、带 margin）；
- `pain forest` 用同样的 1-step target 训练回归树；
- 预测时按 `risk_combine` 组合：

```text
rules_only: 规则命中则规则，否则 0（旧行为）
fallback:   规则命中则规则，否则 forest
max:        max(rule, forest)
gated:      规则命中则规则；否则 forest >= threshold 才用 forest（默认 .8）
```

默认 `gated`：保留规则的高精度，同时避免“规则静默 → risk 精确 0”；只有高置信 forest 才补位。

规则 `uses` 只在非只读预测时累加；`System.evaluate` 会设置 `value.read_only=True`，评估不再影响规则遗忘。

### 4.2 Ridge/quadratic risk：discounted terminal pain

`risk_model="linear"|"quadratic"` 时：

- `effective_risk_target` 固定为 `discounted_pain`；
- 目标为 `pains[idx] + pain_gamma*pains[idx+1] + ...`；
- 特征标准化 + **intercept bias**（`_risk_bias = targets.mean()`）；
- 不使用 rules / `pain_horizon`；
- 默认 `risk_ridge=1e-2`，必须 >0。

这条路径的 AUC 比 forest 高，但绝对风险受 policy/base rate 影响；默认未启用。

### 4.3 Planner risk 聚合

`SequenceSearchPlanner` 的 cost：

```python
risk_cost =
    max_pain                     if risk_stat == "max"
    sum_pain                     if risk_stat == "sum"
    max_pain + sum_pain_weight * sum_pain   # default
value_cost =
    last_val                     if value_aggregation == "terminal"
    sum_val                      if value_aggregation == "sum"
    (1-b)*last_val + b*mean_val  if value_aggregation == "blend"
cost = risk_weight * risk_cost - value_weight * value_cost
```

- `max_pain`：rollout 内最坏风险；
- `sum_pain`：折扣期望风险；
- `risk_weight=100`、`value_weight=1e-4`（库默认）或 `.01`（CartPole 探针）；
- early break 只在 `risk_weight>0` 时看 `max_pain`；`risk_weight<=0` 直接允许 break。

### 4.4 Value 聚合

- `sum`：`Σ_t γ^t V(s_t)`，实际等价于 `Σ_k (k+1) γ^k r_k`；**重复计数、偏向延迟 reward**，是旧默认；
- `terminal`：`γ^H V(s_H)`，数学上正确的有限 horizon bootstrap；
- `blend`：`(1-b)*V(s_H) + b*mean_t V(s_t)`，其中 `mean = sum_val / sum_disc`；
- 默认 `blend .25`：CartPole 保留大部分 terminal 收益，Flappy 保留 sum 的方差缩减。

### 4.4b Value target：`mc` vs `td`

- `value_target="mc"`（默认）：直接拟合 return-to-go `y_v`；
- `value_target="td"`（opt-in）：用 Bellman 递归自举：

```python
target = dopamine + value_gamma * (1 - done) * V(s_next)
target = (1 - damping) * old + damping * target
```

- `value_td_iters=4`、`value_td_damping=0.5`；
- `value_td_truncated` 控制 replay 截断行（`has_next=False` 且 `done=False`）：
  - `"bootstrap"`（默认）：用当前 `V(s')` 自举，等价于假设 episode 在末尾继续；
  - `"mc"`：截断行保留 MC return，不做 TD 自举；
  - **A/B 结果（2026-12-09）**：两个任务的最优语义相反——
    - Flappy r8（4 seeds×5 worlds，td+terminal）：`bootstrap` **2000/2000/2000/2000** vs `mc` 1481.1（seed2 633）；
    - CartPole（5 seeds×20 worlds，td+terminal）：`mc` **500 全 cap / pain 0** vs `bootstrap` 448.2 / pain .18；
    - CartPole 10-seed：`mc` **485.4** / 8/10 cap / pain .06；`bootstrap` 458.7 / pain .14；
    - 因此截断语义仍需 held-out 选择或自适应规则，不能固定；
  - **轮次依赖**：`td` 在 Flappy r4 起步慢（730.9 vs mc 1384.0），r8 才反超（1710.0→修复后 2000×4）；固定 `rounds=4` 会低估 TD，默认 `value_target="mc"` 暂不改变，等自适应停止判据；
- 解决静态 MC 回报混入早期策略数据、远端 value 对齐梯度变平的问题；
- 结果（TODO 2026-12-08）：CartPole `td=489.2` vs `mc=485.8`（2 seeds×10 worlds）；Pendulum `400/400`；Flappy `td` r4 起步慢（730.9 vs mc 1384.0），r8 收敛到 `1710.0`（seeds0–2 均值 1693.9，seed0 2000），反超 mc 1665.1 与 blend 1550.4。

默认仍 `mc`：TD 需要更多轮次才收敛，r4 截断下不如 MC。

### 4.4c Value model：`forest` / `residual` / `quadratic`

- `forest`（默认）：24 棵树；
- `quadratic`：二次 ridge 基线；
- `residual`：二次 ridge 基线 + TD 树残差（`value_ridge=1.0`），opt-in；
- 结果：Flappy（td+terminal+stage_tie_break）r12 3-seed 从 forest 的 1079.1 提升到 **1597.3**；但 DelayedCartPole(lag=2) 因 44 维二次特征在 12 步 beam 边缘外推发散，退化到 `394.4 / 500.0 / 284.4`，因此默认仍是 `forest`。

### 4.5 Cold start

`DiverseColdStartBehavior`：

```text
random:     prob ~ U(low, high)，随机决定哪个 action 是少数派
first:      固定 action 0 是多数派（旧行为）
alternate:  每个 episode 交替 favored index（当前默认）
```

- 当前默认 `alternate`：跨 episode 平衡两个 action，避免固定单侧偏置；
- 旧 Flappy 基线用 `first`（action 0 多数），对 Flappy 更好，但会造成单侧数据；
- `cold_start_low/high` 可调；`0.35/0.65` 的 balanced 版本在 Flappy 上反而更差。

### 4.6 Drift 与 fine steps

`_detect_monotone_drift`：

- 默认只丢**递增 + 跨 episode 同一步完全一致**的纯 clock（如 alive counter）；
- **递减通道默认保留**，因为 Flappy 的 pipe-distance 是递减但关键的控制特征；
- `drop_decreasing_drift=True` 才丢递减 clock（opt-in）。

`fine_steps`：

```python
step_stride==1      -> max_horizon
fine_steps 显式     -> min(fine_steps, max_horizon)
default             -> min(max_horizon, max(hist_dim, 1))
```

对 `max_history=0` 的 CartPole，默认 fine_steps=1（旧行为）；对 Flappy `max_history=4`，fine_steps=4。

### 4.7 训练/评估回路

- 第一轮：`DiverseColdStartBehavior` 生成多样数据；
- `System.fit` 后 `mark_fitted()`，后续 behavior 是围绕 `PlannerPolicy` 的 epsilon-greedy；
- 因此 risk/value/planner 会改变后续 replay 分布，比较是**系统级**，不是纯 planner 消融；
- `System.evaluate` 现在会把 `StageBridge` 设为 `read_only`，评估不改 belief/counters；
- `System.run` 开头 `reset_run_state()`，避免第二次 run 继承 behavior/snapshots/risk 状态。

---

## 5. 关键结果

### CartPole（5 seeds × 20 worlds，cap 500）

| 配置 | mean | median | min | pain |
|---|---:|---:|---:|---:|
| 旧 sum value + random/fallback risk | 303.1 | 277.1 | 185.6 | .74 |
| terminal + random/fallback（峰值） | 485.7 | 500 | 438.6 | .08 |
| **generic：blend .25 + alternate + gated .8** | **456.3** | **500** | **281.6** | **.14** |
| terminal + alternate + gated .8 | 480.0 | 500 | 415.3 | .06 |

10-seed terminal：`459.8` / median `500` / min `181.8` / pain `.14`。  
10-seed no-risk（terminal, random/fallback）：`139.8` / pain `.86` → **risk 是必需组件**。  
注意：该 no-risk 结果是在 `fine_steps` 默认恢复前采集的（`max_history=0` 时 fine=12）；当前默认 fine=1，no-risk 数值需要重测，但“risk 必不可少”的方向不变。

### Flappy（seed100，10 worlds）

| 配置 | mean frames |
|---|---:|
| terminal + alternate + gated .8 | 177 |
| blend .5 + alternate + gated .8 | 1106 |
| blend .25 + alternate + gated .8 | 1301 |
| sum + alternate + gated .8 | 1429 |
| sum + first + rules_only（旧口径） | 1421 |

### Flappy generic（seeds 0–2，cap 2000）

```text
mean 1550.4, median 1847.2, min 828.8
per_seed [1975.3, 828.8, 1847.2]
```

seed100 单独为 1301–1429（generic）；旧归档 2000 是 seed100 的历史结果。  
因此 Flappy 的“回归”不能只看 seed100：seeds0–2 均值 1550，seed0 1975。

### 其他任务

| 任务 | generic 默认 |
|---|---:|
| Pendulum lag0 | 400 / 400 / 400（cap 400） |
| DelayedCartPole lag2 | 386.4（per-seed 376.5 / 282.7 / 500） |

拉取远端 5 个 commit 后的 smoke（`--seeds 0 --worlds 3`）：

```text
Flappy seed0:          2000.0 / cap 2000
Pendulum:              400.0 / cap 400
DelayedCartPole lag2:  394.3 / cap 500
```

---

## 6. 已修的关键 bug（本轮）

| 修复 | 说明 |
|---|---|
| ridge risk 缺 intercept | 绝对风险被压低；中心化 target + bias |
| boundary rules 静默替换 forest | 现在始终训练 pain forest，默认 gated 组合 |
| doom rules 被忽略 | 独立 max |
| 规则消失后旧 snapshot 无 pain forest | 始终训练，避免稀释 |
| `risk_weight=0` early break 仍看 max_pain | 已解耦 |
| cold start 固定偏向 action 0 | `alternate` 默认 |
| `risk_ridge=0` 奇异 / `gamma=0` 误伤 | 已修 |
| boundary rule `max_thresholds` 失效 | 最终截断 |
| drift 把递减控制特征当 clock | 只丢跨 episode 完全一致的纯 clock；递减默认保留 |
| TD risk 自环 | 非 action TD 改用下一行 `s_{t+2}` bootstrap |
| action-conditioned risk 晚一帧 | 训练改用 `current_state + current_action` |
| q_risk 映射静默错位 | 按 `value.action_space` 重排，不匹配报错 |
| planner value 项错误 | 新增 sum/terminal/blend；默认 blend .25 |
| eval 修改 stage belief | `StageBridge.read_only` |
| run 不可重入 | `reset_run_state()` |
| taxonomy 只覆盖前 max_features 维 | root spec 覆盖全维 |
| taxonomy 未见 action 静默 intercept | 未观测 action 直接报错 |
| predictive state 验证集泄漏 | 只用 train episodes 归一化 |
| outcome risk 标签晚一帧 | 包含当前 transition |
| 诊断 risk/value 标签错位 | 查 successor state；标签包含当前 transition |
| degenerate AUC 当 0 平均 | 返回 NaN，summary `nanmean` |
| boundary rules 单次反证删除双向管沿 | credit decay + 派生精化 + 低支持度限权；Flappy r10 坍塌 101.3 → 1570.7 |
| TD risk 截断 bootstrap | 末尾 transition 不再用自身状态自举 |
| planner early-break Q_risk | early break 与 Q_risk 分支对齐 |
| cold-start reset | 第二次 run 不再继承 fitted 状态 |
| taxonomy 未 fit 检查 | 未 fit 直接报错，不静默返回当前状态 |
| value target 只有 MC | 新增 opt-in `value_target="td"`（Bellman 自举） |
| value model 只有 forest | 新增 opt-in `value_model="residual"`（二次 ridge + TD 树残差） |
| eval 会累加 boundary rule `uses` | `LocalForestValue.read_only`；`evaluate` 期间不计数 |
| TD 截断行自举语义不显式 | 新增 `value_td_truncated="bootstrap"|"mc"`，默认保持 bootstrap |

提交（已 push）：

```text
de130bb feat(arch): cap low-support derived rule credit, add opt-in residual value_model
ddda8dc feat(boundary_rules): credit decay, soft forgetting, derived rule refinement
1cb789a fix(boundary_rules): retain unfalsified rules when policy avoids boundary
8a49272 feat(forest_field): add opt-in damped TD value_target
681b10d fix(arch): td_risk truncation, planner early-break Q_risk, taxonomy/cold-start
ffc815c Add consolidated status, config, and mechanism note
c2cf9a8 Record final cross-task regression with generic defaults
0d78162 Add cross-task defaults: blend value, alternate cold start, gated risk
081abaf Align planner value discount and record risk ablation
2d57af8 Default planner to terminal value and fix state layers
899dda6 Fix eval mutation, run reset, and precursor default
427f50e Fix planner aggregation, TD bootstrap, and outcome labels
e9aa522 Fix risk audit bugs: fallback, cold start, diagnostics
10123ad Fix ridge risk intercept and record risk root cause
```

---

## 7. 已知问题 / 待查

### 7.1 Flappy 峰值 vs generic

- 旧 2000 是**单 seed100**；generic seed100 是 1301–1429，seeds0–2 均值 1550、seed0 1975。
- 当前判断：不是任务级失效，是 seed 方差 + 单 seed 基线不可比 + generic 折中。
- 若要每任务峰值：需要 held-out 自动选择 `terminal/sum/blend`、`rules/gated`、`alternate/first`。

### 7.1c 自适应轮次（2026-12-09，已实现并验证）

- `SystemConfig` 新增（默认关闭）：`adaptive_rounds / min_rounds=4 / max_rounds=8 / value_residual_threshold=.02 / value_residual_patience=2`；
- 停止判据：每轮后在 replay 上计算**相对 Bellman 残差**（用 value 头自己的 `value_gamma` 与截断语义；计算期间抑制 rule-uses 计数），`round>=min_rounds` 且 残差 < 阈值 → 停；连续 `patience` 轮无改进 → 停；`max_rounds` 封顶；
- 验证（`td + bootstrap + terminal + adaptive 4–12, threshold .02`）：

| 任务 | adaptive | 参考（固定轮次） |
|---|---:|---|
| CartPole 5 seeds × 20 worlds | **496.0**（4/5 cap，pain .01） | mc+blend r4 456.3；td+mc r8 485.4；td+bootstrap r8 458.7 |
| Flappy 4 seeds × 5 worlds | **1898.8**（per-seed 1918/1678/2000/1998） | blend r4 1550.4；td+bootstrap r8 2000×4 |

- 结论：自适应停止同时拿到两个任务的峰值，不再需要按任务手选轮次；
- 默认值暂未切换（`value_target="mc"`、`adaptive_rounds=False`）：切换前应补 Pendulum / DelayedCartPole 的 adaptive 验证。

### 7.1e 训练期探索机制 curiosity + decision noise

2026-12-13 已修复在线标准化的历史计数错位。下方 12 月 9 日的实验沿用当时的计数实现。详见[修复复核](input-novelty-fix-2026-12-13.md)。

针对"值场盲区 = 行为策略盲区"问题（Pendulum 平场 / lag2 舒适偏置 / Flappy 待定位），从旧版 `substrate_nodes.py` 移植并改造两个 **opt-in、仅训练期生效** 的机制：

| 机制 | 旋钮 | 语义 | 护栏 |
|---|---|---|---|
| curiosity（未知区部分价值） | `curiosity_weight`（默认 0.0，factory/kwargs/config 双入口） | PBRS 势差：`cost += w × (Φ(s₀) − Φ(s_H))`，`Φ = 1/√(1+count)`（`core/arch/novelty.py` 计数密度，量化精度 1 位小数）；端点证据越少代价越低 → 采集时主动走向证据稀薄区 | Φ ∈ (0,1]，单条路径的修正绝对值不超过权重。每层剪枝都使用该项，即使最终势差相同，也可能改变保留路径和首动作。 |
| decision noise（低分决策概率性采纳） | `decision_noise`（默认 0.0） | 最终 argmin 的 rank 加 `N(0, σ)`，σ = noise × IQR(rank)（相对尺度，任务无关）→ 低分候选概率性胜出 | 只作用于最终动作选择，不污染 stage 记账 / beam 剪枝 / 评估 |

**反馈完整性（"不能误伤"）**：
- 两个旋钮只存在于 planner 决策代价；value/risk 头的拟合目标仍是真实 dopamine/pain（`Transition.signal`），结构上不可能被探索项污染；
- 执行动作的真实转移按原样归因（`Transition.action` = 执行的动作）；
- `System.evaluate` 强制归零两旋钮并恢复（沿用 `read_only` 的 save/restore 模式，`_curiosity_off` 等价物）；密度只在 `collect_round` 观测（评估冻结）；
- `exploring` 标志只在 collect_round 为 True（try/finally 保证复位）。

**接线**：`SystemConfig.curiosity_weight / decision_noise` + `build_search_system(kwargs, 默认 None→读 config)`；planner 新增 `novelty_model / curiosity_weight / decision_noise / exploring`；测试 `tests/test_exploration_mechanisms.py` 18 条（默认路径回归、PBRS 偏好、噪声概率采纳、评估归零、密度观测）。

**四任务验证（2026-12-09，默认栈 + `curiosity .5 + noise .3`）**：

| 任务 | 探索 ON | 默认栈 | Δ |
|---|---:|---:|---:|
| CartPole | 426.8（154.4/500/500/500/479.6，pain .23） | 456.3（pain .14） | **-29.5** |
| Flappy | 1575.5（1628.8/2000/1097.6） | 1550.4 | +25.1 |
| Pendulum | **400/400/400** | 400 | 0 |
| **lag2** | **497.5（500/492.6/500，pain .07）** | 394.6 | **+102.9** |

- **lag2 大幅提升**——推翻“探索对 lag2 不对症”的预测：采集分布改变 → replay 覆盖更多恢复轨迹 → value/risk 头更好 → blend 的 mean 分量不再偏向省力路径；
- Pendulum 零回归（势差有界护栏生效）；Flappy 非负；CartPole 轻微回退（待消融归因 curiosity vs noise）；
- **结论：探索机制在 2/4 任务有正收益、1 中立、1 轻微回退；opt-in 保留，默认栈不动**；2×2 消融进行中。

**2×2 消融（2026-12-09，curiosity-only / noise-only / both，全部默认栈）**：

| 配置 | CartPole | Flappy | Pendulum | lag2 |
|---|---:|---:|---:|---:|
| 默认 | 456.3 | 1550.4 | 400 | 394.6 |
| **curiosity .5 only** | 414.3 ❌（seed0 125） | **1651.1** ✅ | 400 | **500.0** ✅ |
| **noise .3 only** | **481.4** ✅ | 1448.8 ❌（seed2 346） | 339.3 ❌（seed1 218） | 492.5 ✅ |
| both | 426.8 ❌ | 1575.5 ✅ | 400 | 497.5 ✅ |

- **归因：curiosity 管“覆盖型”任务（Flappy +101 / lag2 +105），noise 管“决策型”任务（CartPole +25）**，但两者互相伤害对方的地盘（noise 伤 Pendulum、curiosity 伤 CartPole）；
- **四任务仍无单一最优探索配置**——与值/聚合旋钮同构的规律（第 5 次确认）；
- CartPole 的 curiosity 回退机制假设：curiosity 把采集推向角度边界的新颖状态 → 死亡数据主导 → risk 头过紧/值场污染；
- 下一步：探索 × 各任务最优配方（adaptive terminal + curiosity for Flappy/lag2；adaptive terminal + noise for CartPole）的叠加验证，运行中。

**叠加验证（2026-12-09，探索 × 各任务最优配方）**：

| 任务 | 基础配方 | 单独成绩 | + 探索组件 | 判定 |
|---|---:|---:|---:|---|
| CartPole | adaptive terminal | 496.0 | **500.0**（noise .3，pain 0） | ✅ 叠加成立 |
| Flappy | adaptive terminal | **1898.8** | **1372.8**（curiosity .5，seed1 崩 248） | ❌ -526 |
| Pendulum | adaptive blend | 400 | 400（curiosity .5） | 中立 |
| lag2 | adaptive terminal | 476.7 | 458.5（curiosity .5） | ❌ 轻微有害 |

- **探索机制只在默认栈上有正收益（lag2 +105、Flappy +101、CartPole +25 via noise），叠到 adaptive 配方上会反噬**；唯一例外是 CartPole 的 noise 叠加（496 → 500）；
- **最终逐任务推荐表**（全部实测）：

| 任务 | 最优配置 | 成绩 |
|---|---|---:|
| CartPole | `td+boot+terminal+adaptive + noise .3` | **500.0**（5×20 全满，pain 0） |
| Flappy | `td+boot+terminal+adaptive` | **1898.8** |
| Pendulum | `td+boot+blend .25+adaptive` | **400/400/400** |
| lag2 | `mc+blend .25+固定 r4 + curiosity .5` | **500.0**（pain 0） |

- 探索机制验证收口：**curiosity 是覆盖型任务的通用增益（默认栈下），noise 是决策型任务的增益；两者都 opt-in、默认关**；无单一最优配置的规律第 6 次确认（旋钮交互全任务依赖）→ held-out 选择器为最终解法。

**验收标准（四任务验证后再谈默认）**：lag2 谷区证据不再纯死亡、各任务无回归、若 Flappy 崩溃确认为训练时病理则 blend×curiosity 应恢复。

### 7.1f 诊断探针的 history bug（2026-12-09，已修）

`probes/architecture_pendulum_td_diagnosis.py`（forensics 部分）与两版聚合信号审计的手动评估循环**每步把 history 清零**且 `memory.update` 漏传 signal——对 lag>0 任务直接摧毁状态表示（planner 在训练分布外的状态上决策 → 秒死）。审计 outcomes（17–75 步）作废。修复：镜像 `System.evaluate`（`advance_action_history` + `memory.update(next_obs, signal)`）。**教训：手动评估循环必须逐行镜像官方 evaluate；config 判定表用 `system.evaluate` 的结论不受影响。**

### 7.1g 聚合机制地图：决策时 vs 训练时（2026-12-09 收口）

修复版审计（端到端协议镜像、正确接线、同一训练系统分别以三种聚合评估）给出的最终分类：

| 任务 | 失效类型 | 关键证据 | 对症手段 |
|---|---|---|---|
| **DelayedCartPole lag2** | **决策时** | 同一 blend 训练系统：terminal 6/6 worlds cap（500），sum 仅 1/6 cap（131–197）；`term_spread` 是 `mean_spread` 的 ~3×，T/M 一致率 0.73–0.84 | 聚合选择（`terminal`，476.7 已验证） |
| **Pendulum** | **训练时** | blend 训练的系统用 terminal 评估也是 400/400；299 只出现在 terminal **训练**的端到端（采集/自适应轨迹漂移进平场陷阱） | 采集分布（探索引导） |
| **Flappy** | **训练时** | 同一系统三聚合评估都能活（1352–2000）；但 sum 训练 3/3 seeds 满 cap、terminal 2/3、blend 1/3（采集分布决定系统稳健性） | 采集分布（探索引导），sum 亦可 |

**含义**：
- 聚合旋钮只对 lag2 这类"决策时"任务有直接意义；Pendulum/Flappy 的问题在采集分布，探索机制（curiosity + decision noise）正是该类的对症手段；
- 之前"blend 在 Flappy 崩到 900"要降级为"sum 最稳、blend 偶发脆弱，幅度有大量 world 采样噪声"（同一系统不同 world 2000 vs 392）；
- lag2 覆盖审计（正确接线）再次否定 H-B：谷区 28–156 条、V 误差 7–8（谷区 corr 0.67–0.93）、穿谷后中位存活 23–24 步、行为摆荡 12–38%——值场可信、覆盖健康，毒性纯属窗口内舒适偏置。

> **后续修正（7.1h）**：上述分类基于截断预算；公平收敛协议下，Flappy 的 blend 崩溃与 Pendulum 的 terminal 回归均被确认为截断/崩溃检查点伪影。lag2 的 sum 失败与 Flappy 的 mc 不收敛则存活。

### 7.1h 公平收敛协议与机制适应力矩阵（2026-12-09）

**问题**：此前所有机制排名都在固定预算（r4 / adaptive-12）截断点上做——慢收敛的通才会被误杀（已知案例：td 在 Flappy r4 730.9 < mc 1384，r8 反超 2000 vs 1481）。

**收敛协议**（`probes/architecture_convergence_audit.py`）：
- 最长 30 轮，第 8 轮起判定；双判据：Bellman 残差 < 0.02 **且** 最近 3 轮验证极差 ≤ 5% cap；
- 阻尼：ε 退火到 0、replay 4000（8 轮数据）、每轮记录验证曲线；震荡度量 = 逐轮验证差分 std / cap。

**机制 × 任务矩阵（收敛后验证成绩 / 收敛轮数）**：

| 机制 | CartPole | Flappy | Pendulum | lag2 |
|---|---|---|---|---|
| td + terminal | 500（r10–11） | 2000/1806/2000（r12–16） | 400（r10–12，一次抖动） | 500（r10–11，mc 版） |
| td + blend | 500（r10，osc 0） | 2000（r10；seed1 r23，中途崩到 109 后恢复） | **400×3 全程平稳** | 验证中 |
| mc | 500（r10–15） | **seed0 30 轮不收敛**（osc .37，1561）；seed1 1758（r15） | 400（r10–14，掉到 103 后恢复） | 500（r12） |
| sum | 500（r15/22，慢+深坑） | **2000（r10–11，最快最稳）** | 400（r10） | **收敛到 127–170 坏解** |

**被公平协议推翻的旧结论**：
1. **“Flappy 上 blend 有毒（900.3）”**——r12 恰处崩溃中段；同一配置 r23 收敛到 2000。**崩溃是训练不稳定性，不是渐近缺陷**；
2. **“Pendulum 上 terminal 回归（299）”**——截断伪影；收敛协议下 400/400。

**存活结论**：`sum` 在 lag2 收敛到坏局部最优（118–171，稳定低震荡）——真专才，非误杀；`mc` 在 Flappy 30 轮不收敛——快但不稳。

**浮现的通用候选**：`td + blend + 收敛协议`。**四任务全部收敛验证**：CartPole 500、Flappy 2000、Pendulum 400、lag2 **500（r10–11）**——对比旧默认（mc+blend r4）456.3/1550.4/400/394.6。一致性验证（统一 3 seeds × 4 任务）运行中。

**核心接线（2026-12-09，opt-in）**：`SystemConfig.convergence_validation_worlds`（>0 启用；每轮用 `convergence_seed_base` 固定验证集评估）、`convergence_band`（验证极差 ≤ band×cap）、复用 `value_residual_patience`；收敛判据 = 残差 < 阈值 **且** 验证带稳定；启用后残差平台不再单独触发停止（避免在震荡中提前退出）。测试 `tests/test_convergence_stopping.py` 5 条（稳定收敛、震荡不早停、残差高继续跑、默认关闭保持旧行为、字段 opt-in）。

**50 轮单 seed 震荡审计（2026-12-09，`probes/architecture_oscillation_50r.py`，第 10 轮起每轮独立进程评测 5 固定 worlds）**：

| 任务 | 41 轮均值 | 平台占比 | 最大单轮跌幅 | 震荡度 |
|---|---:|---:|---:|---:|
| Pendulum | 396 | **98%** | 400→240（r49，单轮恢复） | 0.09 |
| CartPole | 488 | 83% | 500→345（r45，下轮恢复） | 0.09 |
| lag2 | 478 | 76% | 500→321（r12，下轮恢复） | 0.12 |
| **Flappy** | 1669 | 61% | **2000→213**（r27）；r38–40 长段 568/344/970 | **0.29** |

- Pendulum 几乎无震荡；CartPole/lag2 短暂跌落总能恢复；**Flappy 是真正的震荡任务**——50 轮内仍在 cap 与部分崩溃间来回；
- **新失效模式：收敛到塌陷平台**——一致性验证中 Flappy seed2 在 r9 崩到 82 后连续 3 轮稳定在 81/82（极差 1），双判据误判为收敛（最终 5-world 仅 300）。稳定 ≠ 好；
- **修复**：`convergence_min_ratio`（默认 0.9）质量护栏——验证窗口均值必须 ≥ 历史最好值的 90% 才允许停止；测试增至 6 条（含"稳定塌陷不停止"）；
- **推荐**：即使有护栏，最终产物也应取**验证最好的轮次检查点**而非最后一轮（50 轮探针已逐轮保存检查点，可直接选择）。

### 7.1i 性能优化与加速环境（2026-12-10）

| 优化 | 实测 | 用法 |
|---|---|---|
| **树构建（逐位一致）**：仅批量 quantile，阈值循环保持原精确掩码求和 | LocalForestValue.fit 21.4s → **8.47s（2.5×）**；与旧实现逐位相同（assert_array_equal） | 默认启用 |
| 树构建（全向量化） | 8.1× | 已弃用：改变树结构 → 闭环行为漂移 |
| **Numba forest 推理** | act 2.4×，微基准 parity 2.2e-16 | 默认关闭：闭环会放大数值差异（见下） |
| Cython/MSVC | 不再需要 | — |

**行为漂移实测（Flappy s1，20 轮，r10–20 均值）**：

| 配置 | 均值 |
|---|---:|
| 昨天基线（y50 纯昨天代码） | 1426 |
| 全向量化构建器 + 无 Numba | 1749（树结构改变 → 漂移） |
| 全向量化构建器 + Numba | 915（1e-16 预测差异被 planner near-tie 放大） |

结论：**训练/验证必须使用逐位一致路径**（精确构建器 + 默认 numpy 推理）。`ALGO_FOREST_NUMBA` 默认不设置；基准脚本保留在 `probes/perf_forest_numba.py`（仅用于吞吐估算，行为需重新定基线）。

```powershell
$env:PYTHONPATH = "D:\workspace\code\algo-core"
# 默认即逐位一致路径（不要设置 ALGO_FOREST_NUMBA）
```

### 7.1j 规则线基线复核与混合价值场（2026-12-10）

**基线复核（关键结论）**：远端 `8460241` 声称的"Flappy seed0 r10–20 11/11×2000"**本地不可复现**：

| 配置 | Flappy seed0 (r10–20) |
|---|---:|
| forest（td+blend，可复现基线） | **1669**（50 轮审计）/ 2000（收敛协议） |
| rules 原始提交 `8460241`（严格 worktree） | **188.5**（104–229） |
| rules 当前 legacy 路径 | 178.0 |
| rules 门控变体 v2–v9 | 100–500 |

- 结论：**规则线的"2000"目标不可复现**；规则机制重新定位为**在 forest 基线上消除震荡跌落**的稳定层；
- v2–v9 失败形态已归档（全局 MSE/排名判据 vs 区域级现象；示例缺席 ≠ 反例）。

**混合价值场 `value_model="boost"`（实现中）**：
- forest 保持快适应与高线；持久规则只学习 **forest 的系统性残差**（每轮在训练数据上 `resid = target − forest_pred`，`ValueRuleSet.fit(Z_raw, resid)`）；
- 预测 = snapshot 均值 + 规则残差修正；
- 目的：成功轨迹让边缘样本消失时，已学习的边缘残差修正仍保留，抵消 r14–16 类跌落。

**boost 迭代结果（Flappy seed0，r10–20，20 轮协议）**：

| 版本 | 残差目标 | 规则贡献 | 均值 | 最低 | 形态 |
|---|---|---|---:|---:|---|
| forest 基线 | — | — | 1633 | **632** | 2000×4 → 664/664/632 → 2000×4 |
| boost1 | 新森林 in-sample | 1.0 | 1575 | 855 | 无深跌，峰值 1870 封顶 |
| boost2 | 旧场样本外 | 1.0 | 1386 | 758 | 高线 2000，r14+ 长低谷 |
| boost3 | 旧场 + 信用淡出 | 1.0 | 1519 | 450 | 高线 2000，单次深跌 |
| **boost4** | **旧场 + 信用淡出** | **0.5** | **1896** | **1630** | **2000×4 → 1806×3 → 1630 → 2000×3** |

- **boost4 消除了跌落**：最低轮从 632 → 1630，均值 1896 高于 forest 基线 1633；满 cap 轮数 6/11（forest 8/11）；
- 关键是 **rules_scale=0.5**：持久修正的半强度既抬高地板、又避免偏置峰值路径；
- seed1/2 验证运行中（forest 对照：s1=1426、s2=1082.7）。

**boost 变体全矩阵（Flappy，20 轮，r10–20 均值）**：

| 配置 | s0 | s1 | s2 | 备注 |
|---|---:|---:|---:|---|
| forest 基线 | 1633 | 1426 | 1082.7 | 可复现基准 |
| boost4（gate off, 0.5） | **1896**（min 1630） | 1172.8 | **1522** | 2/3 改善，s0 跌落消除 |
| boost5（gate on, 0.5） | 1533.7 | **1641.8** | 作废* | s1 最优，s0 次优 |
| boost6（gate off + 子组一致度门控, 0.5） | 1385 | 1568.4 | — | s1 改善、s0 被破坏 |

\* boost5 s2 因运行中修改核心代码导致 worker 反序列化失败，作废；教训：有后台运行时不要改核心代码。

- **每个 boost 变体都赢 2 个 seed、输另一个**——与"无单一配置全优"的全局结论一致；
- 50 轮全协议复验（boost4 seed0）运行中，用于确认跌落消除在完整时间尺度成立；
- 交付形态：forest 默认 + boost 变体 opt-in（`value_model="boost"`、`value_rules_scale`、`value_rules_confidence`），长期由 held-out 选择器按验证挑。

### 7.1k 四条保留方向（2026-12-10 确认）

| 方向 | 代码位置 | 状态 | 验证 |
|---|---|---|---|
| **1. 规则独立化不破坏** | `core/arch/value_rules.py`：`ValueRule` 独立持有 literals/delta/credit/parent_idx；`self.rules.append(new_rule)` 只追加，生长/分裂从不修改旧规则；`_select_parent_candidates` 只读规则 | ✅ 保留（历史：val_gate 回滚失败 → 独立个体，见 TODO 17–20 行） | 8/8 规则单测；结构独立是 v1 在远端优于森林的前提 |
| **2. 规则生长分裂** | `_select_parent_candidates`（高残差父规则、支持度 ≥ 2×min_leaf）+ 生长循环 `literals = p_lits + (lit,)`、`delta = lr × mean_r`、记录 `parent_idx` 谱系；`grace_age` 候选保护窗 | ✅ 保留 | `tests/test_value_rules.py` 分裂/保护窗用例 |
| **3. 性能优化** | ① 树构建向量化（`661de3c`）：阈值批量 quantile + 矩阵化分割 → fit 8.1×、`system.fit` 3.5×，parity 测试；② Numba 推理后端（`1469dd5`）：`ALGO_FOREST_NUMBA=serial` + `numba312` venv → act 2.4×；基准 `probes/perf_forest_numba.py` | ✅ 保留 | 1185/1185 全量测试；端到端基准 |
| **4. 解决震荡** | ① 收敛协议 + 质量护栏（`convergence_min_ratio=0.9`）；② 逐轮独立进程评测探针（`probes/architecture_oscillation_50r.py`）；③ 混合价值场 `value_model="boost"`（forest + 持久规则学习残差，防止成功期边缘知识丢失） | 🔄 进行中 | forest 基线可复现（1669/2000）；boost 的 Flappy seed0 20 轮验证运行中 |

**备注**：规则线的"经典 2000"在本地不可复现（严格 worktree `8460241` = 188.5），因此震荡方向的验收基准改为**同协议 forest 曲线**：保持 2000 高线、消除 r14–16 类跌落。规则信用仍为全局更新（区域级证据隔离是下一步，不改变上述四个方向）。

### 7.1d adaptive 配方的全任务验证（2026-12-09）

`td + bootstrap + terminal + adaptive 4–12`（3 seeds × 5 worlds）：

| 任务 | adaptive 配方 | mc+blend 固定 r4 | 结论 |
|---|---:|---:|---|
| CartPole | **496.0** | 456.3 | 提升 |
| Flappy | **1898.8** | 1550.4 | 提升 |
| DelayedCartPole lag2 | **476.7**（430/500/500） | 394.6 | 提升 |
| Pendulum | **299.0**（129.8/367.2/400） | 400/400/400 | **回归**（3 seeds 全跑满 12 轮，残差未收敛） |

**根因（2026-12-09 诊断，`probes/architecture_pendulum_td_diagnosis.py`）**：回归不是 td 或 bootstrap，是 **`terminal` 聚合在 stabilization 任务上丢失动作区分度**：

- Pendulum V 场近常值（v_std 3–6 / max 50），`terminal` 只看 `γ^H·V(s_H)`，动作间差异被抹平，planner 被 risk_weight=100 单独驱动 → 杆角失稳；
- 隔离实验：`td + bootstrap + blend .25` 在 Pendulum **400/400/400、零死亡**；`td + mc + terminal` 也 **400/400/400**；只有 `td + bootstrap + terminal` 死亡 4/5；
- **结论：`blend .25` 是正确的通用聚合；`terminal` 是 CartPole/Flappy/DelayedCartPole 的增益选项。**

**修正后的 adaptive 推荐配方**：~~`td + bootstrap + blend .25 + adaptive`~~ → **验证失败（2026-12-09）**：

| 任务 | `td+boot+terminal+adaptive` | `td+boot+blend .25+adaptive` | 默认（mc+blend r4） |
|---|---:|---:|---:|
| CartPole | **496.0** | 478.1 | 456.3 |
| Flappy | **1898.8** | 900.3（pain=1.0） | 1550.4 |
| DelayedCartPole lag2 | **476.7** | 341.7 | 394.6 |
| Pendulum | 299.0（回归） | **400/400/400** | 400 |

- `blend .25` 修复 Pendulum，但 Flappy / DelayedCartPole **大幅回归**（Flappy 甚至低于默认栈）；
- 结论：**聚合没有通用最优**——terminal 赢 3/4 任务，blend 赢 Pendulum；adaptive 默认切换再次搁置，按任务 opt-in 不变；

**聚合机制矩阵（2026-12-09 诊断收口，全部 td+bootstrap+adaptive，3 seeds × 5 worlds）**：

| 聚合 | Flappy | DelayedCartPole lag2 | 机制 |
|---|---:|---:|---|
| `terminal` | 1898.8 | **476.7** | 端点值，长程后果 |
| `sum`（纯 mean） | **1919.5** | 242.1 | 沿途密集梯度 |
| `blend .25`（75/25） | **900.3** | 341.7 | 固定混合 |
| `mc+terminal+adaptive` | 1715.2 | — | td 在 terminal 上再 +183 |

- **Flappy：两端点都好（sum 1919.5 ≈ terminal 1898.8），固定混合崩到 900**——破坏性干涉：sum 与 terminal 对动作排序不一致，75/25 落在坏交集；非单调，不是 mean 剂量问题；
- **DelayedCartPole：单调**（terminal 476.7 > blend 341.7 > sum 242.1）——mean 分量本身有毒；
- **Pendulum：terminal 信息量为零**（扁平场），mean/blend 都好（400）；
- **三任务三种失败模式不同构 ⇒ 任何固定 `value_aggregation` 都不可能四任务全优**（第 4 次独立确认）；
- 机制级修复方向：**dispersion-gated auto**（per-frame 在 terminal 与 mean 之间按候选离散度二选一，永不混合）——Flappy 走 terminal/sum 路径、lag2 走 terminal、Pendulum 走 mean；实现为 opt-in。

### 7.1b TD value 与 residual value model

- `value_target="td"` 在 Flappy 上 r4 起步慢（730.9 vs mc 1384.0），但 r8 收敛到 **1710.0**（seeds0–2 均值 1693.9，seed0 2000），反超 mc 1665.1 与 blend 1550.4；
- 说明固定 `rounds=4` 截断会低估 TD；下一步应做基于 Bellman 残差/世界误差的自收敛停止判据；
- `value_model="residual"` 在 Flappy r12 3-seed 从 forest 1079.1 提升到 **1597.3**，但 DelayedCartPole(lag=2) 因 44 维二次特征在 12 步 beam 边缘外推发散，退化到 `394.4 / 500.0 / 284.4`；默认仍 `forest`；
- `value_td_truncated="bootstrap"` 是截断 episode 的“续接”近似，可能高估有限 replay 的尾部 value；`"mc"` 保留 MC return，作为 opt-in 对照；
- `stage_search=True` + `stage_tie_break=True` 可消除 DelayedCartPole r6 误干预（`444.6/500/343.4 → 500/500/500`），但默认 stage 仍关闭。

### 7.2 仍未修/研究级

| 项 | 位置 | 状态 |
|---|---|---|
| discounted risk 是 policy-dependent value，不是 hazard | `forest_field` + planner | 未修；绝对风险仍受 base rate 影响 |
| `augment_quadratic` 同时改 value/risk forest | `forest_field._expand` | 未修；risk-on 的 value 对比仍混淆 |
| `replay_size<=0` 被替换为 total | `factory` | 未修；replay 语义 |
| region learning 在 `predicted=None` 不更新 | `loop` | 未修；node/region growth opt-in |
| taxonomy precision 统计 oracle edges | `state_taxonomy` | 未修；serve precision 仍可能低 |
| taxonomy selection/reporting 复用 validation | `state_taxonomy` | 未修 |
| parent abstraction 目标与 serve spec 不一致 | `state_taxonomy` | 未修 |
| history context serve 时 zero-pad | `history_context` | 未修 |
| risk 项仍用 planner `gamma`，不是 `pain_gamma` | `sequence_planner` | 部分修（value_gamma 已独立；risk_gamma 未接） |
| `pain_gamma` 默认 .80、`pain_horizon=1` | `factory` / `forest_field` | 默认仍是 myopic；gated rules 补偿 |
| `risk_weight=100` 仍压过 value | planner | 默认未改；terminal/blend 下 CartPole 可工作 |
| TD value 需要更多轮次 | `forest_field` / `loop` | 固定 `rounds=4` 会低估；r8 才收敛 |
| residual value model 在 DelayedCartPole 外推发散 | `forest_field._quad_design` | 默认 forest；residual 仅 Flappy 等低维任务 opt-in |
| stage gating 仍是 opt-in | `stage_bridge` / `loop` | `stage_search=False`；开 stage 可改善 DelayedCartPole r6 |

### 7.3 默认值值得怀疑的点

1. **`value_weight`**：库默认 `1e-4`，CartPole 探针用 `.01`；两者相差 100×，但因为 `risk_weight=100`，value 仍常被压过。
2. **`pain_gamma=0.80`**：比诊断使用的 `.99` 更 myopic；默认 forest 的 1-step target 更短。
3. **`risk_target="horizon"`**：默认仍是 1-step + rules；discounted 风险是 opt-in。
4. **`risk_weight=100`**：不是标定后的比例，是历史默认；`blend` 下能工作，但不一定最优。
5. **`cold_start_mode`**：库默认 `alternate`，直接 `DiverseColdStartBehavior` 默认仍是 `random`；两者不一致，注意调用路径。

---

## 8. 问题定位指南

### 症状：CartPole 早期失败 / 不居中

检查：

1. `risk_combine` 是否 `gated`/`fallback`，`risk_forest_threshold`；
2. `_pain_packed` 是否为 None（规则静默）；
3. `value_aggregation` 是否 `blend`/`terminal`，`value_blend`；
4. `fine_steps` 是否 1（max_history=0）；
5. 运行 `probes/architecture_cartpole_risk_root_cause.py` 看 risk wall + planner cost。

### 症状：Flappy 帧数低

检查：

1. `max_history` 是否 4（不能用 0）；
2. `value_aggregation` 试 `sum` / `blend .25`（terminal 对 Flappy 差）；
3. `risk_combine` 试 `rules_only` / `gated .8`；
4. `cold_start_mode` 试 `first`/`alternate`；
5. seed100 vs seeds0–2 的方差。

### 症状：risk 恒 0

检查：

1. `rules_` 是否非空但未命中；
2. `_pain_packed` 是否 None；
3. `risk_combine` 是否为 `rules_only`；
4. `effective_risk_target` 是否是 `horizon`（ridge 会强制 discounted）；
5. 用 root-cause probe 打印 `risk_wall`。

### 症状：planner 行为像纯 risk / 纯 value

检查：

1. `risk_weight` vs `value_weight`（默认 100 vs 1e-4/.01）；
2. `risk_stat`（max/sum/max_plus_sum）；
3. `value_aggregation`（sum/terminal/blend）；
4. 打印 `Plan.components` 的 `max_pain/sum_pain/sum_value/last_value`。

### 症状：eval 与训练不一致

检查：

1. `StageBridge.read_only` 是否在 `evaluate` 中生效；
2. `reset_run_state()` 是否清空 snapshots/behavior；
3. `System.evaluate` 的 `seed_base` 是否与训练 seed 冲突。

---

## 9. 复现命令

```powershell
# CartPole 根因
$env:PYTHONPATH='D:\workspace\code\algo-core'
.venv\Scripts\python.exe -u -m probes.architecture_cartpole_risk_root_cause `
  --seeds 0,1 --workers 2

# CartPole generic 5-seed
.venv\Scripts\python.exe -u -m probes.architecture_cartpole_risk_head_compare `
  --seeds 0,1,2,3,4 --models forest --risk-weight 100 `
  --risk-target horizon --risk-stat max_plus_sum `
  --value-aggregation blend --value-blend 0.25 `
  --risk-combine gated --risk-forest-threshold 0.8 `
  --cold-start-mode alternate `
  --workers 5 --worlds 20

# 跨任务回归（建议 --worlds 3-5，10 会很慢）
.venv\Scripts\python.exe -u -m probes.architecture_cross_task_regression `
  --tasks flappy,pendulum,cartpole_lag2 `
  --seeds 0,1,2 --workers 9 --worlds 3

# 全部相关单测
.venv\Scripts\python.exe -m unittest `
  tests.test_state_taxonomy tests.test_outcome_head tests.test_event_context `
  tests.test_history_context tests.test_predictive_state tests.test_search_stack `
  tests.test_stage_memory tests.test_stage_feedback
```

关键结果文件：

```text
results/cartpole_terminal_fine1_10seed.json
results/cartpole_alt_gated8.json
results/cartpole_alt_gated8_blend25.json
results/cartpole_terminal_risk0_10seed.json
results/flappy_seed100_ab.log
results/flappy_cold_gate_ab.log
results/flappy_value_ab.log
results/cross_task_regression_final.json
```

---

## 10. 结论与建议

1. **核心机制可用**：本地 transition + terminal pain 自监督 risk + terminal/blend value 在 CartPole 稳定接近 cap；Pendulum 全通。
2. **generic 默认是折中，不是每任务峰值**：CartPole 456 vs terminal 485；Flappy 1550 vs 旧单 seed 2000。
3. **下一步最值得做的不是再调一个固定默认，而是 held-out 选择器**：
   - 同一套代码评估 `terminal/sum/blend`、`rules/gated`、`alternate/first`；
   - 用验证 rollouts 选择；
   - 这样才是真正的 task-agnostic adaptation。
4. **如果要继续查 Flappy**：优先看 value endpoint 误差和 seed 方差，而不是继续改 risk 权重；`terminal` 对 Flappy 的失败是 value head 误差，不是 reward 缺失。
5. **默认栈保持当前 generic**；所有旧行为（sum/rules_only/first）仍可 opt-in，便于复现旧基线。

### 2026-12-09 验证（当前 HEAD：boundary credit + TD fixes + eval rule-uses read-only + `value_td_truncated`）

| 任务 | 当前 HEAD | 参考 |
|---|---:|---:|
| CartPole 5 seeds × 20 worlds | **456.3** / median 500 / per-seed `[500,500,500,500,281.6]` / pain .14 | 456.3（完全一致） |
| Flappy seeds 0–2 × 5 worlds | **1678.7** / per-seed `[2000,1036,2000]` | 1550.4（10 worlds） |
| Flappy seed100 × 10 worlds | 1125.7 / pain 1.0 | 1301–1429（10 worlds） |
| Pendulum lag0 | 400 / 400 / 400 | 400/400/400 |
| DelayedCartPole lag2 | 394.6 / per-seed `[351.4,332.4,500]` | 386.4 |

- CartPole 与修改前**完全一致**，`LocalForestValue.read_only` / `value_td_truncated` 未影响默认行为；
- Flappy seeds0–2 高于 10-worlds 旧值（worlds 减半 + seed 方差），seed0 仍是 cap；
- Flappy seed100 单次 1125.7 略低于 1301–1429，属于单 seed/单 run 方差；
- Pendulum / DelayedCartPole 无回归。

结论：**当前 HEAD 无任务级回归**。

---

*本文档与 `docs/logic-bug-audit.md`、`docs/hierarchical-state-design.md` 2.23/2.24 配套。*
