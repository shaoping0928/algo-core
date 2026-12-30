# V2 统一自身接口：实现进度与验证记录

更新时间：2026-12-29

上一轮归档基线提交：`ecbde04`（后续阶段以 `git log` 最新 self-interface 提交为准）

实现目录：`core/self_interface/`

配套设计文档：

- [self-interface-contract.md](self-interface-contract.md)：V2 理论保留边界与契约
- [self-interface-detailed-design.md](self-interface-detailed-design.md)：分层、生命周期与接口详细设计
- [self-interface-isa.md](self-interface-isa.md)：能力汇编层（ISA）设计与实现细节
- [self-interface-architecture.md](self-interface-architecture.md)：V2 架构收敛目标
- [自身接口闭环审查](self-interface-wiring-audit.md) 记录独立入口和 V2 宿主的动作对照、反馈归因缺口及复现方法。

---

## 1. 当前目标与边界

本阶段目标是在不破坏 V2 理论性质和默认路径的前提下，把系统自身监视、被动预测、残差反馈、组件接入、内部控制、图编辑、检查点与回放统一收敛到 `core/self_interface/`。

保留的 V2 理论：

1. 一个统一状态空间：外部任务状态与自身通道、属性、残差、控制层在同一快照视图中读取；
2. 真实转移驱动学习：程序执行和被动预测只产生 staged 候选，不伪造真实转移；
3. 一个闭环：观察 → 预测/触发 → 决定 → 真实反馈 → 结算；
4. 预测与控制统一：预测、属性、残差、内部控制共享同一快照时钟和版本；
5. 真实后果优先：内部控制不能只优化内部分数，需显式权限、预算和 receipt；
6. 有限且任务无关：容量、预算、深度、调用、历史都有上限，不引入任务 ID 或任务专用分支；
7. 默认路径兼容：`self_interface` 未启用时 V2 默认行为不变。

---

## 2. 模块实现进度

### 2.1 ISA 与程序执行

| 模块 | 状态 | 内容 |
| --- | --- | --- |
| `isa.py` | 已完成 | `Effect / ValueType / OperandRef / InstructionSpec / Instruction / ProgramSpec`；严格类型、有限数值、输出映射、`metadata` 来源信息 |
| `machine.py` | 已完成 | `ProgramRuntime` 静态校验与受限执行器；fuel/cost/depth 上限；分支/循环；动态 `call`；递归循环拒绝；staged 输出；错误转 `ProgramError` |
| `intrinsics.py` | 已完成 | `SnapshotView / EdgeView`；`snapshot_read / predict / emit_prediction / emit_attribute / propose_operation / query_residual / current_cost / remaining_fuel`；图原语 `neighbor_reduce / edge_weight / edge_update / bind_edge / unbind_edge` |
| `composition.py` | 已完成 | `ProgramCall / compose_programs` 静态宏内联；label/temp 命名空间化；输入输出绑定；effect/fuel/depth/cost 汇总；来源 metadata |
| `capabilities.py` | 已完成 | `CapabilitySpec / CapabilityLibrary`；id/version 注册解析；authority 上限；`required_authority`；动态 `call` 依赖解析 |
| `programs.py` | 已完成 | `scalar_change_program`、`threshold_gate_program`、`passive_prediction_program`、`residual_gate_program`、`self_monitor_program` |

关键约束已经落实：

- 程序不能写核心 `φ`，不能直接执行外部动作，不能绕过控制层直接执行内部操作；
- 所有副作用先进入 staged buffer，由宿主/生命周期阶段提交；
- effect 等级严格控制：`pure < read < emit < propose < system`；
- `ProgramRuntime.validate` 检查参数、arity、类型、label/target、地址引用、effect、调用深度、递归；
- 动态 `call` 共享顶层 fuel/cost，固定版本调用不被后续新版本静默替换；
- 静态组合保留子程序来源与版本 metadata。

### 2.2 组件协议与能力绑定

`protocol.py` 现状：

- `ChannelSpec / ActionSpec / ComponentSpec / UnifiedComponent / ComponentAdapter`；
- `ComponentSpec.programs` 声明组件能力；
- `ComponentRegistry`：
  - 注册/校验/命名冲突检查；
  - `read / read_by_layer / invoke / settle`；
  - `programs / program_spec / execute_program`；
  - `bind_node_bank / annotate`；
- `ActionSpec.program / program_version`：
  - 可将动作绑定到本组件或 qualified capability；
  - 注册时解析并固定版本；
  - `action_program / execute_action_program` 提供显式程序入口；
  - 注册失败保持 registry/library 原子性。

组件通道、动作、程序命名空间均通过 `ComponentRegistry` 统一管理；兼容 `core/arch/component_protocol.py` 重导出。

### 2.3 V2 快照、属性与残差

| 模块 | 状态 | 内容 |
| --- | --- | --- |
| `adapters.py` | 已完成 | `build_snapshot_view`：从 V2 `State / NodeBank / ComponentRegistry / PassiveAttributeField / EdgeBank / ProgramAttributeStore / ProgramGraphStore` 构建只读 `SnapshotView`；值复制、边确定性排序、`max_edges` 上限 |
| `attributes.py` | 已完成 | `AttributeEntry / ProgramAttributeStore`：按 `(layer, key)` 提交 staged 属性；pending/settled；覆盖计数；容量淘汰；只读映射 |
| `residual.py` | 已完成 | `PendingPrediction / ResidualReport / ResidualTracker`：冻结预测、`due_clock = clock + horizon`、只结算一次、persistence baseline 对比、缺失/非法/形状错误显式 invalid、pending 容量淘汰、episode cancel、per-target error EMA |
| `audit.py` | 已完成 | `ProgramAuditEntry / ProgramAuditLog`：有界审计，记录 capacity/version/authority/clock/version/cost/fuel/staged 计数/错误 |

属性与残差边界：

- 被动属性和程序属性均不写入核心 `φ`；
- `SnapshotView` 中合并被动层与程序属性层，但来源与 key 分层保留；
- 预测只作为 pending record 或 invalid/cancelled report 存在，不作为事实样本；
- 缺失 target 计为 invalid，不计为 0 误差；
- 残差统计只维护误差 EMA 与 baseline 对比，不被直接当作控制权限。

### 2.4 步进生命周期与 loop 集成

`session.py`：

- `ProgramTrigger`：常量 `inputs` + 快照引用 `input_refs`（`core / self / attr / residual`）；
- `StepReport`：触发结果、失败、残差结算、预测/属性提交、staged proposals/edge updates/graph edits、control report、graph report。

`interface.py`：

- `SelfInterfaceConfig` 单入口聚合：
  - `unified`
  - `passive`
  - `components`
  - `audit_capacity`
  - `attribute_capacity`
  - `residual_capacity`
  - `max_pending_predictions`
  - `program_triggers`
  - `internal_control`
  - `edge_capacity`
  - `edge_receipt_capacity`
  - `max_graph_edits_per_step`
  - `replay_capacity`
- `SelfInterface` 生命周期：
  - `begin_step(snapshot, predictor=None)`：结算到期预测，在冻结快照上执行全部 triggers，统一提交属性与 pending predictions，运行内部控制/图编辑提交；
  - `finish_step(snapshot)`：在真实下一快照结算到期预测并推进 clock；
  - `end_episode(reason)`：取消未到期预测；
  - `reset_runtime_state()`：清空 clock/audit/attributes/residuals/control/edges/replay，保留能力与触发器；
  - `execute_capability(...)`：显式执行能力并写审计；
  - `evaluation_shadow()`：创建隔离只读诊断副本，强制 control 为 `shadow`；
  - `checkpoint()` / `load_checkpoint()`：JSON-safe 状态序列化与原子恢复。

`loop.py` 集成：

- 仅当配置了 triggers 或存在 pending predictions 时运行生命周期；默认 `self_interface=None` 或未配置 triggers 时行为不变；
- pre-action 构建冻结 `SnapshotView` 并执行 `begin_step`；
- 真实下一状态构建快照并执行 `finish_step`；
- 摘要写入 `transition.info["self_interface"]`（含 `control_mode / control_receipts / control_selected / graph_receipts / graph_applied`）与 `transition.info["self_interface_settled"]`；
- episode 边界和 `collect_round` 结束取消未结算预测；
- 保留 `System.build_self_snapshot` / `System.execute_self_capability` 显式入口；
- `reset_run_state` 重置运行时状态；
- `replay_capacity > 0` 时记录真实 step 快照、action、signal，用于离线生命周期回放。

### 2.5 内部控制与图编辑提交

`control.py`：

- `InternalControlConfig / InternalController / OperationReceipt / ControlReport`；
- `off / shadow / live` 权限模式，默认 `off`；
- 消费 `propose_operation` staged proposals：
  - 校验 clock/state_version、action 声明、最低 score；
  - 确定性排序 `(-score, cost, action, index)`；
  - 受 `max_candidates / max_executions_per_step / max_step_cost / history_capacity` 限制；
  - shadow 只生成选择 receipt，不执行；
  - live 通过绑定 capability 程序（经 `SelfInterface.execute_capability` 审计）或组件 `invoke` 边界执行；
  - 未知动作、过期、低分、预算不足、执行失败均产生明确 receipt；
- `select_scored(...)` 共享打分策略：
  - 统一 `off / shadow / live`、确定性 argmax、baseline margin 回退；
  - `InternalController.select_scored`、`RetentionControlPolicy` 与 `PointerRetention._unified_choice` 共用。

`retention.py`（规则池 retention 组件化）：

- `RetentionControlPolicy`：
  - 封装 mode/margin/baseline 的 `select_scored` 决策；
  - `frame_control(...)` 生成 `frame.control` 元数据（mode/baseline_kind/baseline_preferred/selected/scores）；
  - `apply(choice, decision)` 在 shadow/off 时原样返回 choice，live 时执行 baseline 或选中动作变换。
- `PointerRetention` 支持注入 `control_policy`；未注入时按 unified model 配置构造默认策略，保持既有默认行为。
- `RetentionComponent`：
  - 通过 `ComponentRegistry` 暴露有界状态通道：`mode_live / policy_count / min_pairs / applied / evaluated / active / active_applied / active_waiting / following / last_gain / last_review_gain`；
  - 暴露声明的内部选择动作：`keep` + policy kinds（`swap`，以及 `defer=True` 时的 `defer`）；
  - 支持直接传入 retention 对象或惰性 resolver；可选显式 `execute(action, context)` 处理函数，未提供时调用报错，不默认修改状态。
- `factory.py`：`component_protocol=True` 且配置 retention 时自动注册 `retention` 组件，使用惰性 resolver 绑定运行中的 `planner.stage_recall.rules.retention`，动作 kinds 与 `RetentionConfig.defer` 一致。

`graph.py`：

- `ProgramGraphStore / GraphEditReceipt / GraphCommitReport / GraphWritebackReceipt / GraphWritebackReport`；
- `edge_update / bind_edge / unbind_edge` 的 staged 输出按 control mode 处理：
  - `off` 忽略；
  - `shadow` 只记录 receipt；
  - `live` 写入有界 overlay；
- 支持权重覆盖、tombstone unbind、重新 bind 清除 tombstone、确定性容量淘汰；
- `snapshot_edges(base_edges)` 合并进快照图；`build_snapshot_view(..., program_edges=...)` 与 `System.build_self_snapshot` 已接入；
- **EdgeBank 统一写回/回写**：
  - `EdgeBank` 新增受控 explicit-edge API：`set_explicit_edge / block_explicit_edge / unblock_edge / clear_explicit_edge`；
  - 显式边使用 `fixed_weight` 与 `sign`（权重可超过 1、可为负），不参与 support 归一化；清除 override 时恢复原始 host 权重与 sign；
  - tombstone 保存被隐藏的 host edge，unblock 时恢复原对象与统计；
  - `ProgramGraphStore.bind_edge_bank(edge_bank)` 绑定 host；live commit 自动把可表达的边镜像到 EdgeBank（整数节点 key + `EDGE_KINDS`），shadow/off 仍不写 host；
  - 不可表达的 key/kind（组件通道名或自定义 kind）保持 overlay-only，可由 `writeback_to_edge_bank()` 返回 `applied/skipped` 明细；
  - factory 自动把 `self_interface.edges` 绑定到 `system.edge_bank`，因此 V2 内部算法（NodeFeatureMap、planner 等）也能看到受控程序图编辑；
  - `reset_runtime_state` / `clear_edges` 会清理本 store 写回的 host override 与 tombstone；checkpoint 恢复时先清理旧 override，再按恢复的 overlay 重新同步 host。

### 2.6 检查点、回放与评测诊断

`checkpoint.py`：

- `CHECKPOINT_VERSION = 1`；
- JSON-safe tagged codec：`MISSING / ndarray / tuple / list / map / 数值`，拒绝非有限值；
- `checkpoint_self_interface / restore_self_interface`：
  - 保存并校验 clock、capability 签名、triggers、audit、attributes、residual pending/reports/stats、graph overlay/receipts、control receipts、replay log；
  - 校验 schema version、capability 签名、容量配置、字段值域；
  - 先完整校验和构造，后原子提交，失败不改当前状态；
  - **control 权限模式不随 checkpoint 恢复**，避免检查点授予控制权；
  - 恢复后的 pending predictions 可按正常 `finish_step` 继续结算。

`replay.py`：

- `ReplaySignal / ReplayStep / ReplayResult / ReplayLog / EnvironmentReplayMismatch / EnvironmentReplayResult`；
- `ReplayStep` 保存 episode/step/action/signal、seed、可选 raw observation/next_observation + 克隆的 before/after `SnapshotView`；
- `ReplayLog` 固定容量，capacity=0 禁用；append/record 深拷贝隔离；
- `ReplayLog.replay(target_interface)` 在隔离目标（如 `evaluation_shadow()`）上重放 `begin_step/finish_step`，在 episode 边界和回放结束调用 `end_episode`；
- `ReplayLog.replay_environment(env_factory, verify=True, stop_on_mismatch=False, max_episodes=None)` 用记录 seed 重新构造环境并按记录 action 重放，比较 observation/next_observation/dopamine/pain/done，输出 `EnvironmentReplayResult`（支持 `ok`、mismatch 明细、verified=False 仅重放）；
- 快照/step 支持 JSON-safe 编解码并纳入 checkpoint；`collect_round(replay_capacity>0)` 记录 seed 与 raw observations。

`evaluation.py` 与 `evaluate`：

- `new_shadow_diagnostic / record_shadow_reports / merge_shadow_diagnostic / shadow_diagnostic_summary` 统一诊断 schema 与汇总；
- `ReviewShadowCollector` 提供线程安全聚合，挂载到 `_stage_review_view()` 并在嵌套 view 间共享；
- 常规 `evaluate(details=True)`：
  - 存在 triggers 时创建 `evaluation_shadow()`；
  - 每个 world 独立 reset shadow；pre-action 运行 `begin_step`，真实下一状态运行 `finish_step`，world 结束 `end_episode`；
  - 聚合输出 `result["self_interface"]`，字段包含 `mode/worlds/steps/triggered/failures/failure_samples`、预测 issue/settled/valid/improved/invalid/cancelled、mean error/baseline_error/gain、control/graph receipts、audit events；
- review / paired 路径：
  - `_evaluate(review=True)` 在存在 triggers 且 review view 有 collector 时运行同样的隔离 shadow，每个 rollout 结束后 merge 到 collector；
  - `review_world_rule_control / review_search_control / review_stage_progress_control / review_fast_risk / review_event_rule_control` 在 collector 有活动时附加 `report["self_interface"]`；
  - 没有 triggers 的 review 流程不运行 shadow、不新增报告字段；
- 均不修改真实 `SelfInterface` 的任何动态状态；`details=False` 的普通 evaluate 不运行诊断。

---

## 3. 提交记录

本轮实现按切片提交（从旧到新）：

| 提交 | 内容 |
| --- | --- |
| `8fa89c0` | bounded capability ISA runtime and tests |
| `a443637` | graph ISA intrinsics, program composition, component capabilities |
| `6f5bf77` | execution audit, V2 snapshot adapter, action capability bindings |
| `89982f7` | program lifecycle, attribute store, residual settlement, loop triggers |
| `0c01131` | opt-in internal control policy with receipts and budgets |
| `a1eca8f` | bounded graph edit commit overlay under control modes |
| `f75587e` | bounded dynamic program call and recursive-cycle checks |
| `b60cab6` | JSON-safe checkpoint and atomic runtime restore |
| `21b2bcb` | shared scored internal selection policy with retention |
| `7e3d5ce` | isolated shadow diagnostics for detailed evaluation |
| `ecbde04` | bounded real-step replay log and lifecycle replay |
| `f3e36ef` | shadow diagnostics for review and paired evaluations |
| `15a0095` | componentized retention policy and exposed retention state/actions |
| `44a04ca` | fix edge canonicalization, review bookkeeping, and replay validation |
| `7d87cbb` | actual task training smoke probe for the self-interface layer |

更早的原型检查点：`d4a5008`。

---

## 4. 测试与验证矩阵

当前相关回归命令共 **159 项测试通过**。其中本轮 self-interface 专项测试 84 项：

| 测试文件 | 项数 | 覆盖重点 |
| --- | ---: | --- |
| `tests/test_self_interface_isa.py` | 19 | 类型、地址、参数、预算/异常、图原语、staged 无副作用、effect ceiling |
| `tests/test_self_interface_capabilities.py` | 7 | 能力注册/版本/authority、内建程序、residual gate、self monitor |
| `tests/test_self_interface_composition.py` | 7 | 静态组合、标签重命名、effect ceiling、组件程序注册/注销/原子性 |
| `tests/test_self_interface_runtime.py` | 5 | 审计、V2 snapshot 构建、System facade、action 程序绑定与版本固定 |
| `tests/test_self_interface_lifecycle.py` | 8 | 属性提交、残差结算、begin/finish 生命周期、冻结快照隔离、loop trigger 集成 |
| `tests/test_self_interface_control.py` | 5 | off/shadow/live、预算、receipt、失败隔离、共享打分选择策略、live action staged 输出提交 |
| `tests/test_self_interface_graph_control.py` | 4 | 图 overlay 提交、shadow/live、tombstone、容量、快照合并、loop 集成 |
| `tests/test_self_interface_graph_convergence.py` | 3 | EdgeBank explicit override/block 恢复、ProgramGraphStore 绑定/写回/清理、factory 与 checkpoint 同步 |
| `tests/test_self_interface_dynamic_call.py` | 3 | 动态调用预算/深度/递归/类型/effect、能力库解析、staging 透传 |
| `tests/test_self_interface_checkpoint.py` | 3 | codec、完整状态快照往返、恢复后结算、校验与原子性 |
| `tests/test_self_interface_evaluation.py` | 3 | evaluation_shadow 隔离、details shadow 诊断、无副作用验证 |
| `tests/test_self_interface_review_diagnostics.py` | 3 | review collector 隔离/聚合、review 方法附加报告、诊断 merge/summary |
| `tests/test_self_interface_retention.py` | 5 | retention 组件通道/动作/执行路由、控制策略边界与校验、策略注入、factory 自动注册与惰性同步 |
| `tests/test_self_interface_replay.py` | 6 | replay step/codec、容量/克隆、collect_round 回放一致性、环境 seed/action 回放与 mismatch、checkpoint 集成 |
| `tests/test_self_interface_package.py` | 3 | 新包导出、旧 wrapper 兼容、单入口配置、共享能力库 |

此外以下既有回归测试仍通过：

- `tests.test_arch_component_protocol`
- `tests.test_arch_unified_self`
- `tests.test_arch_passive_attributes`
- `tests.test_arch_relationships`
- `tests.test_internal_transitions`
- `tests.test_input_nodes`
- `tests.test_pointer_retention`
- `tests.test_pointer_search`
- `tests.test_operation_system`

另外单独运行 `tests.test_architecture` 共 100 项通过（EdgeBank / NodeBank / feature 核心回归）。

最近一次综合验证命令：

```powershell
.\.venv\Scripts\python.exe -B -m unittest `
  tests.test_self_interface_isa `
  tests.test_self_interface_capabilities `
  tests.test_self_interface_composition `
  tests.test_self_interface_runtime `
  tests.test_self_interface_lifecycle `
  tests.test_self_interface_control `
  tests.test_self_interface_graph_control `
  tests.test_self_interface_graph_convergence `
  tests.test_self_interface_dynamic_call `
  tests.test_self_interface_checkpoint `
  tests.test_self_interface_evaluation `
  tests.test_self_interface_review_diagnostics `
  tests.test_self_interface_retention `
  tests.test_self_interface_replay `
  tests.test_self_interface_package `
  tests.test_arch_component_protocol `
  tests.test_arch_unified_self `
  tests.test_arch_passive_attributes `
  tests.test_arch_relationships `
  tests.test_internal_transitions `
  tests.test_input_nodes `
  tests.test_pointer_retention `
  tests.test_pointer_search `
  tests.test_operation_system -q
```

结果：`Ran 159 tests ... OK`，`py_compile` 与 `git diff --check` 通过。

补充：扩展 review / 控制回归与核心架构回归共 142 项通过（含 `tests.test_arch_stage_control_review`、`tests.test_arch_control_attribution`、`tests.test_reflection_system`、`tests.test_arch_risk_control`、`tests.test_arch_event_control_stage2`、`tests.test_world_rule_review`、`tests.test_architecture`）；加上 `tests.test_stage_recall` 等 retention/factory 相关回归共 54 项通过。

### 契约不变量对应关系

| 不变量 | 实现位置 | 验证 |
| --- | --- | --- |
| 单快照 | `adapters.build_snapshot_view`；`begin_step` 全 trigger 共用冻结 snapshot | `test_frozen_snapshot_prevents_same_step_attribute_feedback` |
| 一步因果 | staged 输出不写 core；预测按 `due_clock` 结算 | `test_prediction_lifecycle_begin_finish_and_episode_cancel` |
| 预测冻结/只结算一次 | `PendingPrediction` immutable；`ResidualTracker.settle` 移除 pending | `test_issue_settle_baseline_gain_invalid_and_horizon` |
| 评测冻结 | `evaluation_shadow` 独立 stores + 强制 shadow；真实 checkpoint 前后相等 | `test_evaluate_details_runs_isolated_shadow_diagnostics_without_mutation` |
| 被动无权限 | ISA 只能 emit pending/attribute/proposal；无 core 写指令 | ISA/control/graph 测试 |
| 内部操作显式计费 | `InternalController` cost/attempts 预算与 receipts | `test_off_shadow_live_selection_budgets_and_execution` |
| 图编辑受控提交 | `ProgramGraphStore` shadow 只记账、live 才提交 | `test_commit_modes_update_bind_unbind_and_snapshot_merge` |
| 有界 | audit/attributes/residuals/graph/replay/triggers 容量与方法深度上限 | 各模块测试 |
| 默认隔离 | 未启用 self interface 时不运行 triggers/不改变行为 | 既有工厂与自身接口测试 |
| 可恢复/可回放 | checkpoint 原子恢复；ReplayLog 在 shadow 重放 | checkpoint/replay 测试 |

### 实际任务训练测试（2026-12-30）

新增 `probes/self_interface_task_training_probe.py`，在真实 `DelayedCartPole` 闭环任务上对比
`baseline` 与 `self_interface` 两臂（相同种子、相同 held-out 评测世界）：

- 命令：`python -B -m probes.self_interface_task_training_probe --tasks cartpole --seeds 0 --arms baseline,self_interface --rounds 4 --frames-per-round 500 --worlds 3 --unified-epochs 8 --out results/self_interface/task_training.json`
- 训练：`seed=0`，4 轮 × 500 帧，评测 `seed_base=2_000_000`、3 个世界、cap=500。
- 两臂 held-out `mean_steps` 同步变化：
  - 初始 `9.67` → round1 `149.0` → round2 `112.3` → round3 `132.3` → round4 `185.3`；
  - 最终 `mean_net_return = 183.3`，`pain_rate = 1.0`（尚未达到 cap，但较初始显著提升）。
- `self_interface` 臂（`components + passive + unified`、4 个 trigger、shadow control、graph edits、replay）：
  - 2000 帧共执行 8000 次 trigger，`failed = 0`；
  - 2000 次 attribute 提交、2000 次 prediction 签发；residual 最近 64 条报告全部 `settled`，平均误差 `0.00804`；
  - 2000 次 shadow control receipt 与 2000 次 graph shadow receipt；graph overlay 未被 live 写入（`graph_applied = 0`）；
  - replay 记录填满容量 `1024/1024`；
  - `UnifiedSelfModel` 在 2000 个样本上完成拟合，`state_mae = 0.01330`，对照 baseline `state_baseline_mae = 0.29528`；
  - 最终 `evaluate(details=True)` 隔离 shadow 诊断：3 worlds / 556 steps / 2224 triggers / 556 valid predictions / 0 failures；
  - 耗时 `203.86s`，baseline `199.44s`（约 +2%）。
- 两臂逐轮训练/评测指标完全一致，说明在控制关闭、被动属性隔离的条件下，启用自身层没有改变真实任务上的默认决策行为。

多任务扩展（`seed=0`，2 轮 × 500 帧，held-out 2 世界，结果分别在
`results/self_interface/multitask_cartpole.json`、`multitask_pendulum.json`、
`multitask_flappy.json`）：

| 任务 | 初始 mean_steps | round 1 | round 2 | 提升 | 最终 mean_net_return |
| --- | ---: | ---: | ---: | ---: | ---: |
| DelayedCartPole | 10.0 | 98.5 | 111.0 | +101.0 | 109.0 |
| DelayedPendulum | 26.5 | 385.0 | 400.0 | +373.5 | 400.0 |
| Flappy（lag=3） | 25.0 | 72.0 | 112.0 | +87.0 | 110.0 |

三个任务的 `baseline` 与 `self_interface` 指标逐轮一致；自身层每任务 1000 训练帧上
执行 4000 次 trigger、0 失败，签发 1000 次 prediction、提交 1000 次 attribute，
最近 64 条 residual 报告全部 `settled`，shadow control / graph receipt 各 1000 次且
未写入 host（`graph_applied=0`），replay 1000/1024；`UnifiedSelfModel` 全部完成拟合，
`state_mae` 分别为 0.01913 / 0.01080 / 0.01298（对照 baseline 0.29311 / 0.34706 / 0.02299）；
最终 `evaluate(details=True)` 隔离 shadow 在三个任务上均 0 failure。

最新 self-interface 实时层 Flappy 5000 帧测试（`probes/flappy_5000_self_interface.py`，
10 轮 × 500 帧，真实自操控反馈，canonical Flappy 配置，held-out seeds 200..204）：
- 启用 `components + passive + unified`、4 个 ISA trigger、live 内部控制、live 图编辑和 replay；
- 5000 帧真实训练中 20000 次 trigger 全部成功，0 failure；5000 次 prediction 全部
  `settled`（平均误差 0.01432），5000 次 attribute 提交，5000 次 live control receipt
  全部 `executed`，5000 次 live graph receipt 全部 `applied`；replay 512/512；
- `UnifiedSelfModel` 拟合 4096 样本，`state_mae=0.00998`，对照基线 0.15530；
- 5 个 held-out 世界评测：平均 `630.2` 帧、中位 `552` 帧、平均通过 `7.0` 管道，
  0 个达到 2000 帧 cap，5 个死亡；对比同配置未启用 live 自身层的 canonical 结果
  `1239.6` 帧，说明当前选定的 live graph/control 程序在 Flappy 上产生了明显负向
  影响，但自身层生命周期、预算、审计、残差、回放和 shadow 诊断链路无失败；
- 最终 `evaluate(details=True)` 隔离 shadow：3 worlds / 2696 steps / 10784 triggers /
  0 failures / 2696 valid predictions。

最新独立运行入口（不经过 `core.arch.System` / `System.fit`）：
- 新增 `core/self_interface/standalone.py`：自有 `SelfInterfaceRuntime` 和
  `OnlineFlappyController`，预测器使用新包内的 `LayeredTransitionPredictor`（带线性
  skip 残差）；运行时直接调用新包的 ProgramRuntime / CapabilityLibrary / 属性 /
  残差 / InternalController / ProgramGraphStore / ReplayLog；
- `probes/flappy_5000_standalone_self_interface.py` 在真实 Flappy 上完成 5000 帧
  自操控真实反馈训练（94 局、10 次模型更新、4 个 ISA trigger 共 20000 次 0 失败、
  5000 次 control 执行、graph 写回 64 次 applied、replay 512/512、512 步回放校验通过）；
- 8 个独立 held-out 世界（seeds `9100..9107`, cap=500）：平均 `500.0` 步、全部到达
  cap、平均 `5.0` 个管道；额外 20 世界（seeds `100..119`）平均 `459.8` 步、17/20
  到达 cap；随机策略基线平均 `11.45` 步；耗时 `7.94s`。

最新独立入口多任务评测（`probes/multitask_standalone_self_interface.py`，
每任务 5000 帧真实自操控反馈，3 个训练种子，8 个 held-out 世界，无 V2 `System.fit`）：

| 任务 | 观测/动作/cap | 3 种子 held-out 平均步数 | 随机基线 | 平均通过/结果 |
| --- | --- | ---: | ---: | --- |
| DelayedCartPole | 5 / 2 / 500 | `483.7` | 18.6 | 基本到 cap |
| DelayedPendulum | 3 / 3 / 400 | `62.0` | 69.5 | 尚未稳定超过随机 |
| Flappy | 6 / 2 / 500 | `318.0` | 11.4 | 平均 2.96 管道，单种子可到 cap |
| DelayedMountainCar | 3 / 3 / 200 | `200.0` | 200.0 | 未通过任何目标，仍超时 |

所有任务与种子上：新包 standalone runtime 的 ISA trigger、live control、graph edit、
residual、replay 均 0 失败；`self_interface` 资源容量均有界。

逐帧在线更新对照（`--update-mode online`，同一 5000 帧预算）：
- 将每 500 帧的批量线性 ridge + MLP 重训改为逐帧 RLS 线性更新 + TD hazard
  目标，每任务实际 `online_updates=5000`；
- 3 种子 held-out 平均步数变化：
  - CartPole：`483.7 → 11.2`（显著退化）
  - Pendulum：`62.0 → 204.3`（种子 0 达 400 cap，但种子间方差仍大）
  - Flappy：`318.0 → 25.9`（显著退化）
  - MountainCar：`200.0 → 200.0`（仍未解决）
- 单任务耗时约 `3.4~4.5s`，相比批量版 `4.3~8.2s` 有所下降；但该对照同时
  改变了预测器容量（MLP→线性 RLS）与 hazard 目标（episode 反算→TD bootstrap），
  因此不能单独归因为“逐帧频率”本身。

退化原因诊断（`probes/standalone_update_diagnosis.py`，seed 0）：
- `batch_current`（线性 ridge + MLP）：CartPole `455.25` / Flappy `500.00`
- `batch_linear`（仅线性 ridge，无 MLP）：CartPole `9.38` / Flappy `25.00`
- `online_episode`（逐帧 RLS + episode hazard）：CartPole `9.38` / Flappy `25.00`
- `online_td`（逐帧 RLS + TD hazard）：CartPole `12.00` / Flappy `25.00`
- `online_td_std`（逐帧 RLS + 标准化特征）：CartPole `30.25` / Flappy `25.00`
- `online_td_no_forget`（逐帧 RLS + 无遗忘）：CartPole `12.62` / Flappy `25.00`
- `online_mlp`（逐帧在线 MLP 残差）：CartPole `299.75` / Flappy `289.00`

结论：CartPole/Flappy 的主要退化来自**把带非线性 MLP 残差的预测器换成了纯线性 RLS**，
不是逐帧更新频率、episode/TD hazard 目标或特征标准化本身；只保留线性模型时，无论
batch 还是逐帧都学到同样的低水平结果（CartPole ~9-30 步，Flappy 25 步）。

修复后的逐帧在线 MLP 残差实现（`OnlineMLPResidualModel`）：
- 保留 `LayeredTransitionPredictor` 的 MLP 残差，新增
  `configure_online_normalization` / `online_update`：在每个真实环境帧上从有界 replay
  采样 mini-batch 做 Adam 更新，不再每 500 帧调用批量 `fit`；
- 默认在线配置：`online_learning_rate=0.004`、`online_batch_size=64`、
  `online_steps_per_frame=2`、`online_min_updates=512`、`online_weight_decay=0.001`；
- 线性 skip 用 RLS 在线更新；hazard 标签在 episode 结束时按 MC 折扣回报写入 replay
  （容量 5000），随后逐帧训练 MLP 残差；不使用 V2 `System.fit`；
- 3 种子 × 8 独立 held-out 世界结果
  （`results/self_interface/multitask_standalone_online_mlp.json`）：

| 任务 | 逐帧 RLS 线性（旧） | 逐帧在线 MLP 残差（修复后） | 批量更新对照 |
| --- | ---: | ---: | ---: |
| DelayedCartPole | 11.2 | 433.3 | 483.7 |
| DelayedPendulum | 204.3 | 81.9 | 62.0 |
| Flappy | 25.9 | 293.5 | 318.0 |
| DelayedMountainCar | 200.0 | 179.9（seed2 8/8 到达目标） | 200.0 |

- 在线模式下 `learn_updates=0`；CartPole 三个种子 `online_updates` 为
  `4986/4989/4975` 帧，`online_gradient_steps` 为 `9972/9978/9950`（每帧 2 个
  mini-batch Adam step）；
- 12 组运行中 standalone runtime 的 ISA trigger、live control、graph edit、residual、
  replay 均 0 失败；`self_interface` 资源容量均有界。

---

## 5. 已知边界与待完成项

1. **Graph overlay 与 EdgeBank 的写回边界**
   - 已通过 `bind_edge_bank` 把可表达的 live 程序图编辑镜像进 EdgeBank，并由 factory 自动绑定；
   - 仅整数节点 key（或显式 `node_resolver`）和 `EDGE_KINDS` 支持的 kind 会写回；组件通道名/自定义 kind 仍保持 overlay-only，由快照合并层读取；
   - `EdgeBank` 自身容量淘汰可能移除已镜像边，而 overlay 仍保存该编辑；后续可增加 host 淘汰回执/同步；
   - `EdgeBank.fixed_weight` 显式边不参与 support 归一化，清除 override 时恢复原始 host 权重与 sign。

2. **`PointerRetention` 组件化边界**
   - 选择策略已抽到 `RetentionControlPolicy` 并支持注入，默认行为不变；
   - 状态通道与动作声明已通过 `RetentionComponent` 接入组件协议，factory 自动注册并惰性绑定运行时 retention；
   - 候选生成、paired trial、review 与规则池应用逻辑仍留在 `pointer_retention.py`；
   - 组件动作执行需宿主显式提供 `execute` 处理函数，未提供时调用报错，不默认修改状态。

3. **回放范围**
   - `ReplayLog.replay` 重放真实 step 的 `SnapshotView` 与 SelfInterface 生命周期；
   - `ReplayLog.replay_environment` 已支持用记录 seed/action 重新驱动 `env_factory` 并校验 observation/next_observation/signal/done；
   - 仍要求环境按 seed/action 确定性可复现，不保存/恢复任意环境内部可变状态。

4. **评测 shadow 诊断范围**
   - 普通 `evaluate(details=True)` 已覆盖；
   - review / paired 路径通过 `ReviewShadowCollector` 聚合诊断并附加到 review 报告，未配置 triggers 时不运行且不增加字段。

5. **层存储统一**
   - 被动层 `PassiveAttributeField` 与程序 `ProgramAttributeStore` 在快照层合并，但底层仍是两个存储；
   - 后续可统一属性后端或明确持久化/衰减策略。

6. **检查点版本迁移**
   - 当前 `CHECKPOINT_VERSION = 1`，恢复要求 capability 签名和容量配置一致；
   - 尚无版本迁移/downgrade 逻辑。

已在本阶段补齐：

- 控制层 live 绑定 capability 动作的 staged attributes / predictions / graph edits 会在同一 snapshot 边界提交；
- 动作自身的 staged proposals 只进入 `StepReport.staged_proposals`，不在同一步递归再次控制；
- ProgramGraphStore live 编辑可写回 EdgeBank（explicit override/tombstone/recovery），factory 自动绑定，checkpoint 恢复时重新同步 host；
- 新增测试：
  - `tests/test_self_interface_control.py::test_live_action_staged_outputs_commit_without_recursive_control`
  - `tests/test_self_interface_graph_convergence.py`（3 项）
- 环境级回放：`ReplayLog` 记录 seed 与 raw observations；`replay_environment` 可重新驱动环境并报告 mismatch；对应 `tests/test_self_interface_replay.py` 新增 2 项。
- review / paired shadow 诊断：新增 `evaluation.py` 统一诊断聚合/汇总，`ReviewShadowCollector` 挂载 review view，review 报告在存在 triggers 时附加 `self_interface` shadow 摘要；对应 `tests/test_self_interface_review_diagnostics.py`（3 项）。
- `PointerRetention` 组件化：新增 `retention.py`，`RetentionControlPolicy` 统一选择策略、frame 元数据与 choice 变换并支持注入；`RetentionComponent` 通过组件协议暴露状态通道与动作声明，factory 在启用组件协议时自动注册并惰性绑定运行时 retention；对应 `tests/test_self_interface_retention.py`（5 项）。
- 近期代码审查修复：
  - `EdgeBank` explicit-edge API 对 `association` 端点做规范排序，避免非排序 key 在写回时绕过已有对称 host edge 并产生重复边；
  - `review_world_rule_control` / `review_search_control` 在附加 `self_interface` 诊断后同步更新 `last_review`，保持存储副本与返回报告一致；
  - `ReplayLog.record` 严格校验整数输入并拒绝 bool/非法 signal 数值；`replay_environment` 在 `env.reset()` 异常时仍保证 `env.close()` 执行；
  - `RetentionComponent` 拒绝将字符串误当作 `kinds` 序列。

---

## 6. 建议的后续实施顺序

1. **P3：统一属性后端与检查点迁移**：合并属性存储语义，增加 checkpoint schema 迁移。

---

## 7. 运行约定

- 默认关闭自身层时 V2 行为不变；
- 自身层 opt-in 入口统一为 `build_search_system(..., self_interface=SelfInterfaceConfig(...))`；
- 内部控制和图编辑必须显式设置 `InternalControlConfig.mode="shadow"` 或 `"live"`，默认 `off`；
- 评测诊断必须通过隔离 shadow，禁止把评测数据写入主自身状态；
- 任何新增能力优先通过 ISA `InstructionSpec` / `CapabilitySpec` / `ComponentSpec` 组合实现，不增加任务专用分支。
