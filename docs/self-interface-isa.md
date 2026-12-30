# 能力汇编层设计（ISA / Capability Assembly）

## 1. 目标

V2 保留“一个状态空间、转移驱动学习、一个闭环、真实后果优先”的理论；实现上不能把能力固定成一组任务模块。

目标是把基座做成一层**通用能力汇编机**：

- 只有少量、稳定、任务无关的原语和系统内建操作；
- 各类能力由原语组合成程序/能力图，而不是预先写死模块；
- 所有能力共享同一状态快照、动作/操作、预测、残差和反馈语义；
- 程序可检查、可组合、可版本化、可计费、可暂停、可回放；
- 被动预测、残差对比、自监视和自操作都可以表示为这层指令/能力上的运行时机制；
- 基座不因新增高层能力而不断增加特判模块。

它不是 Python VM，也不是允许任意代码直接改核心状态的脚本系统。

---

## 2. 机器模型

### 2.1 地址空间与值

统一状态按层组织：

```text
core         V2 外部任务核心状态（只读给普通程序）
self         组件自身通道
passive      被动属性（预测、共现、记忆、置信度）
residual     误差/增益/校准统计
control      内部操作候选与回执
```

程序操作数使用稳定地址引用：

```text
OperandRef =
  const(value)
  core(node_id | channel)
  self(component, channel, index?)
  attr(layer, key)
  temp(register_id)        # 本次调用私有临时槽
  input(name)              # 程序入口参数
```

所有值是有类型的：

```text
Type =
  scalar(float)
  vector(float[n])
  bool | bit
  integer(index | handle)
  key(typed reference, 不可被当作数值运算)
  missing
```

- 数值必须有限；缺失值必须显式是 `missing`，不能默认为 0；
- 类型/宽度在编译期和运行期都检查；
- 不能把 key/handle 当作数值任意索引；
- 临时寄存器数量、向量宽度、程序输入输出数量都有上限。

### 2.2 指令与效果分类

每条指令有：

```text
InstructionSpec(
    opcode: str,
    inputs: tuple[Type, ...],
    outputs: tuple[Type, ...],
    effect: "pure" | "read" | "emit" | "propose" | "system",
    cost: int | float,
    deterministic: bool,
    description: str,
)
```

效果等级决定权限：

| effect | 能力 |
| --- | --- |
| `pure` | 只计算临时值 |
| `read` | 读取冻结快照/有限历史 |
| `emit` | 生成 pending `PredictionRecord` 或属性候选 |
| `propose` | 生成内部操作候选，不能直接执行 |
| `system` | 调用运行时内建服务（预测器、残差器、控制器） |
| 禁止 | 直接写 core、直接执行外部动作、绕过权限改其他组件 |

核心 `φ` 只能由 V2 运行时在真实转移提交时更新；被动/候选程序没有 core 写权限。

---

## 3. 最小指令集

指令集按“值运算、结构、图、程序控制、系统内建”五组组织。实现可以增加新原语，但必须通过版本化 `InstructionSpec`，不能成为任务专用快捷分支。

### 3.1 值与运算

```text
const(value) -> scalar/vector/bool
copy(x) -> x
add/sub/mul/div(x, y)
abs/neg(x)
min/max(x, y)
clamp(x, low, high)
lt/le/gt/ge/eq(x, y) -> bool
and/or/not/xor(bool, bool)
select(condition, x, y)
```

只要求有限数值上的确定性语义；除零、非有限结果返回显式失败/`missing`，不能静默传播 NaN。

### 3.2 结构与索引

```text
concat(vector...)
slice(vector, start, length)
gather(vector, index_or_mask)
scatter(vector, index, value)
length(vector)
```

用于处理向量节点、多坐标通道、特征切片和掩码；索引越界必须失败并记录，不能自动截断。

### 3.3 图与关联

```text
neighbor_reduce(node, edge_kind, reducer)   # sum/mean/max/min，受扇出上限
edge_weight(src, dst, edge_kind)
edge_update(src, dst, edge_kind, delta_prediction)  # 仅生成候选/属性，不直接改核心图
bind_edge/unbind_edge(...)                  # 受控图编辑，需提交/验证
```

关联/共现边只是有类型的关系证据；更新是候选或属性操作，不能自动当因果或控制权限。

### 3.4 程序与能力组合

```text
call(program_id | capability_id, args...)
branch_if(condition, then_block, else_block)
loop_bounded(condition, block, max_iterations, max_fuel)
compose(program..., wiring)
yield_value(value)
stop()
```

约束：

- 循环必须有显式 `max_iterations` 和 `max_fuel`；
- 调用深度有上限，不能动态无限递归；
- 程序是静态/可序列化图或字节码，不是任意 Python 回调；
- `compose` 产生新的 capability/宏，保留子程序来源和版本；
- 编译时做类型、维度、地址、效果权限检查。

### 3.5 系统内建原语

系统服务不写成普通数值运算，而是受控 intrinsic：

```text
snapshot_read(ref) -> value
predict(targets, action | none, horizon) -> PredictedState
emit_prediction(source, targets, values, horizon) -> pending record
emit_attribute(layer, key, value, confidence?)
propose_operation(component, operation, params) -> InternalCandidate
current_cost() / remaining_fuel()
query_residual(target, metric?)
```

- `predict` 调用统一 V2/统一预测器；不能绕过预测器版本和冻结规则；
- `emit_prediction` 只生成 pending 记录，不直接作为真实值；
- `propose_operation` 只生成候选，真正执行由内部控制层在 `live` 权限下完成；
- `emit_attribute` 只能写程序声明过的属性层/目标；
- 程序不能直接引用/调用任意 Python 内部方法。

---

## 4. 程序/能力规格

```text
ProgramSpec(
    program_id: str,
    version: str,
    inputs: tuple[(name, Type)],
    outputs: tuple[(name, Type)],
    instructions: tuple[Instruction],
    effect_ceiling: Effect,
    max_fuel: int,
    max_depth: int,
    cost_estimate: float,
    metadata: Mapping,
)
```

`CapabilitySpec` 是发布后的程序/服务：

```text
CapabilitySpec(
    capability_id: str,
    program: ProgramSpec,
    channels: tuple[ChannelSpec, ...],
    operations: tuple[OperationSpec, ...],
    authority: "none" | "propose_only" | "controlled",
)
```

能力类型：

1. **Primitive**：一条原子指令或 intrinsic；
2. **Macro/Capability**：多条指令/子能力组合，可作为原子被调用；
3. **Component**：有状态的组件，发布通道、内部操作和程序；
4. **Policy**：在统一状态上运行的能力程序，产生控制候选/选择；
5. **Adapter**：把遗留组件接到通道/程序接口的外部边界。

同一套 `spec/read/invoke/settle` 协议适用于 component；程序通过注册表调用，能力通过 `CapabilityLibrary` 版本化管理。

---

## 5. 执行模型

### 5.1 编译/链接

```text
ProgramSource → type/layout check → address bind → effect check → fuel check → CompiledProgram
```

编译期拒绝：

- 未知 opcode；
- 输入/输出维度/类型不匹配；
- 写未声明层/未授权目标；
- 没有上限的循环/递归；
- 无界临时寄存器或无限内存分配；
- 任务专用操作名/分支。

### 5.2 运行时

一次程序执行：

```text
输入冻结 StateSnapshot（只读）
  ↓
按指令执行（计 fuel/cost，受限循环/调用）
  ↓
所有输出先写 staged buffer
  ↓
校验输出类型/有限性/效果等级
  ↓
提交：
  - pure outputs -> 调用者/候选结果
  - emit -> pending PredictionRecord / AttributeBatch
  - propose -> InternalCandidate
  - 不能直接写 core φ 或直接执行外部动作
```

- 程序不能在执行中看到同一 clock 的未来输出；
- 执行错误产生 `ProgramError`/`missing`，不能静默使用部分非法结果；
- 程序输出不可信时只能成为 pending candidate；
- 每个指令/程序消耗预算并产生审计记录。

### 5.3 为什么是“汇编式”的

不是要求程序员写底层字节码，而是：

- 基座只承诺少量通用原语和组合规则；
- 任何新能力应优先由原语图/能力宏组合出来；
- 能力图可以展开、替换、版本化、回放、局部修订；
- 普通程序、被动预测程序、内部控制策略使用同一执行语义；
- 需要新增原语时，必须证明现有原语无法表达，并作为通用 `InstructionSpec` 加入。

---

## 6. 与被动预测、残差、组件协议的关系

### 6.1 预测器与程序

- 预测器不是由每条普通程序重造；它是系统 intrinsic `predict`；
- 普通能力程序可以读取预测结果、产生目标供预测器使用、发出 pending prediction；
- `predict` 的输出仍遵守 `PredictionRecord` 冻结规则；
- 能力程序本体不直接训练预测器，训练只走真实 `TransitionRecord` 路径。

### 6.2 被动预测程序

一个被动能力程序可以：

```text
读取当前快照/变化/关联/记忆
  → 组合原语计算触发条件
  → 调用 predict 或 emit_prediction
  → emit_attribute 写 passive 属性
```

运行时强制：

- 只会执行 `read/pure/emit` 级指令；
- 禁止 `propose`/操作执行（除非显式提升到控制阶段）；
- 预算、深度、fan-out 受限；
- 预测结果只是 pending 属性，不写 core。

### 6.3 残差对比程序

`ResidualComparator` 是系统内建阶段，不是任务规则：

- 对每个 pending prediction 根据其目标/动作类型匹配真实 outcome；
- 使用 `ChannelMetric` 原语计算误差、baseline 误差、相对收益、置信度更新；
- 输出 residual 层属性和触发信号；
- `invalid/missing` 与原子的执行失败独立记录；
- 只有真实提交的预测被结算，候选计划的预测不混入。

### 6.4 组件如何暴露能力

组件可以：

- 发布状态通道：`ComponentSpec.channels`；
- 发布内部操作：`OperationSpec`（执行可委托给一个能力程序）；
- 发布能力程序：由 `CapabilityLibrary` 注册，可通过 `invoke`/`call` 使用；
- 适配遗留对象：只在边界处用 `Adapter`，边界外统一成通道/程序/操作。

外部/遗留 Python 回调只能出现在明确标记的 adapter/external effect 边界，并必须声明成本、输入输出与权限。

---

## 7. 自监视与自操作如何使用 ISA

1. 系统自身状态/组件/属性都作为快照地址；
2. 监视程序读取 `snapshot_read/query_residual`，产生属性或候选；
3. 控制策略程序读取状态和预测，调用 `propose_operation` 产生候选；
4. 控制策略不能自己绕过 `SelfController` 直接执行；
5. 图编辑程序（新增/修改/替换能力或连接）只能产生 staged 修改建议，必须经过验证、版本、权限和提交；
6. 任何自修改都是普通可审计操作，记录来源、成本、前后版本、回退点。

---

## 8. 安全与不变量

ISA 层必须强制：

1. **类型安全**：操作数/输出类型维度固定；
2. **效果安全**：核心写/外部动作/操作执行不在普通程序权限内；
3. **因果安全**：只读取当前冻结快照及明确允许的过去历史；
4. **有界**：fuel、循环、深度、临时槽、寄存器、扇出、容量上限；
5. **单快照**：一次执行只绑定一个 `state_version`；
6. **提交边界**：程序输出先 staged，校验后提交 next clock；
7. **可审计**：每条指令/能力/操作有来源、版本、成本、输入摘要；
8. **任务无关**：指令集不含任务名/任务 ID 分支；
9. **确定性**：同输入/同版本/同随机种子输出可复现；随机原语显式声明；
10. **可回滚**：能力/图修改和能力执行都有检查点/版本，失败可撤销或隔离。

---

## 9. `core/self_interface` 计划新增文件

```text
core/self_interface/
  isa.py            # InstructionSpec / OperandRef / ProgramSpec / Effect / Types
  machine.py        # 校验器、编译/链接、受限执行器、fuel/成本、staging
  intrinsics.py     # snapshot_read / predict / emit / propose / graph / query_residual
  composition.py    # ProgramCall / compose_programs 静态宏内联
  capabilities.py   # CapabilityLibrary、版本/依赖、authority 上限
  programs.py       # 用原语表达的内建通用能力程序
  audit.py          # ProgramAuditEntry / ProgramAuditLog 有界执行审计
  adapters.py       # V2 State / 组件 / 被动层 / EdgeBank -> SnapshotView
  attributes.py     # ProgramAttributeStore 分层属性提交与结算
  residual.py       # PendingPrediction / ResidualReport / ResidualTracker
  session.py        # ProgramTrigger / StepReport 步骤生命周期契约
  control.py        # InternalController / ControlReport / OperationReceipt
  graph.py          # ProgramGraphStore / GraphEditReceipt / GraphCommitReport
  checkpoint.py     # JSON-safe SelfInterface 动态状态检查点/恢复
  replay.py         # ReplayLog / ReplayStep / 真实 step 快照回放
```

已有协议映射：

- `ComponentSpec` 里增加可选 `programs: tuple[ProgramSpec,...]`；
- `OperationSpec` 指向可执行的 capability/program 入口；
- `SelfInterface` 持有 `CapabilityLibrary` 和 `ProgramRuntime`；
- `SelfController` 只调用 `propose/invoke` 协议，不认识具体能力实现。

---

## 10. 实现顺序与验收

### P0：ISA 规格与静态校验
- 只定义 `InstructionSpec / ProgramSpec / OperandRef / Type / Effect`；
- 类型、维度、效果、fuel、地址校验；
- 不实现具体能力，不接 V2 loop。

### P1：最小执行器
- 实现纯值、结构、程序控制原语；
- staged output、预算/异常/审计；
- 验证无 core 写入、无无限循环、错误隔离。

### P2：系统 intrinsic
- snapshot_read、predict、emit_prediction、emit_attribute、propose_operation；
- 与冻结预测/残差结算流程对接；
- 被动程序只能使用允许的 effect 集合。

### P3：能力库与组件
- compose/macro、版本化 CapabilityLibrary；
- 组件公开程序/通道/操作；
- 适配 V2 Encoder/Memory/World/Value/Planner/内部规则池。

### P4：自监视/自控制闭环
- 被动能力程序、残差程序、控制策略程序；
- off/shadow/live、成本、回退、配对验证；
- 清理旧专用模块，确认所有目标能力可通过 ISA/宏/组件表达。

### 验收

- 同一能力程序可跨任务复用（无任务 ID/分支）；
- 新增能力优先不需要修改核心循环；
- 普通程序无法越权写 core/直接执行操作；
- 任意程序执行成本/深度/容量可预测且可中断；
- 预测、残差、被动、控制全部能在同一地址空间和同一逻辑时钟上审计；
- V2 默认关闭自身层时行为不变。

---

## 11. 当前实现状态（第一切片）

已落地：

- `isa.py`：`Effect / ValueType / OperandRef / InstructionSpec / Instruction / ProgramSpec` 与默认指令规格；严格类型、有限数值、输出映射和程序上限校验；`ProgramSpec.metadata` 保留组合来源。
- `machine.py`：`ProgramRuntime` 静态校验（未知指令、arity、效果上限、label/target、输入/temp 地址、已知类型兼容、intrinsic 参数）及受限执行器（fuel/成本上限、分支/循环、staged 输出、错误转 `ProgramError`）；`yield_value` 作为纯复制原语。
- `intrinsics.py`：`SnapshotView` + `EdgeView` 与 `snapshot_read / predict / emit_prediction / emit_attribute / propose_operation / query_residual / current_cost / remaining_fuel`；只读/staged，预测和属性发布有合法 source/layer 与有限数值校验。
- 图原语已实现：
  - `neighbor_reduce`：按 `kind` 和 `in/out/both` 聚合 `weight` 或 `value`，支持 `sum/mean/max/min`、`max_fanout` 上限、确定性排序；空集合返回 `MISSING`。
  - `edge_weight`：同一 `(src, dst, kind)` 多条边权重求和，不存在返回 `MISSING`。
  - `edge_update`：staged edge update 候选，不修改快照。
  - `bind_edge / unbind_edge`：`PROPOSE` 级 staged graph edit，需显式提交。
- `composition.py`：`ProgramCall / compose_programs` 静态宏内联，命名空间化 label/temp、输入输出绑定、效果上限检查、燃料/深度/成本汇总、metadata 来源审计。
- `capabilities.py`：`CapabilitySpec / CapabilityLibrary`，按 id/version 注册、解析、执行、注销；authority 上限（`none <= EMIT`、`propose_only <= PROPOSE`、`controlled <= SYSTEM`）在注册前强制校验；`required_authority` 计算最低权限。
- `programs.py`：通用内建程序工厂：`scalar_change_program`、`threshold_gate_program`、`passive_prediction_program`、`residual_gate_program`、`self_monitor_program`。
- `protocol.py`：`ComponentSpec.programs` 可声明 `CapabilitySpec`，`ComponentRegistry` 注册时校验并命名空间化为 `<component>.<capability_id>`，提供 `programs / program_spec / execute_program`，注销时同步移除；可与 `SelfInterface` 共享同一个 `CapabilityLibrary`。
- `ActionSpec` 能力程序绑定：
  - `ActionSpec.program / program_version` 可指向本组件声明的 capability 或已有 qualified capability；
  - 注册时解析并**固定版本**（后续新增版本不会静默改变绑定）；
  - `ComponentRegistry.action_program / execute_action_program` 执行绑定程序；未绑定时报错，`invoke` 仍保留组件副作用边界；
  - 绑定校验在注册变更前完成，失败不污染 registry/library。
- `audit.py`：`ProgramAuditEntry / ProgramAuditLog` 有界审计，记录成功/失败、capability/version/authority、clock/state_version、cost/fuel、staged 计数和错误；`SelfInterface.execute_capability` 统一执行并写入审计，`SelfInterfaceConfig.audit_capacity` 配置容量。
- `adapters.py`：`build_snapshot_view` 从 V2 `State`、`NodeBank`、组件通道、被动属性层、`EdgeBank`/显式边和 residual 构建只读 `SnapshotView`；所有值复制，边按权重确定性排序并受 `max_edges` 限制。
- `attributes.py`：`AttributeEntry / ProgramAttributeStore`，按 `(layer, key)` 有界提交 staged attribute，支持 pending/settled 状态、覆盖计数、确定性淘汰和只读映射输出；SnapshotView 构建时与被动属性层合并。
- `residual.py`：`PendingPrediction / ResidualReport / ResidualTracker`，冻结预测、`due_clock = clock + horizon`、只结算一次、persistence baseline 对比（error/baseline_error/gain/improved）、缺失 target/shape mismatch 显式 invalid、pending 容量淘汰和 episode cancel；维护 per-target error EMA 供 `residual:` 查询。
- `session.py`：`ProgramTrigger` 支持常量 inputs + snapshot reference `input_refs`（`core/self/attr/residual`），`StepReport` 汇总触发结果、失败、残差结算、属性提交和 staged proposals/edge updates/graph edits。
- `SelfInterface` 生命周期：
  - `begin_step(snapshot)`：结算到期预测，在冻结快照上执行全部 triggers（输出先隔离、不互相可见），随后提交 attributes 与 pending predictions。
  - `finish_step(snapshot)`：在真实下一快照结算到期预测并推进 clock。
  - `end_episode(reason)`：取消无法在 episode 内结算的 pending 预测，标记 cancelled。
  - `reset_runtime_state()`：清理 clock/audit/attributes/residuals，保留已注册能力与 triggers。
  - 单项程序失败被审计并隔离，不污染同一步其他 trigger。
- `loop.py` 生命周期接入（仅当 `SelfInterface` 配置了 triggers 或存在 pending predictions 时启用；默认 `self_interface=None` 或未配置 triggers 时行为不变）：
  - `collect_round` 每步 pre-action 构建冻结 `SnapshotView` 并调用 `begin_step`；真实下一状态构建后调用 `finish_step`，结果摘要写入 `transition.info["self_interface"]` / `["self_interface_settled"]`；episode 边界和 `collect_round` 结束取消未结算预测。
  - 保留显式入口 `System.build_self_snapshot` 与 `System.execute_self_capability`。
  - `reset_run_state` 调用 `reset_runtime_state`。
- `control.py`：显式 opt-in 内部控制 `InternalControlConfig / InternalController / OperationReceipt / ControlReport`：
  - `mode = off / shadow / live`，默认 `off`；
  - 消费 `propose_operation` staged proposals，校验 clock/version、action 声明、最低 score；
  - 按 `(-score, cost, action, index)` 确定性排序，受 `max_candidates / max_executions_per_step / max_step_cost` 限制；
  - shadow 只生成选择/预算 receipt，不执行；
  - live 对绑定 capability 的 action 通过 `SelfInterface.execute_capability` 执行并审计，对无绑定 action 走组件 `invoke` 边界；
  - `ControlReport.action_results` 保留成功执行的 `ProgramResult`；`SelfInterface.begin_step` 在同一 snapshot 边界继续提交这些动作的 staged attributes、pending predictions 和 graph edits（遵守同一 clock/version、容量和 `max_graph_edits_per_step` 预算）；动作产生的 staged proposals 只进入 `StepReport`，不在同一步递归再次控制；
  - 未知 action、过期快照、低分、预算不足、候选溢出、执行失败均产生明确 receipt 和错误，不静默成功；
  - receipts 有界（`history_capacity`）。
- `select_scored` 共享打分选择策略：
  - 统一处理 `off / shadow / live` 权限、确定性 argmax、baseline 与 `margin` 回退；
  - `InternalController.select_scored(...)`、`RetentionControlPolicy` 与 `PointerRetention._unified_choice` 共用同一选择函数；
  - `PointerRetention` 仍负责候选生成、候选状态预测、配对 trial 与规则池应用，但不再私有一份选择和权限判定逻辑。
- `retention.py`：规则池 retention 的控制策略与组件适配：
  - `RetentionControlPolicy` 封装 mode/margin/baseline 选择、`frame.control` 元数据构造与 choice 变换（`apply`），shadow/off 决策返回原 choice，live 才执行 baseline 或选中动作变换；
  - `PointerRetention` 支持注入 `control_policy`，默认按 unified model 的 `control_mode / control_margin` 构造 `RetentionControlPolicy`，保持原有默认行为；
  - `RetentionComponent` 通过组件协议暴露有界状态通道（`mode_live / policy_count / min_pairs / applied / evaluated / active / active_applied / active_waiting / following / last_gain / last_review_gain`）与声明的内部选择动作（`keep` + policy kinds），支持传入对象或惰性 resolver，并可选绑定显式 `execute(action, context)` 处理函数（未提供时调用报错，不默认修改状态）；
  - `factory.py` 在启用 `component_protocol` 且配置了 retention 时自动注册 `retention` 组件；使用惰性 resolver 读取运行中的 `planner.stage_recall.rules.retention`，动作 kinds 与 `RetentionConfig.defer` 一致。
- `SelfInterface.begin_step` 集成：有 staged proposals 且 control 非 `off` 时运行控制策略，`StepReport.control_report` 返回选择/receipts；`reset_runtime_state` 清空 receipts；`control.set_mode` 支持显式切换 shadow/live/off。
- `SelfInterface.evaluation_shadow()`：创建隔离只读诊断副本，复用 runtime/capabilities/components/passive 的只读引用，使用全新 audit/attributes/residuals/edges 和强制 `control.mode="shadow"`，因此评测不会执行内部操作或授予权限。
- `_evaluate(details=True)` 的 shadow 诊断（存在 triggers 时）：
  - 每个 evaluation world 独立重置 shadow，pre-action 构建快照并调用 `begin_step`，真实下一步调用 `finish_step`，world 结束调用 `end_episode`；
  - 不修改真实 `SelfInterface` 的任何动态状态（clock/audit/attributes/residuals/edges/control receipts 保持逐位不变）；
  - 聚合输出 `result["self_interface"]`：`steps/triggered/failures/failure_samples`、预测 issue/settled/valid/invalid/cancelled/improved、mean error/baseline_error/gain、control/graph receipts、audit events；failure samples 最多 4 条；
  - `details=False` 不运行 shadow 诊断，保持原有评测摘要。
- `evaluation.py` + review/paired 路径 shadow 诊断：
  - `new_shadow_diagnostic / record_shadow_reports / merge_shadow_diagnostic / shadow_diagnostic_summary` 统一诊断聚合与汇总 schema；
  - `ReviewShadowCollector` 线程安全聚合器，挂在 `_stage_review_view()` 上并在嵌套 view 间共享；
  - `_evaluate(review=True)` 仅当 review view 有 collector 且存在 triggers 时运行隔离 shadow，每个 review rollout 结束后把统计 merge 进 collector；
  - review 方法在 `collector.has_activity` 时把 `collector.summary()` 附到返回报告 `report["self_interface"]`：`review_world_rule_control / review_search_control / review_stage_progress_control / review_fast_risk / review_event_rule_control`；
  - 没有 triggers 的 review 流程不运行 shadow、不新增报告字段，保持既有行为。
- 动态 `call` 指令：
  - 语法：`Instruction("call", inputs=..., outputs=..., params={"capability_id": ..., "version": optional})`，输入/输出按被调程序声明顺序绑定；
  - `ProgramRuntime.validate/execute` 支持 `call_resolver`，`CapabilityLibrary` 自动注入自身解析器；
  - 静态检查：参数、arity、类型、效果上限、浅调用深度（`program.max_depth >= callee.max_depth + 1`）、直接/间接递归拒绝；
  - 运行期共享顶层 fuel/cost 预算，检查调用深度，保留被调程序的 staged 输出、predictor 和 snapshot 透传；
  - 指定版本时固定调用版本，未指定时解析当前最新版；未注册依赖在注册或执行时显式报错。
- `graph.py`：`ProgramGraphStore / GraphEditReceipt / GraphCommitReport / GraphWritebackReceipt / GraphWritebackReport`：
  - `edge_update / bind_edge / unbind_edge` staged 输出按 `control.mode` 处理：`off` 忽略、`shadow` 只记录 receipt、`live` 提交到有界 overlay；
  - 校验 clock/state_version、key 合法性、step 编辑预算，未知/过期/超预算产生明确 rejected receipt；
  - `edge_update` 使用 staged `candidate_weight`，`bind` 覆盖权重，`unbind` 写 tombstone 隐藏 base edge，新 bind 可清除 tombstone；
  - overlay 容量有界（`edge_capacity`）、历史 receipt 有界（`edge_receipt_capacity`），确定性淘汰；
  - `snapshot_edges(base_edges)` 将 overlay 合并进快照图，`build_snapshot_view(..., program_edges=...)` 与 `System.build_self_snapshot` 已接入；
  - `StepReport.graph_report` 汇总每步图编辑结果；
  - **EdgeBank 收敛**：`ProgramGraphStore.bind_edge_bank(edge_bank)` 绑定 host，live commit 将整数节点 key + `EDGE_KINDS` 的边镜像到 EdgeBank 的 explicit-edge API（`set_explicit_edge / block_explicit_edge / unblock_edge / clear_explicit_edge`），支持 `fixed_weight / sign`、tombstone 恢复原始 host edge、清除 override 恢复 host 权重；不可表达 key/kind 保持 overlay-only，`writeback_to_edge_bank()` 汇报 `applied/skipped`；factory 自动绑定 `self_interface.edges` 到 `system.edge_bank`；`clear_edges/reset` 清理本 store 写回的 host 状态；checkpoint 恢复后重新同步 host。
- `checkpoint.py`：`SelfInterface.checkpoint()` / `load_checkpoint()` 与 `checkpoint_self_interface / restore_self_interface`：
  - JSON-safe tagged 编码支持 `MISSING / numpy 数组 / tuple / map`，拒绝非有限值；
  - 保存 clock、triggers、capabilities 签名、audit、attributes、residual pending/reports/stats、graph weights/blocked/touched/receipts、control receipts、replay log；
  - 恢复前完整校验 schema version、capability 签名、容量配置、字段合法性，失败时保持当前状态不变（原子恢复）；
  - control 权限模式不随检查点恢复，必须由宿主显式配置，避免检查点授予控制权限；
  - 恢复后的 pending predictions 可按正常 `finish_step` 继续结算。
- `replay.py`：真实 step 与外部环境回放：
  - `ReplayStep` 保存 episode/step/action/signal、episode seed、可选 observation/next_observation 与克隆的 before/after `SnapshotView`；
  - `ReplayLog` 固定容量、禁用时（capacity=0）不记录；`ReplayLog.append/record` 深拷贝快照/观测防止外部修改；
  - `ReplayLog.replay(target_interface)` 在隔离目标（如 `evaluation_shadow()`）上按记录顺序重放 `begin_step/finish_step`，在 episode 边界与回放结束调用 `end_episode` 取消未结算预测，返回 `ReplayResult`；
  - `ReplayLog.replay_environment(env_factory, verify=True, stop_on_mismatch=False, max_episodes=None)` 使用记录的 seed 重新构造 `env_factory(seed)`，按记录 action 重放，并按记录 observation/next_observation/dopamine/pain/done 显式比较，返回 `EnvironmentReplayResult`（episodes/steps/matched_steps/mismatches/verified/ok）；缺 seed 或同 episode seed 不一致时报错，`verify=False` 只重放不比较；
  - 快照/step 支持 JSON-safe 编码解码，纳入 checkpoint；
  - `SelfInterfaceConfig.replay_capacity` 控制是否在 `collect_round` 记录；默认 0 关闭，不影响默认性能/行为；`collect_round` 记录真实 raw observation/next_observation 与 episode seed。
- `SelfInterfaceConfig` 增加 `attribute_capacity / residual_capacity / max_pending_predictions / program_triggers / internal_control / edge_capacity / edge_receipt_capacity / max_graph_edits_per_step`，与 `audit_capacity` 一起在 factory 中配置。
- `loop.py` 的 `transition.info["self_interface"]` 在启用控制/图编辑时附带 `control_mode / control_receipts / control_selected` 以及 `graph_receipts / graph_applied`。
- `factory.py`：启用任一自身层时创建共享 `ProgramRuntime / CapabilityLibrary`，并传给 `ComponentRegistry` 与 `SelfInterface`；默认关闭时行为不变。
- 测试：`tests/test_self_interface_isa.py`（19 项）、`tests/test_self_interface_capabilities.py`（7 项）、`tests/test_self_interface_composition.py`（7 项）、`tests/test_self_interface_runtime.py`（5 项）、`tests/test_self_interface_lifecycle.py`（8 项）、`tests/test_self_interface_control.py`（5 项）、`tests/test_self_interface_graph_control.py`（4 项）、`tests/test_self_interface_graph_convergence.py`（3 项）、`tests/test_self_interface_dynamic_call.py`（3 项）、`tests/test_self_interface_checkpoint.py`（3 项）、`tests/test_self_interface_evaluation.py`（3 项）、`tests/test_self_interface_review_diagnostics.py`（3 项）、`tests/test_self_interface_retention.py`（5 项）、`tests/test_self_interface_replay.py`（6 项）以及既有组件协议/自身测试覆盖类型、地址、参数、预算与异常、staged 无副作用、图原语、组合、动态调用、能力版本、组件程序、action 绑定、审计、V2 快照、属性层、残差结算、触发器生命周期、内部控制权限/预算/receipt、live 动作输出提交、共享选择策略、retention 策略注入/组件通道与惰性绑定、图编辑提交、EdgeBank 写回/恢复、检查点恢复、真实 step 回放、环境 seed/action 回放、常规与 review/paired shadow 诊断、loop 集成和 authority。

尚未实现（后续切片）：

- `PointerRetention` 的候选生成、配对 trial、review 与规则池应用仍留在 `pointer_retention.py`；控制策略和状态/动作组件协议已收敛，组件动作的实际执行需宿主显式提供 `execute` 处理函数。
- `ProgramGraphStore` 写回仅覆盖整数节点 key（或自定义 `node_resolver`）与 `EDGE_KINDS`；其他 key/kind 仍为 overlay-only；`EdgeBank` 容量淘汰暂不回告 overlay。
- 环境级回放要求 `env_factory` 对相同 seed/action 序列保持确定性；只校验记录字段，不保存/恢复任意环境的内部可变状态。
