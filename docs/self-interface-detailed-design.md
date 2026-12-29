# V2 统一自身接口：详细设计

本文以 [self-interface-contract.md](self-interface-contract.md) 为基础，把数据、协议、生命周期、分层图、被动预测、残差对比、组件接入和内部控制细化到可以实现的程度。

仍遵守一个边界：**V2 理论性质不变，具体存储、预测算法、组件形态和调度方式可以完全重写。** 当前原型代码不是契约约束。

---

## 1. 包与依赖结构

新代码统一放在 `core/self_interface/`：

```text
core/self_interface/
  contracts.py      # 纯数据契约、ID、快照、预测、反馈、残差、属性
  protocols.py      # 组件、预测器、记忆、控制器、指标协议
  snapshot.py       # 分层状态图、通道布局、校验、序列化
  registry.py       # 组件注册、read/invoke/settle 路由、节点绑定
  predictor.py      # 统一预测器接口与适配器（V2 WorldModel 等）
  passive.py        # PassiveField、触发、属性发布、预测记录
  memory.py         # 共现/关联/记忆召回与有限历史
  residual.py       # ResidualComparator、指标、置信度/可靠性更新
  control.py        # InternalActionPolicy、候选、权限、执行、回退
  facade.py         # SelfInterface 生命周期与 V2 接入门面
  adapters.py       # V2 Encoder/Memory/World/Value/Planner/规则池适配器
```

依赖方向必须单向：

```text
contracts
   ↑
protocols
   ↑
snapshot / memory / predictor / passive / residual / registry / control
   ↑
facade ←→ V2 adapters
   ↑
V2 System / loop
```

规则：

- 任何模块不能反向导入 `System` 或具体业务模块；V2 接入只能经 `adapters` 和 `facade`；
- `contracts.py` 不依赖任何运行时组件；
- `passive / residual / registry` 不彼此直接依赖，由 `facade` 按生命周期编排；
- 适配器可以依赖 V2 现有对象，但不能把 V2 对象泄漏进 `contracts`。

---

## 2. 核心数据契约

### 2.1 标识和命名

- `ComponentId`：稳定字符串，不允许 `.`，例如 `"world"`、`"memory"`、`"rule_pool"`。
- `ChannelName`：组件内唯一字符串，不允许 `.`。
- `ChannelKey = (ComponentId, ChannelName)`，外部显示为 `component.channel`。
- `TargetRef`：预测/属性目标，可以是：
  - `core:<node_id>`（核心状态节点）
  - `self:<component>.<channel>`（组件自身通道）
  - `attr:<layer>:<target>`（属性层）
- `LayerName`：`core / self / passive / residual / control`，层之间不可隐式合并。
- `Clock`：单调递增整数；每个真实步骤一个 `clock`，同一步内所有记录共享 `clock` 和 `state_version`。
- `Version`：预测器、组件、快照各自有版本；预测记录绑定版本，禁止用新版本结果解释旧预测。

### 2.2 `ChannelSpec`

```text
ChannelSpec(
    name: str,
    width: int >= 1,
    layer: LayerName,
    dtype: "float" | "bool" | "categorical",
    unit: str | None = None,
    bounded: (low, high) | None = None,
)
```

约束：

- `width` 固定，一个运行周期内不能隐式变宽；
- 所有通道默认 `float`，分类通道可通过 one-hot/整数编码；
- 通道名只由组件声明，不能绑定任务 ID、任务标签、文件名等任务专用字段；
- 组件删除/重建后同名通道视为新版本，不能混用历史状态。

### 2.3 `OperationSpec`（内部操作）

```text
OperationSpec(
    name: str,
    component_id: ComponentId,
    cost: float >= 0,
    precondition: PreconditionRef | None,
    description: str = "",
)
```

内部操作必须：

- 通过 `Component.invoke` 执行；
- 有成本、前置条件、执行记录；
- 不能直接调用其他组件的私有方法；
- 不能绕过当前状态冻结和下一步提交边界；
- 异步操作必须返回 `pending_operation`，在后续 clock 显式 settle。

外部动作（环境动作）不属于 `OperationSpec`，仍由 V2 外部规划器处理；统一动作引用 `ActionRef` 可以包装两者：

```text
ActionRef(kind="external", action=int)
ActionRef(kind="internal", component=..., operation=...)
ActionRef(kind="none")
```

### 2.4 `StateSnapshot`

`StateSnapshot` 是一次真实时刻的不可变逻辑快照：

```text
StateSnapshot(
    clock: int,
    episode: int,
    step: int,
    version: int,
    core: CoreStateView,
    channels: Mapping[ChannelKey, ChannelValue],
    attributes: Mapping[AttributeKey, AttributeEntry],
    history_ref: HistoryRef | None,
    metadata: SnapshotMetadata,
)
```

`CoreStateView`（V2 核心状态适配视图）：

```text
CoreStateView(
    vector: array/sequence,          # V2 φ，只读
    node_ids: sequence[int],
    observed_mask: bitset,
    node_names: sequence[str],
    input_values: Mapping[str, scalar], # 可选，宿主输入节点
)
```

`ChannelValue`：

```text
ChannelValue(
    value: float | ndarray,
    status: "observed" | "derived" | "predicted" | "missing",
    source_clock: int,
    confidence: float | None,
)
```

`AttributeEntry`：

```text
AttributeEntry(
    key: AttributeKey(kind, layer, target_ref),
    value: float | ndarray,
    status: "pending" | "settled" | "expired",
    source: "passive" | "formal" | "residual" | "component",
    clock: int,
    confidence: float | None,
    error_ema: float | None,
    count: int,
    ttl: int | None,
)
```

约束：

- `StateSnapshot` 不包含未提交的候选动作结果；
- 预测值不能伪装成 `core` 的 `observed` 值；
- `core` 字段只允许 V2 核心适配器写入；`self` 通道只允许组件发布；`passive/residual` 只允许被动/残差层写入；
- 缺失值必须显式 `status="missing"` 或 `None`，不能默认为 0 而失去可区分性；
- 快照序列化后必须保持层、来源、状态和时钟。

### 2.5 `PredictionRecord`

```text
PredictionRecord(
    id: PredictionId,
    source: "formal" | "passive" | "candidate" | "component",
    issued_clock: int,
    input_clock: int,
    state_version: int,
    predictor_version: str,
    action: ActionRef | None,      # None = state-only passive forecast
    horizon: int >= 1,
    targets: tuple[TargetRef, ...],
    predicted: Mapping[TargetRef, float | ndarray],
    uncertainty: Mapping[TargetRef, float] | None,
    status: "pending" | "settled" | "cancelled" | "expired",
)
```

规则：

- `source="passive"` 时 `action` 可以为 `None`，表示仅由当前状态触发的被动预测；
- `source="candidate"` 的计划分支预测不能与真实下一步直接结算，只能用于规划内部比较；
- `formal` 表示对实际执行动作的一步预测，可与真实下一步结算；
- 任何记录一旦创建，`predicted`、targets、输入版本不能修改；
- 每个 record 只能被 settle 一次。

### 2.6 `OutcomeRecord`

```text
OutcomeRecord(
    clock: int,
    episode: int,
    step: int,
    next_snapshot_ref: SnapshotRef,
    action: ActionRef,
    signal: Signal,                 # 真实任务反馈/奖赏/疼痛/终止
    actual_cost: CostReport,
    success: bool | None,
    failure: str | None,
)
```

- `next_snapshot_ref` 只能指向真实提交的下一快照；
- 内部操作的计算成本、记忆读取成本、验证成本进入 `CostReport`；
- 失败/取消必须说明原因，不允许静默当作成功。

### 2.7 `ResidualReport`

```text
ResidualReport(
    prediction_id: PredictionId,
    clock: int,
    metrics: Mapping[TargetRef, ChannelError],
    formal_errors: Mapping[TargetRef, ChannelError] | None,
    baseline_errors: Mapping[TargetRef, ChannelError] | None,
    prediction_gain: Mapping[TargetRef, float],
    updated_confidence: Mapping[TargetRef, float],
    invalid_targets: tuple[TargetRef, ...],
)
```

`ChannelError` 至少包含：`error`、`loss`、`scale`、`relative_error`、`present`。

### 2.8 `TransitionRecord`

真实提交给 V2 学习器的转移：

```text
TransitionRecord(
    state_ref: SnapshotRef,
    action: ActionRef,
    next_state_ref: SnapshotRef,
    outcome: OutcomeRecord,
    residuals: tuple[ResidualReport, ...],
    committed: True,
)
```

只有 `committed=True` 的转移可以进入 V2 世界模型/价值模型/自身预测器的 `fit`。

---

## 3. 分层状态图设计

### 3.1 层

```text
core layer        V2 外部任务状态 φ / 节点布局
self layer        组件声明并发布的自身通道
attribute layer   被动属性（共现、关联、记忆、预测、误差、置信度）
residual layer    每步比较产生的残差统计/增益
control layer     内部操作候选、选择、执行回执
```

不同层的 target 可以指向同一个节点/组件，但存储 key 和读取 API 必须区分。例如：

```text
core:0
self:world.weight_norm
attr:passive:core:0.prediction
attr:residual:core:0.prediction_error
```

### 3.2 图与边

逻辑图边带类型：

```text
cooccurrence  unsigned co-activity
association   signed association
memory        history recall relation
dependency    component/channel dependency
prediction    predictor -> target attribute
settle        prediction -> residual
```

边属性至少包含 `support`、`weight`、`clock`、`source`；关联/共现边不能自动升级为因果边。边有容量上限和衰减/淘汰策略。

### 3.3 一致性规则

1. 任何组件/被动计算都只能读取一个 `StateSnapshot`，不能分别读取核心状态和自身通道的不同时刻；
2. 所有写入分为“提交快照”或“pending 属性/预测记录”，不存在第三种隐藏写入；
3. 属性值没有来源/时钟/状态时拒绝发布；
4. 层间转换必须显式，例如 `predicted` 不能直接写回 `core` 节点；
5. 所有动态对象（通道、属性、边、记录）都有容量上限和确定性淘汰策略。

---

## 4. 组件协议详细设计

### 4.1 接口

```python
class UnifiedComponent(Protocol):
    def spec(self) -> ComponentSpec: ...
    def read(self, context: ReadContext) -> Mapping[str, ChannelValue]: ...
    def invoke(self, operation: str, context: OperationContext) -> OperationResult: ...
    def settle(self, feedback: FeedbackContext) -> None: ...
```

上下文对象只暴露允许的信息：

```text
ReadContext:
  snapshot_view: read-only StateSnapshot view
  clock: int
  allowed_layers: tuple[LayerName, ...]
  budget: BudgetView

OperationContext:
  snapshot_view
  operation_spec
  cost_budget
  deterministic_seed

FeedbackContext:
  outcome: OutcomeRecord
  committed_transition_ref
  residual_summary (只含与该组件相关/公开的通道)
```

### 4.2 注册与生命周期

```text
declared -> validated -> registered -> active -> (detached)
```

- 注册时校验 `ComponentSpec`：唯一组件名、通道 width/layer、操作名、cost；
- 注册后生成稳定命名空间；组件不能动态改变已注册通道宽度；
- `read` 每个真实步骤至多一次，返回声明通道全集（缺失显式 `missing`）；
- `invoke` 只能执行当前组件声明的操作；必须返回 `OperationResult`；
- `settle` 在真实 outcome 到达后调用，不能看到未来；
- 注销后通道保留历史记录但标记为 detached，不能继续写入。

### 4.3 失败隔离

- 单个组件 `read` 返回非法值/缺失/异常时，该组件标记为 `faulted`，其通道填 missing，不污染其他组件；
- `invoke` 失败必须记录失败原因和成本，不允许回滚成静默成功；
- 连续失败由策略降级或注销，披露在诊断中；
- 核心 V2 组件失败按原 V2 错误语义处理，不被自身层吞掉。

---

## 5. 预测器契约

### 5.1 接口

```python
class UnifiedPredictor(Protocol):
    @property
    def version(self) -> str: ...

    def fit(self, transitions: Sequence[TransitionRecord]) -> None: ...

    def predict(
        self,
        snapshot: StateSnapshot,
        action: ActionRef | None,
        *,
        horizon: int = 1,
        targets: Sequence[TargetRef] | None = None,
    ) -> PredictedState: ...

    def predict_batch(self, ...) -> ...: ...
```

`PredictedState`：

```text
PredictedState(
    values: Mapping[TargetRef, float | ndarray],
    uncertainty: Mapping[TargetRef, float] | None,
    action: ActionRef | None,
    horizon: int,
    predictor_version: str,
)
```

关键约定：

- `action=None` 必须支持 **状态-only 被动预测**；实现可以选择动作边际化、无动作基线或训练时的默认动作分布，但必须在输出中标明；
- `action` 非空表示条件预测；正式预测、候选预测都走同一接口；
- 预测器输出 targets 必须覆盖请求 target，且不能写入任意未声明层；
- 训练只能使用真实的 `TransitionRecord`；被动/候选预测的残差不能反向当作真实下一个状态去训练核心预测器（除非另设经验证的辅助目标并明确标注）；
- 预测器版本任何更新都产生新 version；旧预测记录仍绑定旧版本。

### 5.2 V2 适配

`core/self_interface/adapters.py` 提供：

- `V2WorldPredictorAdapter(world)`：把 V2 `WorldModel.predict` 包装成 `UnifiedPredictor.predict`；
- 对 `action=None` 时按明确配置选择默认/边际动作，不偷偷读取当前实际动作；
- 统一预测器扩展（核心 φ + 自身通道）必须输出同一 `PredictedState` 结构；
- 预测器不能直接修改系统状态、属性或控制权限。

---

## 6. 被动预测与属性层

### 6.1 触发模型

`PassiveField` 每步读取冻结快照和有限历史，按触发原因产生预测任务：

```text
Trigger:
  kind: "state_change" | "association" | "memory_hit" | "residual" | "cooccurrence"
  target: TargetRef
  strength: float
  source_clock: int
```

触发条件只依赖当前及过去快照/已结算历史。触发强度由变化量、残差、共现/关联强度、记忆相似度等组合，具体权重属于实现策略，不写进契约。

### 6.2 预算和调度

- 每步预算：最多触发的目标数、最多预测次数、最多关联传播跳数/边数、最多内存召回数；
- 每个目标有冷却/衰减/疲劳；
- 超预算时候选按确定性优先级队列选择，同分按稳定 ID 排序；
- 被动计算不能递归无界触发：传播深度最多 `max_depth`，且只允许使用上一步有限的属性/边；
- 每个预测记录计入计算成本。

### 6.3 被动属性发布

每个预测记录同时发布属性候选：

```text
attr(passive, prediction, target)     = predicted value (pending)
attr(passive, cooccur, target)       = recent unsigned co-activity
attr(passive, association, target)   = signed association
attr(passive, memory, target)        = recalled value
attr(passive, memory_match, target)  = similarity / ambiguity
attr(passive, confidence, target)    = predictor/reliability estimate
```

- 预测/记忆值不写入 `core`；
- `pending` 属性在真实 outcome 到达前不能用作已确认观测；
- 属性容量满了按确定性优先级淘汰（低 support、低置信、旧 clock）。

### 6.4 共现与记忆

- 共现/关联：只从真实已提交的 transitions/changes 更新；记录为属性层或 typed edge，带 support/weight/clock；
- 记忆：从已结算的历史快照中按通道集合/相似度召回，必须保存歧义统计（同状态多个不同 next 值时的分歧）；
- `memory_match` 只能表示状态相似度，不能自动当作预测置信度；置信度由 `ResidualComparator` 的校准结果提供。

---

## 7. 残差对比器

### 7.1 指标接口

```python
class ChannelMetric(Protocol):
    def error(self, predicted, actual, spec: ChannelSpec) -> float: ...
    def scale(self, values) -> float: ...
```

默认提供：

- 连续标量/向量：绝对误差、均方误差，按通道 EMA 尺度归一化；
- 二值/概率：Brier/绝对误差，按声明的概率端口标记；
- 缺失/不适用：标记 `invalid`，不参与平均，不算作零误差。

### 7.2 结算流程

给定 `OutcomeRecord` 和 `next_snapshot`：

1. 找出 `status="pending"` 且可与真实下一步匹配的预测：
   - 所有 `source="passive", action=None`；
   - 当前实际执行的 `source="formal"`；
   - 对应的 baseline（persistence / 旧正式预测 / 固定基线）；
   - 未执行的 `candidate` 不直接对真实 outcome 结算，保持候选状态或按明确规则淘汰。
2. 对每个 target：
   - 检查 target 在下一快照中存在且不是 missing；
   - 计算 `loss(pred, actual)`、`loss(formal, actual)`、`loss(baseline, actual)`；
   - 计算相对基线 gain 和相对 formal 的辅助比较；
   - 标记预测为 `settled`，每个 record 只处理一次；
   - 缺失 target 标记 `invalid_targets`。
3. 更新属性统计：
   - 预测误差 EMA、置信度/校准、可靠性、最后有效时间；
   - 更新触发强度/疲劳；
   - 更新记忆召回统计。
4. 发出 `ResidualReport` 和新一步可读的残差属性。

### 7.3 置信度

置信度必须与误差统计挂钩并校准：

- 不能用未归一的原始误差倒数；
- 每个 target 保存 `error_ema / baseline_ema / sample_count / last_updated`；
- 置信度是任务无关的、范围 `[0,1]` 的可靠性估计，可由校准残差得到；
- 预测长期不优于 baseline 时置信度必须下降，并触发被动权重衰减/关闭该属性；
- 没有足够反馈的 target 置信度低或标为未知，不默认高置信。

### 7.4 延迟与截断

- `horizon > 1` 的预测在到达对应 clock 时结算；
- episode 结束/终止导致目标不可达时标记 `cancelled` 或 `invalid`，不能当成正确；
- 评测模式只允许发出和结算只读记录，不更新学习器/属性统计（或只在隔离的 shadow 副本中结算）。

---

## 8. 内部操作与控制协议

### 8.1 候选操作

```text
InternalCandidate(
    operation: OperationSpec,
    targets: tuple[TargetRef, ...],
    predicted_effect: Mapping[TargetRef, float | ndarray] | None,
    predicted_cost: float,
    available: bool,
    reason: str | None,
)
```

候选由组件和注册表提供；外部任务动作不进入内部候选（除非上层显式映射为组件操作）。

### 8.2 控制器

```python
class InternalActionPolicy(Protocol):
    def propose(self, snapshot: StateSnapshot, context) -> Sequence[InternalCandidate]: ...
    def select(self, candidates, predictions, objective, context) -> InternalChoice: ...
    def settle(self, choice, outcome, residuals) -> None: ...
```

`InternalChoice`：

```text
choice = "none" | InternalCandidate
mode = "off" | "shadow" | "live"
confidence = ...
expected_net_value = ...
```

权限：

- `off`：不生成真实执行，只保持原 V2 路径；
- `shadow`：生成候选、预测和选择记录，不 invoke；
- `live`：仅当配置显式开启、控制器通过验证/门控、操作可执行且预算足够时 invoke。

### 8.3 执行、成本与回退

- `invoke` 前后记录 `OperationReceipt`：operation、component、clock、cost、success、error、before/after 摘要；
- 执行失败不能静默忽略；是否回退由组件/控制器显式处理并记录；
- 内部操作造成的系统状态变化只能进入下一快照，不能影响当前已冻结决策；
- 内部控制器优化目标必须包含真实任务后果/外部基线和真实成本，不能只优化内部残差/置信度；
- 任何 live 权限都要有配对验证/回退点；检查点恢复后可关闭权限回到基线。

---

## 9. V2 接入与逐步时序

### 9.1 V2 核心适配

V2 核心组件通过适配器接入：

| V2 组件 | 适配通道/能力 |
| --- | --- |
| `Encoder` | `encoder.dim` 等只读模型信息 |
| `Memory` | `memory.dim / norm / frames`，可选 `reset` 操作 |
| `WorldModel` | 预测器适配（`UnifiedPredictor`），可暴露模型健康指标 |
| `ValueModel` | 价值/风险读数，可选属性 |
| `Planner / Behavior` | 只读策略统计；外部动作接口保持原样 |
| 内部规则/策略模块 | 自身通道 + `OperationSpec` 候选 |

V2 核心仍通过自己的 `System` 完成外部任务环；`SelfInterface` 不替代外部规划器。

### 9.2 单步时序

```text
0. 进入新 clock t；上一轮 pending predictions 已结算
1. V2 编码观察，构建 core state φ 与输入值
2. 组件 read(snapshot_view) 发布组件通道（只读）
3. 构造冻结 StateSnapshot S_t（core + self + 已结算属性）
4. PassiveField 读取 S_t/有限历史，生成 PassiveTrigger 队列
5. 对预算内触发调用 UnifiedPredictor.predict(action=None)，生成 pending
   passive PredictionRecord 与属性候选
6. V2 Planner/Behavior 选择 external action（不影响被动记录）
7. InternalActionPolicy 选择 internal operation（off/shadow/live）
8. 冻结 formal PredictionRecord（实际执行动作）及候选/操作回执
9. 执行环境动作与（若 live）内部操作，收集真实 outcome/cost
10. 构造真实 S_{t+1}（core 下一状态 + 已执行提交）
11. ResidualComparator 结算 pending passive/formal 预测；更新残差/置信度/属性/记忆
12. 提交 TransitionRecord 给 V2 学习器/统一预测器训练
13. 将实际残差/成本/归因写入审计；进入 t+1
```

评测模式：

- 运行 1–11 的只读版本；
- 禁止更新预测器、属性统计、置信度、记忆、控制器；
- 输出可在隔离 shadow 副本中结算用于诊断，但不能回写主对象；
- 事件顺序和输入快照保持可复现。

---

## 10. 容量、持久化与版本

- 快照历史/预测记录/属性/边/操作回执均有容量上限；
- 淘汰策略确定性、可解释（低 support、低置信、过期、低相关）；
- 检查点包含：组件 spec/状态、属性层、预测记录/待结算状态、预测器/策略版本、时钟；恢复后不能重新学习过去的 pending 记录；
- 版本不兼容时拒绝加载或按显式迁移；
- 属性/预测记录需要 `clock`、`source`、`predictor_version`；
- 多线程/异步实现必须保证冻结快照和预测记录不可变；异步操作以 pending operation 记录进入未来 clock 结算。

---

## 11. 测试与验收矩阵

| 契约 | 必须测试 |
| --- | --- |
| 单快照 | 同一步所有组件/属性/预测引用同一 `clock/version` |
| 一步因果 | 未来快照/outcome 不影响当前预测；`predict(action=None)` 不读取实际动作 |
| 冻结预测 | 预测创建后修改被拒绝；每个 record 只能 settle 一次 |
| 残差对比 | passive/formal/baseline 误差一致；缺失 target 不计 0；延迟/截断正确标记 |
| 被动无权限 | 被动层不能写 core、不能 invoke、不能改变外部动作 |
| 组件协议 | 重复/非法/缺失/非有限通道拒绝；故障组件隔离 |
| 默认隔离 | 自身层关闭时 V2 行为与基线逐位一致 |
| 评测冻结 | evaluate 不更新 predictor/attribute/confidence/memory/control |
| 控制权限 | off/shadow 不执行；live 有成本/回执/回退；失败不静默成功 |
| 有界 | 通道/属性/边/预测/操作/历史达到上限后按确定性策略淘汰 |
| 任务无关 | 同一实现可换任务；不存在任务 ID/名称分支 |
| 检查点 | 保存恢复后 pending 记录、属性、版本一致 |

---

## 12. 仍需确认的实现选择

这些不是契约冲突，但实现前需要定：

1. **统一事件时钟**：内部操作是否全部与外部 step 共用一个 clock，还是允许独立异步 operator clock（若允许，必须用 pending operation 显式表示在途状态）；
2. **被动预测器的 `action=None` 语义**：动作边际化、无动作动态，还是默认动作分布；
3. **残差损失默认集**：连续通道用 MAE/MSE 的哪一种、概率端口如何声明；是否复用 V4 `OutcomeContract` 并在 V2 定义轻量版本；
4. **属性持久化策略**：被动属性是否只保留短期窗口，哪些属性可跨 episode 保留；
5. **内部动作空间**：外部动作和内部操作是在同一个 `ActionRef` 空间统一规划，还是保持外部 Planner 主导、内部控制器独立选择（本文默认后者，但共享统一状态/反馈）。

---

## 13. 实施顺序

1. **只写 `contracts.py` + `protocols.py`**：数据类、校验、枚举、Protocol；不加任何算法；
2. **`snapshot.py` + `registry.py`**：不依赖 V2 运行时可测试的纯数据/协议测试；
3. **`predictor.py` + `residual.py`**：先用 mock/V2 适配器验证预测冻结、结算一次、基线对比、置信度；
4. **`passive.py` + `memory.py`**：预算触发、属性发布、共现/记忆有限图；
5. **`control.py`**：候选、shadow/live、权限、成本、回退；
6. **`facade.py` + `adapters.py`**：接入 V2 `collect_round/fit/evaluate`，默认关闭和旧路径兼容；
7. 最后再迁移/淘汰 `core/arch` 中的旧原型模块，保持兼容重导出直到调用方全部切换。
