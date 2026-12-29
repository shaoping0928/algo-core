# 组件接入协议（UnifiedComponent）

协议定义在新建的统一包 [core/self_interface/protocol.py](../core/self_interface/protocol.py)；旧的 `core/arch/component_protocol.py` 保留为兼容重导出。它让编码器、记忆、世界模型、规则池、被动属性层、预测器、策略等能以相同方式进入系统的输入/输出和反馈路径。

## 1. 协议契约

组件实现四个方法：

```python
class UnifiedComponent(Protocol):
    def spec(self) -> ComponentSpec: ...
    def read(self, context=None) -> Mapping[str, float | np.ndarray]: ...
    def invoke(self, action, context=None) -> Mapping[str, object]: ...
    def settle(self, feedback) -> None: ...
```

- `spec()`：声明有限、稳定的通道和内部操作；每个组件有唯一 `name`，不能含 `.`。
- `read(context)`：返回当前所有已声明通道的值，用于统一输入；不直接修改核心 `φ`。
- `invoke(action, context)`：执行已声明的组件内部操作；未声明动作或没有执行回调时拒绝。
- `settle(feedback)`：接收真实结果/误差/收益反馈；不能使用未来信息。

所有通道/动作名自动加组件命名空间：`component.channel`、`component.action`。

### 描述符

- `ChannelSpec(name, dim=1, layer="component")`
  - `dim` 是有限向量宽度；`layer` 用于把不同语义分开（如 `memory`、`model`、`self`、`passive`）。
- `ActionSpec(name, cost=0.0)`
  - 只声明可执行内部操作及成本；是否授予动作权限由上层控制策略决定。
- `ComponentSpec(name, version, channels, actions)`
  - 组件级静态契约，禁止重复通道/动作名。

## 2. ComponentRegistry：统一接入 hub

```python
from core.arch import ComponentRegistry, MemoryComponent, WorldModelComponent

registry = ComponentRegistry()
registry.register(WorldModelComponent(system.world))
registry.register(MemoryComponent(system.memory))
values = registry.read({"state": state, "action": action})
registry.settle({"prediction_error": 0.1, "signal": 0.0})
result = registry.invoke("memory.reset")
```

能力：

- **注册与命名空间隔离**：拒绝重复组件/通道/动作，读取时拒绝未声明通道、缺失通道、非有限值和形状不匹配。
- **分层读取**：`read_by_layer()` 按 `ChannelSpec.layer` 分组。
- **反馈广播/定向**：`settle(feedback)` 发给所有组件，或 `settle(feedback, component="world")` 只发给指定组件。
- **内部操作路由**：`invoke("component.action", context)` 只允许已声明动作。
- **绑定统一输入层**：`registry.bind_node_bank(node_bank, shared=False)` 把通道注册为 `NodeBank` input node；`registry.annotate(state, context)` 返回包含通道值的 `State` 副本。之后 `UnifiedNodeGraph` / `UnifiedSelfModel` 会把它们作为统一输入节点看到并预测，核心 `φ` 不变。
  - `shared=False` 时通道标记为 `internal_only`，不扩张已有 `NodeFeatureMap` 宽度；
  - 需要在 `NodeFeatureMap` 中共享时，在构建特征图之前以 `shared=True` 绑定。

## 3. 内置适配器

- `WorldModelComponent(world)`：通道 `state_dim / weight_norm / signal_version`；动作 `reset_bias`。
- `MemoryComponent(memory)`：通道 `dim / norm / frames`；动作 `reset`。
- `InternalTransitionsComponent(transitions, execute=...)`：把 `internal.*` 输入节点暴露为 `internal.<field>` 通道，动作来自 `transitions.actions`；执行实际动作需要显式 `execute` 回调。
- `PassiveAttributeComponent(passive_field)`：把 `NodeAttributeGraph` 的每节点、每属性层暴露为只读 `passive.<kind>__node<id>` 通道。
- `ComponentAdapter(spec, read, invoke, settle)`：任意现有对象都可用回调包装，不需要继承基类。

所有适配器都不会把通道写入核心 `φ`，也没有动作权限；权限、预算、冻结和反馈因果顺序仍由宿主控制层和上层协议约束。

## 4. 当前接线状态

- 协议、注册表和内置适配器已经实现并通过测试；
- `build_search_system(..., component_protocol=True)` 会创建注册表并自动注册 `encoder / memory / world`，开启 `passive_attributes` 时同时注册 `passive`；
- 注册表通道通过 `bind_node_bank(..., shared=False)` 进入 `NodeBank`，每步 `collect_round` 会调用 `registry.annotate(state)` 写入统一 `State.node_values`，并在真实下一步后调用 `registry.settle(feedback)`；
- 因为组件通道在创建 `UnifiedSelfModel` 之前绑定，统一模型会看到并预测这些组件通道；默认 `component_protocol=False` 不改变旧行为；
- `InternalTransitionsComponent` 已提供，但 factory 尚未自动注册它（避免和现有 `internal.rule.*` 输入节点重复）；需要时可由调用方显式接入；
- 注册表动作只提供路由和声明，当前不会自动授予动作权限；内部操作授权仍由控制层和配对验证决定。
