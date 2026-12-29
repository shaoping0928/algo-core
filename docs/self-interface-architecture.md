# V2 统一自身接口架构整理

目标：在 V2 的基础架构上，把对系统自身的监视和操控统一接入同一状态/动作/反馈接口，并把被动预测、残差对比等固有机制沉淀为稳定的分层能力，而不是继续增加平行的独立模块。

## 1. 总原则

1. **V2 核心不变**：`State / NodeBank / EdgeBank / WorldModel / ValueModel / Planner / System` 继续负责外部任务预测与控制。
2. **自身状态进入同一状态图**：组件的自身通道进入统一节点/属性层，由同一套编码、预测和反馈结算读取；不写入核心 `φ`。
3. **一个入口**：只通过一个 `SelfInterface`（或等价聚合对象）启用自身监视、被动层和内部控制，不再在 `build_search_system` 上堆多个并列开关。
4. **一个组件协议**：所有组件通过 `UnifiedComponent` 声明通道、动作和反馈；`ComponentRegistry` 是唯一组件接入总线。
5. **预测能力复用 V2**：被动预测、统一预测都复用 V2 的预测栈/状态图；不另造第二套预测器。
6. **分层不混淆**：
   - 核心状态层（`φ`）
   - 组件自身状态层（input nodes / component channels）
   - 被动属性层（共现、关联、记忆、预测、残差、置信度）
   - 内部操作层（候选操作、成本、执行）
   - 控制层（外部策略 / 内部策略）
7. **默认关闭、权限分离**：被动预测和属性默认没有动作权限；内部控制需要显式开启并经过配对验证；`evaluate` 冻结不更新学习器/属性。
8. **有限、因果、任务无关**：通道、容量、历史、动作、预算都有上限；不得使用任务 ID、任务专用特征或未来反馈。

## 2. 目标结构

```text
V2 外部任务层
  Environment → Encoder/Memory → State(φ + inputs) → WorldModel/Value/Planner
                                      │
                                      ├── 核心 φ：外部任务状态
                                      └── 自身通道：组件状态 / 被动属性 / 残差
                                              ▲
ComponentRegistry（唯一组件总线）
  - 组件声明：ComponentSpec(channels, actions)
  - read：发布自身通道
  - invoke：执行已声明内部操作
  - settle：接收真实反馈
  - bind_node_bank：把通道映射到统一 State 输入层
                                              │
PassiveField（被动属性场）
  - 由当前节点/组件状态变化自动触发
  - 使用 V2 预测结果（WorldModel / 统一预测扩展）作为 prediction
  - 产出分层属性：cooccur / association / memory / prediction /
    prediction_error / memory_error / confidence
  - 只写属性层，不写核心 φ，无动作权限
                                              │
ResidualComparator（残差对比）
  - 对每个真实步骤冻结的预测做结算
  - 比较：passive prediction、formal prediction、persistence/baseline
  - 输出：prediction_error、formal_error、relative_gain、confidence、novelty
  - 更新属性可靠性/触发强度；不直接决定动作
                                              │
SelfControl（内部控制层，显式 opt-in）
  - 内部候选操作来自组件 ActionSpec（如规则池 keep/swap/defer）
  - 统一内部策略选择操作，或 shadow 只记录
  - 外部动作仍由 V2 Planner/Behavior 决定
```

## 3. 组件协议

协议定义在 [core/self_interface/protocol.py](../core/self_interface/protocol.py)：

```python
class UnifiedComponent(Protocol):
    def spec(self) -> ComponentSpec: ...
    def read(self, context=None) -> Mapping[str, float | np.ndarray]: ...
    def invoke(self, action: str, context=None) -> Mapping[str, object]: ...
    def settle(self, feedback: Mapping[str, object]) -> None: ...
```

- `ChannelSpec(name, dim, layer)`：唯一命名空间通道，分层保存；
- `ActionSpec(name, cost)`：组件可声明内部操作，但不自动获得权限；
- `ComponentSpec`：组件静态契约；
- `ComponentRegistry`：
  - 注册/校验/命名冲突检查；
  - `read` / `read_by_layer`；
  - `invoke` 路由内部操作；
  - `settle` 广播/定向反馈；
  - `bind_node_bank` 将通道绑定为统一输入节点；
  - `annotate` 把当前通道值写入 `State.node_values`。

### 组件接入约定

- 组件只读自身/宿主上下文，不在 `read` 中修改核心状态；
- `read` 的输出必须包含全部声明通道，有限且维度匹配；
- `settle` 只能读取上一步真实结果，不读取未来；
- 任何会改变核心状态的组件逻辑必须经过显式动作或宿主结算，不能通过属性写入绕过；
- 组件名称、通道名、动作名稳定，不含任务 ID。

## 4. 固有机制

### 4.1 被动预测

- **触发**：节点值变化、组件通道变化、共现/关联激活、记忆命中、上一步残差；
- **计算**：直接使用 V2 预测器或统一预测器对当前统一状态给出的预测；
- **写入**：结果只写入 `prediction` 属性，带 `pending / clock / source`；
- **边界**：有预算/容量/传播深度限制，不能递归无限触发，不改变核心值。

### 4.2 残差对比

每个真实步骤都冻结被动预测，并在下一步真实状态到来后比较：

```text
passive_error = loss(passive_prediction, actual_next)
formal_error  = loss(formal_prediction, actual_next)
baseline_error = loss(persistence_or_baseline, actual_next)
relative_gain = (baseline_error - passive_error) / max(baseline_error, eps)
```

输出属性：

- `prediction_error`
- `prediction_error_formal`
- `prediction_gain`
- `confidence`（校准后的可靠性，而不是简单误差倒数）
- `novelty / surprise`

这些残差用于下一步被动触发、触发强度、记忆召回权重和可靠性估计，但**不直接改写外部动作或核心状态**。

### 4.3 联想与分层属性

- 共现/关联：按组件通道或核心节点记录，分 unsigned / signed 属性；
- 记忆：有界、已结算状态的最近邻/相似度；需要记录歧义（相同状态多个不同下一值）；
- 属性分层：`core / self / passive / residual / confidence`，不同层不能同名合并；
- 每个属性有来源、时间、状态（pending/settled）、计数和容量上限。

## 5. 现有模块的收敛计划

| 现有模块 | 目标定位 | 动作 |
| --- | --- | --- |
| `State / NodeBank / EdgeBank / WorldModel / ValueModel / Planner` | V2 基础契约 | 保持稳定，不加入自身专用分支 |
| `core/self_interface/protocol.py` | 唯一组件接入协议与总线 | 已迁入新包；`core/arch/component_protocol.py` 为兼容重导出 |
| `UnifiedSelfModel` | 统一转移预测器（核心 φ + 自身通道） | 收敛为 V2 预测扩展，不再作为与宿主预测器平行的第二套通用预测器；保留检查点/回放 |
| `PassiveAttributeField / NodeAttributeGraph` | 常驻被动属性与反馈层 | 收敛为 `SelfInterface` 的一部分，统一使用 V2/统一预测；不再维护独立预测器 |
| `InternalTransitions` | 规则池自身通道与内部决定适配器 | 通过 `UnifiedComponent` 暴露通道/动作候选；候选选择交给内部策略，不在规则池内硬接统一控制 |
| `PointerRetention._unified_choice` | 规则池适配器 | 只产生候选与上下文；统一选择逻辑迁到 `SelfControl` / `InternalActionPolicy` |
| `NodeReasoning / PassiveInputs` | 付费读取与局部推理策略 | 保留为策略组件，读取 passively 发布的属性；与被动属性层去重，不再各自维护预测/误差口径 |
| `UnifiedNodeGraph` | 统一状态编码 | 与组件通道/属性层使用同一输入视图；避免多套 input node 命名空间 |
| V4 `PassiveField` | V4 独立入口 | 不并入 V2；保持边界，仅共享协议思想 |

## 6. 建议的最小落地顺序

### P0：冻结新增功能，统一入口
- 保留一个 `SelfInterfaceConfig`（聚合现有开关）；
- `System` 里只保留一个 `self_interface` 生命周期钩子；
- 增加不变量测试：
  - 预测只读上一步；
  - `evaluate` 不更新任何自身学习器；
  - 默认未启用时行为逐位不变；
  - 通道命名唯一、有限值、容量有界。

### P1：统一输入/属性总线
- `ComponentRegistry` 作为唯一组件注册入口；
- `PassiveField` 通过 `ComponentProtocol` 发布属性；
- 统一 V2 预测器输出核心 + 自身通道；`UnifiedSelfModel` 只承担统一预测扩展；
- 组件通道、被动属性、统一状态只保留一套命名/编码路径。

### P2：统一内部控制
- 提升内部动作为通用 `InternalAction`（名称、成本、前置条件、执行器）；
- 定义 `InternalActionPolicy` 协议：输入当前统一状态、候选和预测，输出选择/分数/是否 shadow；
- `PointerRetention` 只提供候选与执行；所有内部动作权限统一由一个策略和配对验证管理。

### P3：质量与清理
- 每步残差比对必须产生可统计的质量指标：passive/formal/persistence MAE、skill、confidence 校准、memory 歧义；
- 预测不优于基线时自动降级属性权重/关闭属性；
- 删除被合并的重复模块和探针，文档只保留一份总架构与验证口径。

## 7. 当前已完成的接线

- `ComponentRegistry` 已能注册组件、校验通道、绑定 `NodeBank`、进入 `UnifiedNodeGraph`；
- `build_search_system(..., component_protocol=True)` 自动接入 `encoder / memory / world / passive`；
- `System.collect_round` 每步执行组件 `annotate / settle`；
- `PassiveAttributeField` 已改用 V2 `RidgeWorldModel` 的预测，并有每步反馈结算；
- `UnifiedSelfModel` 已能读取核心与自身输入节点，并在 `control_mode=live` 下通过规则池选择内部操作。

尚未收敛的关键点仍是：统一预测器/统一属性层/统一控制策略还没有合成一个 `SelfInterface`，当前实现只是各层已经可运行，需要按上面的顺序收口。
