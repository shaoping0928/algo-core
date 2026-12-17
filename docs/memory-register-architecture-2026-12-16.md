# 记忆、寄存器与内部决策架构说明

> **阅读顺序**　先看[当日晚间的架构总览与实际接线](architecture-2026-12-16.md)。本文第 1–13 节保留早期对象设计，第 14–15 节记录统一运行时和单跳指针接入时的状态。后续的多跳搜索、结构复用和两槽控制改造见总览。

> 基线：`d6c430a`（2026-12-16）
>
> 本文澄清状态节点、经历记忆、工作集寄存器、内部操作、自观测与反馈的边界。各节中的“当前实现”以撰写该节时的版本为准。
>
> 约束：新机制全部 opt-in；默认路径、外部动作空间和 `φ` 契约不变；任务标签、答案、槽号、记录号不进入学习特征。

---

## 1. 术语与对象边界

### 1.1 五个层次

| 层次 | 对象 | 当前职责 | 是否进入 `φ` |
|---|---|---|---|
| 状态层 | `State`、`NodeBank`、`Node`、`NodeRegion`、`EdgeBank`、`InputNode` | 当前状态因子、局部统计、结构关系、运行时输入 | 是（InputNode 除外） |
| 经历层 | `ExperienceTree`、`MemoryNode`、`MemoryGraph` | 真实经历、压缩树、多 key 检索地址 | 否 |
| 工作集层 | `MemoryRegisterBank`、`RegisterSlot` | 固定容量工作集、槽位读写/淘汰/只读观察 | 否 |
| 内部决策层 | `DecisionRegisters`、`RegisterSession`、`TransitionMemory`、`RegisterPolicy` | 读/写/第二读/保留/推进/绕过等内部操作 | 否 |
| 自观测/反馈层 | `RegisterObservation`、`Binding`、`RegisterStep`、`RegisterFeedback`、`DelayedCredit` | 内部状态快照、操作轨迹、延迟信用 | 否 |

### 1.2 关键对象

```text
State
  vector / node_ids / observed_mask / node_values / info

MemoryNode
  id / kind / keys / context / value / stats / parent / children / active

RegisterSlot
  id / node / age / hits / last_used / pinned / active / generation

Components
  tuple[(node_id, local_offset, value), ...]
  仅表示观察到的分量，不表示槽位地址或距离

RegisterObservation
  before / schema / capacity / query / bindings
  决策前的只读工作集快照

RegisterStep
  query / read / second_read / source / written / evicted / retained /
  effects / version / derived / ...
  一次内部决策的轨迹记录

RegisterConfig
  slots / budget / placement / scope / second / feedback /
  reinterpret / concept_lag / value_concepts / recursive_value /
  explore_pairs / accumulate
```

`Components` 是内部观测和内部操作的基础表示。  
节点编号标识“哪一列”，不是数值距离；缺失分量与数值 0 不同。

---

## 2. 总体架构

```mermaid
flowchart TB
    subgraph ENV["外部环境"]
        OBS["obs_t"]
        ACT["external action_t"]
        FB["feedback_t"]
    end

    subgraph STATE["状态层 / 状态轴"]
        PHI["State φ"]
        NB["NodeBank\nNode / NodeRegion"]
        EB["EdgeBank"]
        IN["InputNode\npain / value / risk"]
        NB --> PHI
        EB --> PHI
        IN --> PHI
    end

    subgraph EXP["经历层 / 时间轴"]
        ET["ExperienceTree\nframe / passage / episode"]
        MG["MemoryGraph\nMemoryNode / keys / context / stats"]
        MR["MemoryReadout\ngate / consensus / abstain / margin_bias"]
        ET --> MG --> MR
    end

    subgraph WORK["工作集层"]
        RB["MemoryRegisterBank\nfixed slots"]
        RO["RegisterObservation\nread-only snapshot"]
        RB --> RO
    end

    subgraph INTERNAL["内部决策层（全部 opt-in）"]
        FQ["DecisionRegisters\nRegisterSession\nFittedQ path"]
        TM["TransitionMemory\nSymbolContext\nsymbol stream"]
        RP["RegisterPolicy\nload / keep / advance / bypass"]
        TM --> RP
    end

    subgraph FEEDBACK["自观测 / 反馈层"]
        RF["RegisterFeedback\nDelayedCredit\nfactual operation credit"]
        RE["reinterpret\nregister_view\nno factual credit"]
    end

    OBS --> PHI
    PHI --> FQ
    PHI --> TM
    FQ --> ACT
    TM --> ACT
    ACT --> ENV
    ENV --> FB
    FB --> RF
    RF --> FQ
    RF --> TM
    FQ --> RB
    TM --> RB
    MG --> RB
    RB --> MR
    MG --> MR
    RO --> FQ
    RO --> RP
    MR --> FQ
    RE --> FQ
```

这张图只表示**当前代码的组件关系**，不代表所有箭头在默认配置下都开启。实际上：

```text
默认：
  registers = None
  register_control = False
  MemoryGraph 未自动接入 System 决策
  MemoryReadout 主要通过 probe / 显式调用使用
```

---

## 3. 当前代码模块图

```mermaid
flowchart LR
    subgraph M["记忆与工作集"]
        MN["memory_nodes.py\nMemoryNode / MemoryGraph"]
        MRO["memory_readout.py\nMemoryReadout"]
        MRB["memory_registers.py\nMemoryRegisterBank"]
    end

    subgraph I["自观测与内部决策"]
        SO["self_observation.py\nBinding / RegisterObservation"]
        RF["register_feedback.py\nRegisterFeedback / DelayedCredit"]
        RP["register_policy.py\nRegisterPolicy"]
        DR["decision_registers.py\nDecisionRegisters / RegisterSession"]
        TM["transition_memory.py\nTransitionMemory"]
        VC["value_concepts.py\nvalue concept selection"]
    end

    subgraph S["系统集成"]
        LOOP["loop.py\nSystem.collect_round / fit / evaluate"]
        FACT["factory.py\nbuild_reference_q_system"]
        REF["reference.py\nFittedQ"]
        SW["symbol_world.py\nSymbolWorldModel / SymbolContext"]
        NODES["nodes.py\nNodeBank / InputNode"]
    end

    MN --> MRO
    MN --> MRB
    MN --> SO
    MN --> TM
    MRB --> SO
    MRB --> DR
    MRB --> TM
    MRO --> TM
    SO --> DR
    SO --> TM
    RF --> DR
    RP --> TM
    DR --> RF
    DR --> SO
    DR --> MRB
    TM --> RP
    TM --> MRO
    TM --> MRB
    FACT --> DR
    FACT --> REF
    LOOP --> DR
    LOOP --> RF
    LOOP --> SW
    SW --> TM
    REF --> NODES
```

### 3.1 PlantUML 组件图

```plantuml
@startuml
!theme plain
title 当前模块依赖（d6c430a）

package "记忆与工作集" {
  component "memory_nodes.py" as MN
  component "memory_readout.py" as MRO
  component "memory_registers.py" as MRB
}

package "自观测与内部决策" {
  component "self_observation.py" as SO
  component "register_feedback.py" as RF
  component "register_policy.py" as RP
  component "decision_registers.py" as DR
  component "transition_memory.py" as TM
  component "value_concepts.py" as VC
}

package "系统集成" {
  component "loop.py" as LOOP
  component "factory.py" as FACT
  component "reference.py" as REF
  component "symbol_world.py" as SW
  component "nodes.py" as NODES
}

MN --> MRO
MN --> MRB
MN --> SO
MN --> TM
MRB --> SO
MRB --> DR
MRB --> TM
MRO --> TM
SO --> DR
SO --> TM
RF --> DR
RP --> TM
DR --> RF
DR --> SO
DR --> MRB
TM --> RP
TM --> MRO
TM --> MRB
FACT --> DR
FACT --> REF
LOOP --> DR
LOOP --> RF
LOOP --> SW
SW --> TM
REF --> NODES
@enduml
```

---

## 4. 对象关系图

```mermaid
classDiagram
    class MemoryKeys {
      hidden
      content
      entity
      context
      extra
    }

    class MemoryContext {
      level
      episode
      step
      passage
      schema
      source
      target
      action
      nodes: NodeContext
    }

    class NodeContext {
      state_nodes
      input_nodes
      node_values
      observed: Components
    }

    class MemoryStats {
      count
      support
      recency
      uncertainty
      last_seen
      protected
    }

    class MemoryNode {
      id
      kind
      active
      parent
      children
      keys: MemoryKeys
      context: MemoryContext
      value: dict
      stats: MemoryStats
    }

    class RegisterSlot {
      id
      node: MemoryNode
      age
      hits
      last_used
      pinned
      active
      generation
    }

    class MemoryRegisterBank {
      slots: RegisterSlot[]
      policy
      tick()
      read()
      write()
      sync()
      load()
      query()
      visible_slots()
    }

    class Binding {
      slot
      generation
      record
      source
      schema
      level
      age
      support
      content: Components
      similarity
    }

    class RegisterObservation {
      before
      schema
      capacity
      query: Components
      bindings: Binding[]
      capture()
      features()
      project()
    }

    MemoryNode *-- MemoryKeys
    MemoryNode *-- MemoryContext
    MemoryNode *-- MemoryStats
    MemoryContext *-- NodeContext
    MemoryRegisterBank o-- RegisterSlot
    RegisterSlot o-- MemoryNode
    RegisterObservation o-- Binding
    Binding ..> MemoryNode : record id
```

### 4.1 PlantUML 类型图

```plantuml
@startuml
!theme plain
title 记忆、寄存器与自观测类型关系

class MemoryKeys {
  hidden
  content
  entity
  context
  extra
}

class MemoryContext {
  level
  episode
  step
  passage
  schema
  source
  target
  action
  nodes : NodeContext
}

class NodeContext {
  state_nodes
  input_nodes
  node_values
  observed : Components
}

class MemoryStats {
  count
  support
  recency
  uncertainty
  last_seen
  protected
}

class MemoryNode {
  id
  kind
  active
  parent
  children
  keys : MemoryKeys
  context : MemoryContext
  value : dict
  stats : MemoryStats
}

class RegisterSlot {
  id
  node : MemoryNode
  age
  hits
  last_used
  pinned
  active
  generation
}

class MemoryRegisterBank {
  slots : RegisterSlot[]
  policy
  tick()
  read()
  write()
  sync()
  load()
  query()
  visible_slots()
}

class Binding {
  slot
  generation
  record
  source
  schema
  level
  age
  support
  content : Components
  similarity
}

class RegisterObservation {
  before
  schema
  capacity
  query : Components
  bindings : Binding[]
  capture()
  features()
  project()
}

MemoryNode *-- MemoryKeys
MemoryNode *-- MemoryContext
MemoryNode *-- MemoryStats
MemoryContext *-- NodeContext
MemoryRegisterBank o-- RegisterSlot
RegisterSlot o-- MemoryNode
RegisterObservation o-- Binding
Binding ..> MemoryNode : record id
@enduml
```

---

## 5. 经历树、记忆图与读出

### 5.1 写入与视图

```mermaid
flowchart LR
    TR["真实 Transition / Frame"] --> ET["ExperienceTree\nframe / passage / episode"]
    ET --> FET["from_experience_tree\n本地 step / 因果 context"]
    FET --> MG["MemoryGraph"]
    MG --> NODES["MemoryNode\nepisode / passage / frame"]
    NODES --> Q["query\nspace / context / before / min_support"]
    NODES --> QT["query_tree\nparent prior -> leaf rerank"]
    Q --> RD["MemoryReadout"]
    QT --> RD
    RD --> OUT["value / pain / labels / gate / consensus"]
```

当前实现中：

- `MemoryGraph` 是 `ExperienceTree` 的可检索视图；
- 父节点只是索引/摘要，叶子仍保留；
- `from_experience_tree` 修正了局内 `step`、passage 快照和 `key_builder` 的因果边界；
- `MemoryReadout` 支持：
  - 标量 `value` / `pain` 残差；
  - 标签分布 `labels`；
  - `margin_bias`；
  - `gate`、`confidence`、`consensus`、`abstain`。

### 5.2 三条“记忆路径”不是同一条

当前代码同时存在三条相关但不同的路径：

```text
A. MemoryGraph 视图路径
   ExperienceTree -> MemoryGraph -> MemoryReadout
   主要用于经历检索、对话/场景 probe、显式调用

B. FittedQ 内部寄存器路径
   当前 State 的 observed_components
   -> RegisterSession
   -> MemoryRegisterBank（存放当前观测的 MemoryNode）
   -> State.info["register_read"]
   -> DecisionRegisters.transform -> FittedQ

C. SymbolContext / TransitionMemory 路径
   当前 stream 的隐藏键/历史
   -> ring records（capacity=1024）
   -> MemoryRegisterBank（当前取出的 neighbors）
   -> MemoryReadout -> base/state/suffix 混合
```

因此不能把 `MemoryRegisterBank` 理解成“总是从 `MemoryGraph` 检索”：

```text
MemoryGraph -> RegisterBank 是显式 load 路径
FittedQ 路径 存入的是当前观测组件，不是 MemoryGraph 节点
TransitionMemory 存入的是 ring 中的历史转移节点
```

### 5.3 `MemoryRegisterBank` 生命周期

```mermaid
stateDiagram-v2
    [*] --> Free
    Free --> Active: write / load / sync / _place
    Active --> Active: read / get / query\n(hits++ / touch)
    Active --> Active: tick\n(age++)
    Active --> Active: pinned\n(protected from victim)
    Active --> Free: invalidate / clear / evict
    Active --> InactiveNode: node.active = False
    InactiveNode --> Free: live() / clear()
    Active --> Active: generation++ on replacement
    Free --> [*]
```

### 5.4 PlantUML 槽位状态图

```plantuml
@startuml
!theme plain
title RegisterSlot 生命周期

[*] --> Free
Free --> Active : write / load / sync / _place
Active --> Active : read / get / query (hits++, touch)
Active --> Active : tick (age++)
Active --> Active : pinned (protected)
Active --> Free : invalidate / clear / evict
Active --> InactiveNode : node.active = False
InactiveNode --> Free : live() / clear()
Active --> Active : generation++ on replacement
Free --> [*]
@enduml
```

---

## 6. FittedQ 路径：`DecisionRegisters` + `RegisterSession`

### 6.1 何时创建、何时调用

当前入口是：

```python
build_reference_q_system(..., registers=RegisterConfig(...))
```

```text
构造阶段：
  DecisionRegisters 作为 FittedQ.state_map 构造
  paired = (config.second != "disabled")

每 episode：
  System.collect_round / evaluate
    -> registers.episode(episode, seed)
    -> RegisterSession
    -> 创建本地 MemoryRegisterBank(slots=config.slots)

每个外部 step：
  State 构造
    -> session.decide(state, register_observer)
    -> state 带 register_read / register_second_read
    -> value.q_values(state)
        -> DecisionRegisters.transform(state)
    -> behavior.act / planner

每 episode 结束：
  真实 trajectory 保存 register_step / register_q /
  register_predictions / register_supported

fit：
  registers.review(evidence, encoded)
    -> RegisterFeedback / DelayedCredit / relevance / retention
  如果 reinterpret=True：
    registers.reinterpret(value_encoded)
      -> 重走当前策略，生成 register_view
  如果 value_concepts > 0：
    select_value_concepts(...)
```

### 6.2 时序图

```mermaid
sequenceDiagram
    participant Sys as System
    participant Sess as RegisterSession
    participant Bank as MemoryRegisterBank
    participant Obs as RegisterObservation
    participant DR as DecisionRegisters
    participant FQ as FittedQ
    participant Pol as Behavior/Planner
    participant Rev as RegisterFeedback

    Sys->>Sess: episode(episode, seed)
    loop 每个 external step
        Sys->>Sys: build State
        Sys->>Sess: decide(state, observer)
        Sess->>Bank: tick()
        Sess->>Obs: capture(bank, query, before, schema)
        Obs-->>Sess: immutable snapshot
        Sess->>Bank: read / write / invalidate
        Sess-->>Sys: state(info=register_read/...) + RegisterStep
        Sys->>FQ: q_values(state)
        FQ->>DR: transform(state)
        DR->>DR: read register_read / register_second_read
        DR-->>FQ: feature vector
        FQ-->>Sys: Q values
        Sys->>Pol: act(state, history)
        Pol-->>Sys: external action
    end
    Sys->>Rev: fit -> registers.review(...)
    Rev-->>DR: relevance/retention/second effects
    Sys->>DR: registers.reinterpret(encoded)
    DR->>Sess: replay with register_view (no factual credit)
```

### 6.3 `RegisterSession.decide` 内部流程

```mermaid
flowchart TD
    A["capture query = observed_components(state)"] --> B["bank.tick()"]
    B --> C["RegisterObservation.capture(...)"]
    C --> D["items = view.bindings"]
    D --> E["explore = rng and (not fitted or random < exploration)"]
    E --> F["remaining = budget"]
    F --> G{"accumulate/explore_pairs\nand varying?"}
    G -- yes --> H["maybe select merge candidate"]
    G -- no --> I["no merge"]
    H --> J["select read source"]
    I --> J
    J --> K{"read selected?"}
    K -- yes --> L["bank.read(slot)\nread = observed; source = step\nremaining -= 1"]
    K -- no --> M["read = ()"]
    L --> N["decide write / replacement"]
    M --> N
    N --> O{"write?"}
    O -- yes --> P["invalidate victim if needed\nwrite MemoryNode(observed=payload)"]
    O -- no --> Q["no write"]
    P --> R{"second read?"}
    Q --> R
    R -- yes --> S["bank.read(other.slot)\nwrite = False"]
    R -- no --> T["done"]
    S --> T
    T --> U["build RegisterStep"]
    U --> V["return state copy with\nregister_read / register_second_read"]
```

### 6.4 PlantUML 活动图

```plantuml
@startuml
!theme plain
title RegisterSession.decide（FittedQ 路径）

start
:query = observed_components(state);
:session.bank.tick();
:view = RegisterObservation.capture(bank, query, before, schema);
if (observer?) then (yes)
  :observer(view);
endif
:items = view.bindings;
:explore = rng and (not fitted or random < exploration);
:remaining = budget;

if (accumulate/explore_pairs and varying?) then (yes)
  :maybe choose merge candidate;
else (no)
  :no merge;
endif

:select read source;
if (read selected?) then (yes)
  :node = bank.read(slot);
  :read = node.context.nodes.observed;
  :source = node.context.step;
  :remaining -= 1;
endif

:decide write / replacement;
if (write?) then (yes)
  :invalidate victim if needed;
  :bank.write(MemoryNode(observed=payload));
endif

if (second read?) then (yes)
  :bank.read(other.slot);
  :write = False;
endif

:RegisterStep(...);
:return state with register_read / register_second_read;
stop
@enduml
```

### 6.5 关键形式

内部操作的表示是：

```python
read: Components
second_read: Components
query: Components
derived: Components
```

其中：

```python
Components = tuple[(node_id, local_offset, value), ...]
```

它们不是槽位地址，也不是原始向量。槽位地址单独存在：

```text
RegisterStep.source / second_source / retained / evicted
Binding.slot / generation
```

`DecisionRegisters.transform(state)` 只读取：

```python
state.info["register_read"]
state.info["register_second_read"]
```

然后：

```text
_vector(...)
  按 axes 投射到固定列
  如果 paired:
    生成 sum/outer product 的对称表示
  如果 value_graph:
    追加价值概念列
```

所以寄存器操作不改变 `φ`，改变的是：

```text
State.info 中的读取内容
-> DecisionRegisters 输出的特征列
-> FittedQ 的 Q 值
-> 外部动作选择
```

---

## 7. 符号/文本路径：`SymbolContext` + `TransitionMemory`

### 7.1 何时调用

```python
context = model.context_stream(config, register_observer=...)
```

内部结构：

```text
SymbolContext
  model
  memory = TransitionMemory(config, hidden_dim, register_observer)
  snapshot

TransitionMemory
  keys            (capacity, width)
  histories       (capacity, max_order)
  records         list[MemoryNode]
  bank            MemoryRegisterBank(slots=neighbors)
  reader          MemoryReadout(bank, k=neighbors, label_field="next")
  controller      RegisterPolicy 或 None
```

每个符号：

```python
context.observe(symbol)
  -> memory.advance(token, hidden, base_probs, observed, valid_target)
```

### 7.2 时序图

```mermaid
sequenceDiagram
    participant Ctx as SymbolContext
    participant TM as TransitionMemory
    participant Bank as MemoryRegisterBank
    participant RP as RegisterPolicy
    participant MR as MemoryReadout
    participant Ring as ring records

    Ctx->>TM: advance(symbol, hidden, base_probs, observed)
    alt observed and valid_target and previous _key
        TM->>Ring: _settle(label)\nwrite record; update weights
        TM->>RP: settle(assisted, base)
    end
    TM->>TM: update position / history / _key
    TM->>TM: _recall(base)
    TM->>Bank: tick()
    TM->>Bank: read()
    alt controller enabled
        TM->>RP: choose(occupancy, similarity, confidence, match, available, successors)
        RP-->>TM: load / keep / advance / bypass
        TM->>Bank: sync(selected or successors)
    else no controller
        TM->>Bank: clear + write(selected)
    end
    TM->>MR: read(_key)
    MR->>Bank: query(_key, active slots)
    Bank-->>MR: nodes + scores
    MR-->>TM: labels / gate
    TM-->>Ctx: prediction = weights @ [base, state, suffix]
```

### 7.3 操作流

```mermaid
flowchart LR
    A["advance(symbol, hidden, base_probs)"] --> B{"observed and valid_target?"}
    B -- yes --> C["_settle\nwrite ring record\nupdate route weights\nRegisterPolicy.settle"]
    B -- no --> D["no evidence"]
    C --> E["update position / history / _key"]
    D --> E
    E --> F["_recall(base)"]
    F --> G["ordered suffix match"]
    F --> H["_read_registers"]
    G --> I["suffix proposal"]
    H --> J{"controller?"}
    J -- yes --> K["RegisterPolicy.choose"]
    K --> L{"action"}
    L -- bypass --> M["base"]
    L -- load --> N["bank.sync(top neighbors)"]
    L -- advance --> O["bank.sync(successors)"]
    J -- no --> P["bank.clear + write(top neighbors)"]
    N --> Q["MemoryReadout.read(_key)"]
    O --> Q
    P --> Q
    M --> R["proposals"]
    Q --> R
    I --> R
    R --> S["prediction = weights @ proposals"]
```

### 7.4 `RegisterPolicy`

`RegisterPolicy` 的内部动作：

```text
load
keep
advance
bypass
```

特征：

```text
1
occupancy
similarity
confidence
match
successors
线性的操作概念列（如果提供 operation_concepts）
```

选择：

```python
action = controller.choose(...)
```

更新：

```python
controller.settle(assisted=likelihood[1], base=likelihood[0])
```

目标是真实后继的 log-prob 增益，不使用任务奖励或想象标签。

---

## 8. 自观测、反馈、信用与重解释

### 8.1 自观测

```mermaid
flowchart LR
    ST["State"] --> OC["observed_components(state)"]
    OC --> Q["Components\n(node_id, offset, value)"]
    BANK["MemoryRegisterBank"] --> VS["visible_slots(before, schema)\n只读"]
    VS --> RO["RegisterObservation.capture"]
    Q --> RO
    RO --> BIND["Binding[]\nslot/generation/record/source/\nschema/level/age/support/content/similarity"]
    RO --> FEAT["features() / project()\n占用率/覆盖/距离/乘积/匹配"]
```

只读约束：

```text
visible_slots 不改 age / pin / LRU / hits
RegisterObservation 不修改 State 或 live predictor
annotate 只写到 State 副本的 input node
```

### 8.2 事实反馈与重建反馈

```mermaid
flowchart TD
    TRUE["真实操作轨迹\nregister_step / read / second_read /\nregister_q / register_predictions"] --> RF["RegisterFeedback.review(rows, value)"]
    TRUE --> DC["DelayedCredit.review(rows, value)"]
    RF --> TAB["first / second / writes /\nconditioned / pooled"]
    DC --> DCT["access / storage / writes /\npair_access / potential"]
    TAB --> EFF["DecisionRegisters.effect / second_effect / choose_replacement"]
    DCT --> EFF
    EFF --> NEXT["下一次 RegisterSession.decide"]

    TRUE --> RE["reinterpret(rows)"]
    RE --> VIEW["register_view\n仅决策特征"]
    VIEW -. "禁止获得事实操作信用" .-> RF
```

### 8.3 延迟信用与验证

`register_feedback.py` 里的关键检查：

```text
_episodes(rows)
  找到完整 episode
  检查冲突位置
  不完整 episode 不结算

_sources(ordered, row, event)
  源 source 必须早于当前 step
  源写入必须存在
  源版本必须匹配
  源记录必须在之前保留
  second_read 不能没有 first read

RegisterFeedback.review
  使用真实 Q 预测和使用同动作
  比较无读 / 一读 / 二读的误差
  telescoping 归因到实际读取
  延迟信用按 gamma ** (step - source) 衰减

DelayedCredit.review
  只在真实 read 上拟合 marginal / prefix / pair 条件
  写入信用只在真实来源处收到
  explore_pairs 只在真实双读时产生 pair_access
```

### 8.4 `reinterpret` 的隔离

```text
事实轨迹
  -> RegisterFeedback / DelayedCredit
  -> _register_evidence
  -> 操作信用

重建轨迹
  -> RegisterSession.decide(当前策略, 无探索)
  -> register_view
  -> 仅用于 Q 特征
  -> 不进入操作信用
```

`reinterpret` 不创建：

```text
新的外部动作
新的环境反馈
新的训练帧
未执行动作的回报
```

---

## 9. 关键不变量

```text
1. 因果
   只使用 before=(episode, step) 之前的记录
   只有真实 observed + valid_target 的转移才能 _settle
   imagined step 不进入证据/信用
   reuse 的 read 不重跑当前策略

2. 有界
   MemoryRegisterBank 固定 slots
   RegisterConfig budget <= 2
   TransitionMemory capacity 固定
   neighbors 固定

3. 读写分离
   read 不会隐式 pin / refresh / release
   write 只在当前步骤显式发生
   visible_slots 只读

4. 事实与重建分离
   register_view 不能获得操作信用
   未执行动作不计真实反馈
   源版本/来源/保留关系必须可验证

5. 表示隔离
   Components 是观测分量
   节点 id 是列，不是距离
   缺失分量不是观测 0
   slot 地址、record id、时间戳不作为内容特征
   任务标签、答案、人工风险标签不进入学习器

6. 默认关闭
   registers=None -> 无内部 register path
   register_control=False -> 无 TransitionMemory controller
   新机制 opt-in，外部 action space 不变
```

---

## 10. 当前实现与目标设计的差异

### 10.1 当前已实现

```text
经历树 / 记忆图 / 多 key / 压缩树视图
固定槽位 MemoryRegisterBank
只读 RegisterObservation / Binding
FittedQ 的两槽内部操作与 RegisterStep
RegisterPolicy 的 load/keep/advance/bypass
RegisterFeedback / DelayedCredit 延迟信用
reinterpret 事实与决策特征隔离
value_concepts 递归候选与真实留出验收
```

### 10.2 目标设计但尚未统一的部分

```text
1. 统一内部操作候选
   当前 FittedQ 路径的 RegisterSession 与符号路径的
   RegisterPolicy 仍是两套控制器；
   还没有统一的 OperationCandidate / OperationNode 输出节点。

2. 显式自我模型
   当前有 effect 表、delayed credit、second_effect；
   还没有一个系统级的 forward model 预测：
   “执行某内部操作后，内部证据/不确定性/误差/未来预算会怎么变”。

3. 递归内部搜索
   当前主要是每步最多两次操作；
   还没有带成本、后继预测、可停止比较的通用有界内部搜索。

4. 在线自诊断
   当前 review/reinterpret 主要在 fit/replay 阶段；
   还没有每步或每段内部轨迹的递归自诊断策略。

5. 统一记忆入口
   MemoryGraph 尚未默认进入 System；
   三条路径（MemoryGraph / FittedQ registers / TransitionMemory）
   仍各自使用不同工作集来源。

6. 一般任务收益
   当前控制实验为 opt-in；
   8M 符号文本自由续写尚未证实整体改善。
```

---

## 11. 代码索引

```text
core/arch/memory_nodes.py
  MemoryKeys / NodeContext / MemoryContext / MemoryStats
  MemoryNode / MemoryGraph / query / query_tree
  from_experience_tree

core/arch/memory_readout.py
  MemoryReadout / MemoryReadoutResult
  gate / confidence / consensus / abstain / labels / margin_bias

core/arch/memory_registers.py
  RegisterSlot / MemoryRegisterBank
  load / sync / write / read / query / tick / visible_slots

core/arch/self_observation.py
  Components / observed_components / Binding
  RegisterObservation / RecentObservations

core/arch/memory_runtime.py
  OperationCandidate / OperationOutcome / MemoryRuntime
  tick / observe / read / write / sync / execute / remember / retrieve

core/arch/register_policy.py
  RegisterPolicy / RegisterDecision / SelfObservedOperationPolicy / ObservedDecision

core/arch/reference_memory.py
  ReferenceTreeMemory / FailureDrivenPointerRules / ReferenceRuleController
  PointerRule / RuleObservation / resolve_rule

core/arch/fuzzy_pointer.py
  FuzzyPointerConfig / FuzzyReferenceController
  Region / PointerCandidate / ScoredCandidate / FuzzyPrediction

core/arch/rationality.py
  ContextProfile / StructuredScore / ExperienceScore
  ExperienceEntry / ExperienceTable / RationalityScorer

core/arch/register_feedback.py
  evidence_key / support_index / prediction_support
  operation_predictions / ResidualStats / ReadGain
  DelayedCredit / RegisterFeedback

core/arch/decision_registers.py
  RegisterConfig / RegisterStep / DecisionRegisters
  RegisterSession / reinterpret / review / decide

core/arch/transition_memory.py
  RecallConfig / TransitionMemory
  _settle / _recall / _read_registers / advance

core/arch/value_concepts.py
  select_value_concepts / select_observed_columns
  _grow_value_roots

core/arch/symbol_world.py
  SymbolWorldModel.context_stream
  SymbolContext.observe

core/arch/loop.py
  System.collect_round / encode_transitions / fit / evaluate

core/arch/factory.py
  build_reference_q_system(..., registers=RegisterConfig(...))

core/arch/reference.py
  FittedQ._reward / bellman_residual
```

## 12. 验证状态

```text
基线：d6c430a
全量测试：1634 tests OK (1 skipped)
```

默认路径：

```text
registers = None
register_control = False
memory_readout 不自动接入默认决策
外部动作空间不变
```

---

## 13. 一句话总结

> **当前代码已经把“经历记忆、固定工作集、只读自观测、受限内部操作、真实反馈延迟信用、事实/重建隔离、价值概念递归”这些零件搭出来了，但仍是几条分开的 opt-in 实验路径。最终目标是让内部操作成为与外部动作并列、可观测、可预测、可评估、可调节的一等决策对象，而不是靠会污染过程的人类式内省。**

---

## 14. 2026-12-16 后续：统一运行时与自观测闭环（第一步，仍 opt-in）

本次在不改默认路径的前提下补了两块基础：

```text
core/arch/memory_runtime.py
  OperationCandidate / OperationOutcome / MemoryRuntime
  tick / observe / read / write / sync / execute / available_candidates

core/arch/register_policy.py
  SelfObservedOperationPolicy / ObservedDecision
```

### 已统一

- `RegisterSession`、`RecentObservations`、`TransitionMemory` 共用 `MemoryRuntime` 管理有界寄存器银行和只读 `RegisterObservation` 快照。
- `RegisterStep.operation_trace` 记录规范化的内部操作候选（read / write / merge / second read 等），操作成本之和与既有 `operations` 计数一致。
- `TransitionMemory` 的加载、保留、前进、绕过都通过统一运行时执行并产生 `OperationOutcome`。
- `SelfObservedOperationPolicy` 直接消费 `RegisterObservation.project(axes)`、绑定关系与候选操作结构；它没有定义手工价值特征，只接收宿主提供的自监督预测增益（当前是下一符号对数似然相对 baseline 的改善），并按 RLS bandit 更新。

### 当前边界

- `RecallConfig.self_observed_control=True` 是显式 opt-in，默认 `False`；要求 `register_control=True`，不使用 `operation_concepts`。
- FittedQ 的 `DecisionRegisters` 路径新增 `RegisterConfig(self_observed_control=True)` opt-in：由 `MemoryRuntime.available` 语义一致生成候选操作，`SelfObservedOperationPolicy` 直接读取 `RegisterObservation` 与槽位关系特征；目标只来自辅助的下一观测预测头（岭回归预测真实后继状态向量），不使用任务奖励或手工价值。读取增益按 MSE 改善结算，写入收益在后续被读取时沿来源步骤延迟回传。该路径与旧 `second/feedback/reinterpret` 组合互斥，默认仍关闭。
- `MemoryRuntime` 新增可选 `MemoryGraph` 持久存储挂载：`retrieve` 将持久记录装入工作集，`remember` 写入持久存储并可选缓存；两者返回统一的 `OperationOutcome`，操作候选使用 `scope="store"`。`MemoryRegisterBank.load` 同步支持 `exclude` 过滤。现有三条运行路径默认仍未挂载持久存储，`System` 也尚未默认接入 `MemoryGraph`。
- 默认外部动作空间、默认寄存器/召回开关保持不变。

验证：当时全量 `1654 tests OK (1 skipped)`；新增运行时、持久存储桥接、规范化操作轨迹、自观测策略和自监督预测目标单测。

---

## 15. 2026-12-16 后续：失败驱动联想与压缩树指针规则接入（仍 opt-in）

本节的逻辑已经接入核心，不再只存在于探针脚本中：

```text
core/arch/reference_memory.py
  ReferenceTreeMemory
    MemoryRuntime + MemoryGraph 压缩树存储
    单槽 focus（通过 OperationCandidate load / scope="store"）
    有界命名 handle 表（OperationCandidate keep）
    递归展开当前 focus 节点子树中的原始内容

  PointerRule(query_offset, memory_offset)
  resolve_rule(context, records, rule)

  FailureDrivenPointerRules
    仅在预测失败时观察真实结果
    在 focus 子树内容中寻找真实结果
    用查询上下文 anchor 对齐并派生相对指针规则
    有界规则表；规则冲突/歧义时弃权

  ReferenceRuleController
    remember_leaf / group / keep / focus
    select / predict / observe_failure / observe_result
  RuleObservation
    mode / proposed / settled / updated / reason
```

`MemoryGraph.attach` 用于把已存在的活动节点挂到摘要节点下，支持压缩树建链、重挂父节点，并拒绝环路和失效节点。命名 handle 只是工作区中的节点身份引用；focus 槽被覆盖不会销毁树节点，`begin_episode` 清空工作集和命名表但保留持久树。

### 失败驱动闭环

```text
预测值 != 真实观测
  -> 若错误预测来自某条派生规则，先撤销该规则
  -> 用真实结果在 focus 子树内搜索
  -> 从最近查询上下文取 anchor token
  -> 在子树内容中找同一 anchor 与真实结果的位置关系
  -> 派生 (query_offset, memory_offset) 相对指针规则
  -> 后续预测用当前上下文 anchor 沿 focus 子树解引用
```

规则不保存实体/值查表项，也不把 token id、节点 id 或槽位 id 当作距离特征；它只保存相对偏移。预测正确时 `observe_result` 不改变规则表，学习信号只有下一内容预测是否与真实结果一致。

### 接入后的探针结果

`probes/failure_tree_probe.py` 已改为直接调用 `ReferenceRuleController`，在 seed 7/17/27、每 seed 90 条 novel 配对上的结果与接入前一致：

```text
baseline novel accuracy: 0.000
flat 8-token window control: 0.000
compressed-tree failure rules: 0.989
after rule derived: 1.000
failures per seed: 1
derived rule: (-3, 2)
visited leaves: leaf=1, group=2, root=4
post-rule accuracy by focus level: leaf=1.000, group=1.000, root=1.000
```

### 当前边界

- `ReferenceRuleController` 目前是 opt-in 组件，未接入 `System` 默认路径，也未替换现有三条记忆路径。
- 本节对应 `ae60767` 的单跳路径。后续工作区已通过 `path_search` 提供[条件与多跳指针](memory-tree-pointer-design.md#6-已实现的多跳指针实验)，仍须显式指定可见子树。
- 探针中的树摘要节点是结构摘要（子节点索引），内容展开到叶子原文；语义摘要与内容压缩本身尚未和该规则机制合并训练。
- 规则冲突、anchor 歧义和候选越界都会弃权；错误规则在下一次预测失败时撤销并重新派生。
- 本节实验只覆盖合成探针和单元测试。后续[真实文本补全复核](pointer-real-text.md)另列单跳和多跳结果。

验证：当前工作树全量 `1677 tests OK (1 skipped)`；其中 3 个旧 legacy 测试模块需要把 `core/legacy` 与 `core/legacy/modules` 加入 `PYTHONPATH` 才能导入（单独运行 13 项全部通过）。新增 `tests/test_reference_memory.py` 与失败驱动探针单测覆盖压缩树挂接、focus/命名 handle、规则派生/撤销/歧义弃权、运行时操作桥接及接入后的探针路径。

