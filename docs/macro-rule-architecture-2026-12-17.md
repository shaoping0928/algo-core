# 宏规则与规则记忆架构方案

2026-12-17 · 目标设计文档。本文区分当前实现与目标设计；当前默认路径不启用本文中的新层。

## 1. 背景

当前系统已经有几块规则相关能力：

```text
core/arch/rules.py
  Rule / RuleBank.compose / RuleBank.split / RuleExecutor
  状态-动作级层级复合规则、requirement 向低层投影、嵌套执行

core/arch/reference_memory.py + pointer_search.py
  PointerRule / PointerPath / PointerSearch
  单跳和多跳相对指针、失败驱动规则、证据验证

core/arch/fuzzy_pointer.py + rationality.py
  Region / PointerCandidate / ContextProfile
  RationalityScorer / ExperienceTable
  粗范围检索、候选合理性评分、经验表

core/arch/stage_bridge.py
  StageMacroEdge
  阶段级宏转移

core/arch/rule_features.py + concepts.py + feature_relay.py
  特征表达式、概念 DAG、中继组合
```

这些组件分别解决了局部问题，但还没有形成统一的规则学习闭环：

- 状态/动作宏规则没有和记忆树、特征画像、模糊检索打通；
- 指针规则主要是路径和证据，不是可参数化、可复用、可组合的宏规则；
- 模糊层能召回候选和积累经验，但没有“规则方案”这一级对象；
- 规则结构本身没有成为可被特征/记忆检索、验证、特化和淘汰的对象。

因此真正的瓶颈是：**规则表达力（指针/绑定）、规则提议能力（启发式构造）和规则结构积累（宏规则）没有统一。**

## 2. 目标

让系统能够：

1. 以参数化和层级的方式表达规则；
2. 在预测失败或目标需求出现时，提出有意义的组合规则候选；
3. 通过特征和记忆语境召回过去已经组合好的宏规则；
4. 在当前上下文中重新绑定槽位、展开子步骤并验证；
5. 用后续自监督预测结果更新宏规则整体、适用语境和子规则信用；
6. 对宏规则进行特化、泛化、拆分、组合和淘汰；
7. 默认路径保持不变，所有能力通过显式配置启用。

非目标：

- 不引入任务名、人工语义字段、固定菜单或人类效用标签；
- 不把记忆内容或规则定义直接塞进状态向量 `φ`；
- 不使用任务奖励来训练规则，只用下一内容/下一观测预测误差；
- 不让宏规则跳过验证或绕过候选仲裁；
- 不把现有 `RuleBank` / `PointerSearch` / `FuzzyReferenceController` 直接改坏。

## 3. 设计原则

```text
表达：规则可以指代（slot/reference）、可以组合（children/steps）
提议：由失败、需求、相似特征、相似记忆和过去规则经验提出候选
仲裁：宏规则与原子规则、模糊候选、baseline 公平竞争
验证：预测前冻结，真实结果到达后才给信用
信用：宏规则整体、适用画像、子步骤分开统计，同一事实不重复计分
结构：稳定规则 ID/版本，子规则引用版本化，来源可追溯
预算：展开深度、节点数、内容长度、候选数和规则库容量均有界
默认：opt-in，关闭时现有行为逐位不变
```

## 4. 总体架构

```mermaid
flowchart TB
    E["真实经历 / 观测 / 预测失败"] --> M["压缩记忆树 + MemoryRuntime"]
    E --> F["特征 / ContextProfile / 概念"]
    M --> R["粗区域检索与候选生成"]
    F --> R
    R --> RP["RuleLibrary 召回 / 适用画像匹配"]
    LIB["RuleLibrary: MacroRule + 原子规则 + 版本/证据"] --> RP
    E --> P["规则提议器 MacroRuleProposer"]
    LIB --> P
    F --> P
    RP --> C["候选宏规则 / 原子规则 / 模糊候选"]
    P --> C
    C --> B["绑定槽位 + 条件检查 + 预算内展开"]
    B --> A["统一仲裁：相对 baseline 的预期收益与冲突"]
    A --> PR["Frozen MacroRulePrediction"]
    PR --> O["真实结果到达"]
    O --> V["验证器 / 信用分配"]
    V --> LIB
    V --> M
    V --> P
    M --> N["新案例与语境写入记忆树"]
```

分层职责：

| 层 | 负责 | 不负责 |
|---|---|---|
| 记忆层 | 保存案例、内容、章节/子树、来源、版本、可展开细节 | 不保存规则执行逻辑 |
| 特征/画像层 | 把当前输入、记忆节点、规则适用语境变成通用 `ContextProfile` | 不决定规则结构 |
| 原子规则层 | 条件、指针、模糊候选、单步效果 | 不负责跨多步复用 |
| 宏规则层 | 组合子规则、槽位参数、依赖顺序、requirements、适用画像 | 不绕过验证和仲裁 |
| 提议层 | 从失败/目标/相似语境提出候选宏规则 | 不直接产生最终预测 |
| 仲裁/执行层 | 绑定、展开、竞争、回退、审计 | 不污染外部环境或直接写 `φ` |
| 验证/信用层 | 只根据后续真实预测误差更新证据和结构 | 不把任务奖励当规则目标 |

## 5. 核心对象

### 5.1 `RuleSlot` 与 `Binding`

宏规则不保存具体实体、值或节点 ID，而保存参数槽：

```text
RuleSlot
  name: 槽位名称（规则内部含义）
  kind: 通用类型描述，例如 node_handle / content / feature / region
  required: 是否必需

Binding
  slot -> 当前查询/记忆/特征中的具体值或稳定句柄
  provenance: 来源节点/区域/步
```

绑定只在一次查询内有效；宏规则的持久内容不包含具体绑定。

### 5.2 `AtomicRule` / `PointerStep`

统一包装现有规则原语：

| 原语 | 当前实现 | 在宏规则中的角色 |
|---|---|---|
| 状态-动作规则 | `Rule` | 单步 effect/action |
| 精确指针 | `PointerRule` / `PointerPath` | 相对内容读取 |
| 模糊检索 | `Region` / `PointerCandidate` / `RationalityScorer` | 近似内容/区域候选 |
| 特征表达式 | `ConceptGraph` / `Relay` | 参数变换或条件计算 |

统一接口的目标形态：

```text
apply(snapshot, bindings, budget)
  -> ProposedEffect / RetrievedCandidate / Requirement
```

### 5.3 `MacroRule`

```text
MacroRule
  id / version
  level
  status: candidate / active / shadow / retired
  condition:
    通用条件谓词 + 可选 ContextProfile 概貌
  slots: tuple[RuleSlot, ...]
  steps: tuple[RuleStep, ...]
    child_id / child_version
    input_bindings / output_bindings
    guards / alternatives
  requirement / effect
  profile: RuleProfile
  provenance: 来源案例、父规则版本、发现原因
  created_at / last_used
```

`steps` 建议是有向无环依赖图，第一版可以先限制为有序序列，后续再支持分支、并行和子宏嵌套。

### 5.4 `RuleProfile` 与 `RuleEvidence`

规则的结构和“何时用过它”分开保存：

```text
RuleProfile
  contexts: 多个成功/失败召回的 ContextProfile 摘要
  memory_regions: 相关树区域/层级/结构关系摘要
  feature_channels: 当时激活的通用特征通道概况
  version: 画像版本

RuleEvidence
  proposals: 被提出次数
  tries: 被实际执行/比较次数
  validated_hits / misses
  gain_sum / gain_square_sum
  applicability_failures: 绑定失败、前置条件失败
  execution_failures: 展开后预测错误
  conflicts
  recency / lifespan
```

关键：**`tries/proposals` 不等于 `validated_hits`**。使用次数只能作为轻量先验/探索信息，不能单独提高可信度；只有后续独立预测的误差改善才能增加验证信用。

### 5.5 `RuleLibrary`

持久规则库，负责：

- 稳定 ID 和版本管理；
- 原子规则、宏规则、子规则引用；
- 规则结构索引（按子规则、效果、需求、层级查找可组合对象）；
- 规则画像索引（用 `ContextProfile` + `RationalityScorer` / `ExperienceTable` 做模糊召回）；
- 容量限制、影子规则、淘汰、特化/泛化版本；
- 与记忆树来源案例的双向 provenance 引用。

规则定义可以保持独立于内容树，同时每个宏规则可以有一个轻量的“规则节点/规则画像”引用进入记忆树索引；具体案例内容仍由 `ReferenceTreeMemory` / `MemoryGraph` 保存。

## 6. 一次预测修正的闭环

### 阶段 A：提出或召回候选

三个来源并行产生候选：

1. **失败驱动**：真实结果到达后，用残差/真实结果显示的内容倒查记忆，利用已有指针/模糊候选/子规则片段提出新宏规则；
2. **目标驱动**：高层 `requirement` 或当前需求向下投影，查找能满足该 requirement 的已存在规则/宏规则，尝试按效果衔接；
3. **经验/相似召回**：当前特征 `ContextProfile` 和记忆粗区域与 `RuleLibrary` 中宏规则的 `RuleProfile` 匹配，召回过去在相似语境下有效的宏规则。

召回分数可以使用：

```text
规则结构相容性
+ 适用画像相似性
+ 记忆区域/关系相似性
+ 历史验证可靠性（按支持和不确定性收缩）
+ 与精确指针/模糊候选的一致性
- 冲突/版本不匹配/高风险绑定
```

所有召回只是候选，不是最终决策。

### 阶段 B：绑定与条件检查

对每个候选宏规则：

1. 将 `slots` 从当前查询、当前记忆快照、当前特征/区域绑定；
2. 检查硬条件与当前树版本/节点活跃状态；
3. 检查子规则版本存在且前置 requirement 能顺序满足；
4. 绑定不唯一、槽位缺失、版本失效或预算不足时，标记原因并弃权/降级为部分候选。

### 阶段 C：预算内展开

`MacroRuleExecutor` 将宏规则展开为原子操作：

```text
宏规则
  -> 绑定当前槽位
  -> 按 steps 执行子规则/指针/模糊查询
  -> 子规则产生中间绑定、要求或候选
  -> 汇总最终预测值、路径、绑定、使用过的规则版本
```

展开过程必须有：

- 最大深度、最大节点/内容访问量、最大候选数；
- 循环和重复记录/重复值检查；
- 子步骤失败回退策略；
- 完整的 provenance trace。

展开结果是一个**候选方案**，不是已确认事实。

### 阶段 D：统一仲裁

候选池包含：

```text
宏规则候选
原子规则候选
精确指针候选
模糊区域/元素候选
baseline 默认预测
```

统一比较：

- 预期预测收益与不确定性；
- 适用画像匹配；
- 历史验证支持；
- 冲突候选数量；
- 预算成本（作为内部操作成本，不是任务价值）。

没有足够证据、最高候选冲突或展开失败时，回退 baseline；若只是部分步骤无法解析，可作为部分提示或继续下钻。

### 阶段 E：冻结、验证和信用

预测前冻结：

```text
MacroRulePrediction
  value / plan
  rule_ids + versions
  bindings
  expanded_steps / trace
  applicability reason
  score / support
  fallback reason
```

真实后继到达后：

1. 计算相对 baseline 的预测误差改善；
2. 更新宏规则整体的验证证据；
3. 按实际使用的子规则/子指针及其依赖回传信用，同一事实同一子规则最多一次；
4. 更新适用画像：
   - 召回错误/条件不满足 -> 更新适用画像，不一定否定规则效果；
   - 绑定或执行错误 -> 更新宏规则效果和对应子规则；
   - 正确但不如 baseline -> 降低相对使用价值；
5. 发现当次不记验证信用；
6. 影子规则只参与无副作用验证，不增加真实操作信用；
7. 达到独立支持/净改善门槛后才晋升为 active；
8. 持续反例、过期版本或长期低收益触发特化、拆分、降级或淘汰。

## 7. 宏规则的构造与进化

第一版提议器建议只实现少量、可控的构造算子：

```text
chain       子规则 A 的 effect/输出绑定满足 B 的 requirement/输入
reuse       用已验证宏规则替换重复出现的相同子链
specialize  在失败语境上增加条件/guard
generalize  在多个语境成功后移除不必要限制（需后续验证）
split       按失败条件拆分宏规则（可复用 RuleBank.split）
substitute  替换子规则为其类似规则/新版本
merge       合并重复结构或等价宏规则
```

提议空间由：

```text
失败/需求数量
已有子规则库
Recalled macro profiles
预算
结构相似性
```

共同约束，避免组合爆炸。每个新提议先进入 `candidate` 状态，经过独立预测验证才晋升。

## 8. 与现有代码的映射

| 现有模块 | 改造方式 |
|---|---|
| `core/arch/rules.py` | 保留 `Rule`/`RuleBank`/`RuleExecutor`，作为状态-动作原子/宏执行后端；补充统一适配接口，不破坏旧用法 |
| `core/arch/reference_memory.py` | `PointerRule/PointerPath` 作为原子指针步骤；`ReferenceRuleController` 提供只读解析/验证适配 |
| `core/arch/pointer_search.py` | 多跳路径和证据验证作为指针提议/执行器之一 |
| `core/arch/rationality.py` | `ContextProfile`、`StructuredScore`、`ExperienceTable` 复用于规则适用画像和宏规则召回；保持通用无任务字段 |
| `core/arch/fuzzy_pointer.py` | `Region`/`PointerCandidate`/`FuzzyReferenceController` 作为模糊候选生成器；作为宏规则的一种原子步骤或候选来源 |
| `core/arch/memory_nodes.py` / `ReferenceTreeMemory` | 保存来源案例、节点版本、区域/子树句柄、规则节点画像；不把执行逻辑塞进记忆节点 |
| `core/arch/loop.py` / `factory.py` | 新增 opt-in 配置入口，默认不启用；评测冻结规则库与经验表 |
| `core/arch/stage_bridge.py` | `StageMacroEdge` 作为阶段专用宏规则适配源，先不强行统一 |
| `core/arch/stage_recall.py` | 已接入的模糊回退作为宏规则提议/候选来源；后续可让阶段因子评估读取宏规则候选 |

## 9. 不变量

- 宏规则不能保存具体案例的答案作为唯一执行方式；必须通过当前绑定重新实例化；
- 节点 ID、规则 ID、槽位 ID 只用于寻址/审计，不作为连续距离特征；
- 任何预测只能读取预测时刻的可见记忆快照和规则版本；
- 预测前冻结候选、绑定、版本和默认基线；
- 发现候选/规则的当次结果不能给该候选增加验证信用；
- 评测模式冻结规则库、经验表、节点统计；
- 规则库容量、宏深度、展开预算和候选数量全部有界；
- 默认路径、现有精确指针路径和外部动作空间保持不变；
- 记忆内容、规则内容不得直接写入状态向量 `φ`；只通过读取/预测结果影响状态转移。

## 10. 分阶段实施

### Phase 0：合成协议与指标

在现有 fuzzy pointer 探针基础上增加“宏规则结构进步”任务：

- 原子步骤单独可用，但完整目标需要 2–3 步子规则；
- 新任务含新符号/新绑定，要求复用规则结构；
- 加入条件变化、旧规则失效、冲突和基线正确样本；
- 不手工提供目标规则，只提供数据和自监督预测信号。

指标：

```text
预测误差/准确率相对 baseline
宏规则复用次数/平均深度/子步骤压缩率
首次有用宏规则所需样本数
跨新绑定/新符号迁移率
负迁移及恢复轮次
错误采用率、冲突弃权率、回退率
规则库容量、展开节点/内容成本
```

### Phase 1：`MacroRule` + `RuleLibrary` + 执行/验证

- 实现宏规则数据结构、槽位、版本、步骤和 provenance；
- 包装现有 `PointerRule`/`PointerPath`/`PointerCandidate` 作为原子步骤；
- 执行器支持绑定、条件检查、有限展开、回退；
- 验证器支持冻结预测、真实结果到达后的宏规则/子规则分层信用；
- 单元测试覆盖版本失效、绑定歧义、循环/预算、发现当次不计分。

### Phase 2：规则画像和召回

- 用 `ContextProfile` 记录宏规则适用语境；
- 将 `RationalityScorer` / `ExperienceTable` 扩展到规则级画像召回；
- 节点/区域经验键带图作用域，画像版本不跨版本回退；
- 召回结果与原子规则/模糊候选/baseline 统一仲裁。

### Phase 3：提议器与结构进化

- 实现有限构造算子：`chain`、`reuse`、`specialize`、`generalize`、`split`、`substitute`、`merge`；
- 失败驱动/需求驱动/相似召回三类提议并行；
- 新规则进入 candidate/shadow，独立验证后晋升；
- 支持反例、拆分、衰减、退休和历史版本保留。

### Phase 4：opt-in 接入

- 接入 `FuzzyReferenceController` / `StageRecall` / 符号流适配器；
- 默认关闭，文档标明当前能力与目标差异；
- 冻结评测与本地可复现探针。

## 11. 主要风险与待决策

1. **规则空间爆炸**：宏规则组合必须受预算、重复抑制、收益门槛约束，且保留原子/模糊候选竞争；
2. **自确认**：召回使用次数不能充当验证，必须使用后续独立预测误差；
3. **负迁移**：过去经验可能在新环境错误优先；需要支持条件特化、版本隔离、衰减和快速反例纠正；
4. **信用归因**：宏规则成功可能来自其中一个子规则，需要沿实际依赖分摊且同一事实不重复计数；
5. **绑定歧义**：相似语境不等于可唯一绑定；槽位绑定失败应降级/弃权而不是强行执行；
6. **多通道画像**：当前模糊层把多个描述通道聚合为单分数，宏规则层需要保留足够的通道级证据；
7. **持久化/版本**：宏规则版本、子规则版本、记忆节点版本和来源引用需一致，过期引用只能回退或拒绝；
8. **与旧规则栈关系**：`RuleBank` 状态-动作规则与指针/记忆规则是统一成一种对象，还是保持适配器边界，需要在 Phase 1 明确。

## 12. 最小可落地切片

建议第一步不要同时实现提议器和完整宏规则进化，而先做：

```text
Phase 0 探针
  + Phase 1 的 MacroRule / RuleLibrary / 执行验证最小内核
  + Phase 2 的规则画像召回
```

先验证：**一条由两个已知原子步骤组合成的宏规则，能否通过特征/记忆画像被召回、正确绑定、展开、在独立预测中优于 baseline，并且把信用正确传回两步子规则。**

这个切片通过后，再增加自动提议和结构特化/泛化。
