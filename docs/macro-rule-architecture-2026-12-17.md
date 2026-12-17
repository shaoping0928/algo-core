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

### 5.1 `RuleSlot` 与 `RuleBinding`

宏规则不保存具体实体、值或节点 ID，而保存参数槽：

```text
RuleSlot
  name: 槽位名称（规则内部含义）
  kind: 通用类型描述，例如 node_handle / content / feature / region
  required: 是否必需

RuleBinding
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

## 13. 当前实现状态（2026-12-17）

本文第 1–12 节为目标设计的一部分已经落地为最小垂直切片：

```text
core/arch/macro_rules.py
  RuleSlot / RuleBinding / StepResult / RuleStep
  AtomicRule / MacroRule
  RuleProfile / RuleEvidence / RuleLibrary
  MacroRuleExecutor / MacroRuleController
  RuleMatch / RuleExecution / MacroRulePrediction / MacroObservation
  MacroRuleProposer / rule_interface

probes/macro_rule_probe.py
probes/macro_proposal_probe.py
probes/macro_quality_probe.py
probes/macro_structured_text_probe.py
probes/macro_structured_text_stress.py
tests/test_macro_rules.py
tests/test_macro_rule_probe.py
tests/test_macro_proposer.py
tests/test_macro_proposal_probe.py
tests/test_macro_quality_probe.py
tests/test_macro_structured_text_probe.py
tests/test_macro_structured_text_stress.py
```

当前已实现：

- 参数化槽位与输入/输出绑定，原子/宏规则统一接口与输入/输出类型；
- 原子规则与嵌套宏规则的有限深度执行、循环检测、条件检查和失败原因记录；
- 规则库的稳定版本、结构引用、有界容量、候选/活跃/退休状态，以及等价规则合并；
- 基于 `ContextProfile` 的规则适用画像召回；
- 结构化相似度 + 规则历史验证证据的候选评分；
- `predict(..., learn=True)` 冻结候选、`settle(actual)` 后更新宏规则整体证据；
- 只沿被选中宏规则的实际子步骤传播子规则信用，影子候选不更新子规则信用；
- 候选规则达到独立验证门槛后晋升为 active；
- 步骤置信度传播与可选的宏规则最低置信度门控；同分时包含子规则的父规则优先，其余冲突弃权；
- 稳定结构签名去重、提议预算和最大步骤数限制；
- `MacroRuleProposer` 的结构提议算子：
  - `chain`：按名称/类型唯一匹配输出与输入，也可显式 `connect`，自动生成参数化步骤；
  - `reuse`：从已有宏规则提取连续子链并继承适用画像；
  - `specialize`：在已有规则上追加条件并生成新候选版本；
  - `generalize`：移除条件生成新候选版本，若已有等价活跃规则则直接复用；
  - `split`：按谓词拆分为 true/false 两个候选分支；
  - `substitute`：替换单个子步骤为兼容规则并重映射绑定；
  - `merge` / `merge_duplicates`：合并等价规则证据与画像并退休重复项；
- 切换版本的名字空间、图/规则身份作用域和冻结评测。

探针结果：

- `probes/macro_rule_probe.py`（8 个查询键、4 次在线验证、16 次冻结查询）：两条原子模糊查询步骤组成宏规则，前两次在线结算后由 `candidate` 晋升为 `active`；宏规则冻结准确率 16/16 = 1.0，单步原子查询 0/8（只给出中间值），baseline 0.0；宏规则与两个子步骤各自的 evidence 均记录 2/4 次独立命中。
- `probes/macro_proposal_probe.py`：同样的两步模糊查询但宏规则不再手写，由 `MacroRuleProposer.chain` 根据 `ref -> ref` 接口自动连接并提议；提议初始为 `candidate`，两次独立在线结算后晋升 `active`；冻结准确率 16/16 = 1.0，单步原子查询 0/8，baseline 0.0。提议器只产生 1 条规则，未复制任何验证证据。

质量验证与评估（`probes/macro_quality_probe.py`）：

| 项目 | 结果 |
|---|---|
| 自监督不变量 | 预测前证据不变；`settle` 同时给宏规则与两个子步骤记独立命中；候选经 2 次独立验证晋升 active；冻结预测重复 5 次不修改证据/状态/画像 |
| 画像门控消融 | 匹配画像冻结准确率 16/16 = 1.0；正交不匹配画像 0/16 = 0.0（回退 baseline），说明召回画像确实控制规则适用 |
| 多规模确定性扫掠 | `(count, train, tests)` = `(4,2,8)/(6,3,12)/(8,4,16)/(12,4,20)`：均只提议 1 条规则、晋升 active、冻结准确率 1.0、单步 0；重复运行结果逐字段一致 |
| 负迁移与恢复 | 共享画像的旧规则在新语境冻结前准确率 0.0（旧语境保持 1.0）；在线第 1 个 episode 仍被旧规则抢占，第 2 个 episode 起新规则被选择并晋升 active；适应后两个语境冻结准确率均 1.0，旧规则仍保持 active |
| 容量约束 | 规则库容量按“规则版本条目”计数，达到 `max_rules` 后新增版本会被拒绝 |

构造结构化文本验证（`probes/macro_structured_text_probe.py`）：

复用 `probes/text_scenario_suite.py` 的确定性场景生成器，在 8 种表面格式（KV 记录、JSON 配置、日志、过程英语、对话、SQL、中文记录、公式轨迹）中构造记录文本并存入记忆树。原子规则 `lookup_link` 与 `lookup_target` 从记忆文本中扫描字段；只有先取链接记录再取目标字段才能回答两跳查询，`MacroRuleProposer.chain` 根据类型接口自动提议该两步宏规则。

| 指标 | 结果 |
|---|---|
| 在线验证 | 3 个种子，每个在 4 种训练格式上各用 2 条记录；首条在线预测即可选，候选 2 次独立结算后晋升 active |
| 冻结留出 | 3 种子 × 8 格式 × 2 条留出记录 = **48/48 = 1.0**，每种格式 6/6 |
| 未见格式迁移 | 训练只用 KV/JSON/日志/对话；冻结测试包含未参与训练的 procedural_en、SQL、中文记录、公式轨迹，均 1.0 |
| 单步与基线 | 只取链接 `lookup_link` 0/48；直接取目标字段 `lookup_target` 0/48；baseline 0.0 |
| 冻结约束 | 冻结评测前后规则/子步骤证据计数不变；宏规则与两个原子步骤各记录 8 次独立命中 |

同时修复公共导出冲突：宏规则的绑定对象更名为 `RuleBinding`，保留 `core.arch.Binding` 原有的 `self_observation` 语义，并增加了导出回归测试。

结构化文本压力与失败模式验证（`probes/macro_structured_text_stress.py`）：

| 项目 | 结果 |
|---|---|
| 强基线与信用消融 | 宏规则冻结准确率 1.0，与手写固定两步管线 1.0 相同；单步取链接 0.0、直接取目标 0.0；把第一步替换为读取缺失字段的原子规则后 4/4 以 `field_not_found` 失败、错误采用 0；训练后宏规则与两个子步骤证据均为 2 tries / 2 hits；冻结评测证据不变 |
| 异常字段审计 | 合法记录（含同值重复字段）3/3 正确；缺字段、重复字段取值冲突、链接记录缺目标字段、未知记录均回退 `fallback` 且宏规则失败原因分别为 `field_not_found` / `ambiguous_field` / `field_not_found` / `unknown_record`；错误采用 0，记入 4 次执行失败 |
| 字段标签进化 | `specialize` 加两次 `substitute` 生成候选版本链（共 4 次提议）；旧版本 1/2 留在 `candidate` 且各记录 2 次执行失败，最终版本 3 经 2 次独立验证晋升 `active`；冻结标准格式 4/4、替代字段格式 4/4；带错误 variant 条件时回退 |
| 噪声检索审计 | 控制器 `min_confidence=0.2` 时：噪声 0 / 0.25 准确率 1.0；0.4 / 0.45 / 0.55 / 0.6 均 4/4 弃权（`low_evidence`）；0.5 平局 4/4 弃权（`conflict`）；0.75 / 1.0 仍 4/4 跟随错误线索给出错误答案 |

置信度与嵌套仲裁优化（2026-12-17 后续）：

- `StepResult` 增加可选 `confidence ∈ [0,1]`，默认 1.0；`MacroStepTrace`、`MacroRuleResult` 按步骤取最小值传播，`MacroRulePrediction` 暴露最终置信度。
- `MacroRuleController` 增加可选 `min_confidence`，默认 0 保持原有行为；启用后低于阈值的候选不参与选择，全部不足时回退 baseline 并返回 `low_evidence`。
- 结构化文本探针的 `LookupField` 从 `FuzzyReferenceController.forecast` 计算 top-1 与 top-2 结构化分差作为步骤置信度，检索冲突直接返回 `conflict` 失败原因。
- 当同一排名的多个成功候选输出不同、但其中一个候选实际展开并包含了其余候选时，控制器选择包含它们的父规则；只对互不包含的同分冲突继续弃权。这修复了嵌套宏子规则与父规则同分冲突的问题。
- `RuleProfile.add` 对相同 `ContextProfile` 去重并刷新到最近位置，避免重复使用经验把容量耗尽。
- 噪声审计仍存在的边界：当线索本身高度且稳定地偏向错误记录时，单凭检索置信度无法识别，需依赖后续独立验证或额外一致性证据。
- 证据与失败驱动提议加固：`RuleEvidence` 增加 `zero_gain` 并在均值分母计入零增益；`failure_penalty` 将失败/冲突纳入评分可靠性；影子规则不计真实信用；冲突只记录最高并列组；`merge_into` 使用合并后的统计晋升；`chain` 校验显式连接 kind 并保留可选槽；`split` 失败时回滚已登记分支；`settle` 记录 `RuleFailure`（含失败 step），`MacroRuleProposer.propose_from_failures` 可基于失败 step 从候选替换规则生成修复提案。

- 失败驱动/需求驱动的提议触发与记忆树 provenance 的完整双向挂接（目前算子已可手动/由调用方触发）；
- 基于持续反例/衰减的自动退休调度，以及失败语境上的自动特化/拆分决策；
- 跨任务宏规则库持久化、完整多通道画像以及真实任务接入；
- 宏规则候选与外部原子/模糊/baseline 的统一仲裁器（当前仍由 `MacroRuleController` 在宏规则集合内仲裁）。

以上仍按 opt-in 原则留在后续阶段，不改变默认路径。
