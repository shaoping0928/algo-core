# 系统现状分析与双向特征搜索改造方案

日期：2026-12-05

## 1. 目标与判断

本方案将系统的需求机制落到当前代码结构中：从当前激活特征向前搜索可达结果，同时从高价值终点特征反向分解组成条件并搜索可行前驱；两侧在共享的特征和阶段表示上会合，形成下层可执行的暂时需求。静态特征组合、跨时状态转移、决策估值和实际结果反馈属于一条闭环，但保留为不同类型的数据和职责。

当前仓库已有节点关系、规则、分层状态、记忆树、规划器和误差学习等基础组件。主要缺口是这些组件没有共用一个可双向检索的特征转移表示，也没有同一条运行轨迹把目标分解、候选排序、提交动作和远期反馈连起来。

已有的 StageGuidance 以指定状态目标的距离变化调整帧级规则得分。它证明上层需求可以改变底层动作，但目标由外部给定，尚未从终点特征推导组成特征，也没有构造反向前驱图。CueGate waypoint 结果属于该简化接口的证据，不能代表双向特征搜索已实现。

## 2. 当前数据流与组件职责

### 2.1 输入到状态与特征

参考架构的主循环由 System 组织采集、编码、模型拟合和规划。当前参考工厂使用 IdentityEncoder，缺省为 NullMemory，世界模型和价值模型按配置选择；节点特征映射、RBF、槽增长、局部误差学习和多步规划属于显式选择的能力。参见 [factory.py](../core/arch/factory.py) 与 [loop.py](../core/arch/loop.py)。

NodeBank / SlotNodeBank 提供节点、局部区域、固定槽和节点间关系。NodeFeatureMap 把原始节点坐标、局部区域响应、出边统计量和可选 RBF 编成固定宽度向量，供现有 FittedQ 使用。它是状态的数值读出，不是可查询的组合特征库。参见 [node_features.py](../core/arch/node_features.py)。

EdgeBank 已区分 association、transition、action、derivation 和 membership。association 表示共现，action / transition 表示有向关系。但当前记录粒度主要是一对节点，支持度和均值 delta 等信息；它没有表达“多个源特征共同组成目标特征”的带条件超边，也没有面向目标反向展开的前驱索引。参见 [edges.py](../core/arch/edges.py)。

旧节点运行时另有派生组件、特征归纳、记忆和 valence / action edge 学习。这些路径与 architecture System 的 State、EdgeBank、RuleBank 各有生命周期，当前没有统一查询接口。派生算子可以生成特征节点，但特征组成、时间转移和价值关系需要进一步明确类型，不能把所有连接都解释成同一种因果边。参见 [node_components.py](../core/legacy/memory/node_components.py) 与 [node_learning.py](../core/legacy/memory/node_learning.py)。

### 2.2 历史压缩与阶段

仓库中有多个历史表示：prompt stage tree 面向文本上下文检索，HierarchicalStageTree / PredictiveStageTree 用于阶段和出口统计，OnlineCompressionTree 用固定跨度观测均值构建合并树，architecture Phase B 则用多跨度状态与 HMM belief 估计宏状态。这些表示服务于不同入口，尚未成为同一套可由目标查询、能返回组成特征及前驱路径的记忆结构。OnlineCompressionTree 当前对外摘要集中于全局均值、最近叶及最近父摘要。参见 [compression_tree.py](../core/legacy/stage/compression_tree.py)、[online_compression_tree.py](../core/legacy/stage/online_compression_tree.py) 与 [stage_online.py](../core/legacy/modules/stage_online.py)。

### 2.3 转移、规划和估值

RuleBank / RuleSelector / RuleExecutor 已支持条件、效果、可靠度、代价、层级、composite children 和从父层到子层的 TransitionRequest。当前 Rule 仍以扁平 State 为效果空间，level 是规则层级标签。Phase B 文档已记录宏规则仍有从宏状态到持久状态转移建模不完整的问题。参见 [rules.py](../core/arch/rules.py)、[rule_planner.py](../core/arch/rule_planner.py) 与 [离散转移设计](discrete-rule-transition.md)。

现有 Q 与 world lookahead 由数值模型预测状态或回报。局部阶段提示和 StageGuidance 能影响束保留或单步分数，但还没有统一的“从目标反向找前置特征，再和当前正向可达路径相交”的搜索算法。

### 2.4 反馈与信用

System 真实采集时会保存 state、action、next state、Signal、history 和 prediction_error。FittedQ 用 dopamine / pain 等实际信号构造 Bellman 目标。可选 LocalTransitionLearner 根据真实下一状态误差修正资格迹中的节点到目标边。RuleLearner 依据真实单步转移更新规则可靠度与效果。它们覆盖单步动力学误差和累计动作价值。

尚缺统一的远期目标 trace：无法逐条读取目标组合展开到了哪些前驱特征、前后向搜索在哪些节点会合、哪些候选分数因该需求改变、最终提交了哪些动作、终点结果如何更新这些目标与转移边。现有局部误差的资格迹不能自动充当这条长期目标信用路径。参见 [loop.py](../core/arch/loop.py)、[local_error.py](../core/arch/local_error.py) 与 [rules.py](../core/arch/rules.py) 中 RuleLearner。

## 3. 目标架构

### 3.1 三种图关系

统一查询层使用同一组稳定 FeatureId，但区分三类语义：

1. 激活与派生：观测、节点值、差分、积分、区域响应等如何产生当前 feature activation。这些是特征提取过程。
2. 静态组成：多个同一状态或同一阶段内的特征是否共同构成更高阶特征。这应以 hyperedge / conjunction 表示，并保留 AND / OR 语义、条件、支持度和置信度。
3. 时序转移：一组源特征在动作、规则或自然转变后，以什么概率转成一组目标特征。保留持续时间、层级、上下文、代价、反馈和支持度。

对一个高阶目标的组成关系，不应与到达该目标的因果转移混成一条边。共现本身只能提议组合候选，组合候选是否能预测目标或目标反馈需要独立留出检验。

### 3.2 双向搜索

对当前特征分布 C 和目标特征约束 G：

- 正向展开器从 C 按条件化时序转移逐层传播激活概率，产生 reachable frontier。
- 反向展开器先按静态组成关系展开 G 的必要条件，再沿时序转移的反向索引计算可行 predecessor frontier。
- 会合器在相同 FeatureId、兼容上下文、时间层级和剩余期限内连接两侧路径。
- 评分器综合目标命中概率、路径代价、原生风险和估计不确定性，为候选路径估值。
- 低层需求是目标前沿或可达的组成特征集合、置信度与有效期限。它不要求每个高层目标都映射成一个具体数值坐标。

反向索引记录观察到的前驱，不对不可逆动力学做代数求逆。多个前驱均保留为候选，按条件和支持度校准。未知前驱保持未知质量，并触发低置信、扩大查询或 abstain。

一个统一的搜索结果至少包含：

    SearchResult:
      goal_features
      expanded_compositions
      forward_frontier
      backward_frontier
      meetings
      path_candidates
      reach_probability
      expected_cost
      risk
      uncertainty
      provenance

每个候选动作先由既有短程模型提供真实动作空间内的后继预测，再查询这些后继进入哪些会合路径。这样将阶段需求加到候选效用上，不改变环境动作定义，也不依赖任务名称。

### 3.3 价值及需求

目标特征的价值来自实际任务反馈及长期达成结果。组成特征的价值来自它们对目标预测和可达性的条件贡献。候选动作的短程价值则包含：

    candidate_value =
      local_value
      + calibrated_goal_value * expected_progress_to_supported_frontier
      - incremental_cost
      - calibrated_risk
      - uncertainty_cost

expected_progress 由候选预测后继相对当前状态到前后向会合路径的效用差计算。它不等于到任意 waypoint 的几何距离。若两候选都会改善一个前置特征，系统还须考虑该前置特征在当前情景下是否确实提高终点概率。

需求是暂时的。达到特征、超出期限、预测被真实观测推翻、或上层目标重估时，需求应完成、续期、替换或取消。多个目标的冲突通过共享效用和风险约束裁决，而非堆叠若干未经校准的加分项。

### 3.4 真实路径信用

决策时记录有界的 GoalTrace：

    goal and its value estimate
    composition edges and predecessor paths used
    forward/backward meeting points
    candidate scores before and after goal guidance
    committed action/rule and predicted feature transition
    observed feature transition and native feedback

结算时分两条监督：

- 转移误差更新被观测到的 feature transition 和其效果不确定度。
- 终点/原生回报的惊喜更新 goal value、被使用的 composition、meeting path 与已提交决策的有限资格迹。
- 未提交候选与纯想象分支不获得正负训练标签。外部中止和右删失记录为未知结果。
- 正负更新依校准误差进行有界缩放，保留路径归属，避免将单个终局反馈扩散到无关历史。

## 4. 代码映射与迁移边界

| 现有组件 | 改造中的定位 | 迁移要求 |
|---|---|---|
| NodeBank、SlotNodeBank、NodeRegions | 原生状态因子与局部条件 | 保留原始坐标和区域激活，为 FeatureId 建立稳定映射 |
| NodeFeatureMap、RBF、FittedQ | 连续状态读出与局部价值基线 | 继续作对照和后退路径，不将数值拼接误称为符号组合图 |
| EdgeBank | 二元 association / transition 初始资料 | 增加 typed conditional hyperedge 和前驱索引构建器；旧边转换需显式类型映射 |
| node_components、node_features、static transition | 静态与时间特征候选来源 | 将 derivation、conjunction、temporal transition 分开导出；先以影子索引比较 |
| HierarchicalStageTree、OnlineCompressionTree、HMM belief | 多尺度状态与阶段候选来源 | 输出可溯源的层级 feature activation；不要求首轮合并全部历史存储 |
| RuleBank、RuleSelector、RuleExecutor | 规则效果与当前离散执行基线 | 以目标前沿条件化规则选择；规则证据并入 SearchTrace |
| StageGuidance | 几何指定目标的窄原型 | 仅保留作基线，逐步由目标 feature frontier 查询替代 |
| LocalTransitionLearner、FittedQ、Signal | 单步预测和原生回报信号 | 分别更新时序效果与 goal utility，避免把状态误差当任务结果 |
| System | 主运行循环 | 在 opt-in 路径维护 feature state、前后向搜索、GoalTrace 和 commit 后更新 |

旧运行路径不应被一次迁移重写。双向搜索先以只读 observer 附着于一个明确的环境适配器和同一候选动作池；其结果未过覆盖、校准和配对实际效用门之前，不进入默认策略。

## 5. 分阶段实施

### 阶段 0：冻结接口和可追溯基线

- 定义稳定 FeatureId、scope、activation 与来源追踪。
- 为 association、composition、derivation、temporal transition 建立不同的数据契约。
- 明确真实提交、想象分支、episode reset、终止、pain、dopamine 和 censor 事件边界。
- 固定一个现有环境适配器、候选动作、随机种子和路径日志；记录已有 planner 的动作与估值。

验收：序列化可复放同一特征状态和同一搜索结果；影子运行不修改既有 bank 或策略结果。

### 阶段 1：只读特征图与双向会合

- 从真实 transition 生成受支持的时序边，从同一时点共现生成待验证的组合候选。
- 建立前驱及后继索引。
- 对同一组留出起点和目标，运行 forward-only、backward-only、bidirectional 与打乱边负对照。
- 记录会合覆盖率、目标校准、路径支持度、未匹配原因、搜索节点数与延迟。

验收：双向会合依赖正确训练边；打乱边会削弱命中或置信；未知关系不会变成高置信可达路径。此阶段不允许改动作。

### 阶段 2：静态组合质量

- 组合候选按支持度、条件稳定性及独立预测增量筛选。
- 对 conjunction 执行 leave-one-feature-out 诊断，确认每个成员的作用及条件依赖。
- 比较只用节点、只用二元边、加入组合超边三种同预算图。

验收：组合结构在独立轨迹上改善目标预测或缩短可信搜索路径；不能仅凭命名可解释性入库。

### 阶段 3：需求影响候选估值

- 固定世界模型与底层候选动作集合。
- 先离线回放候选后的真实特征或可信后继分布，计算目标前沿进展。
- 对比局部估值、仅前向、仅反向、双向引导。
- 在线 shadow mode 记录原排序和新排序，不改变真实动作；之后才能做受控配对 rollout。

验收：每个改变的排序可追溯到具体前向边、反向组合/前驱和校准概率；未支持关系不会支配结果；终点真实命中、原生代价与风险配对提升。

### 阶段 4：惊喜反馈与跨步信用

- 以真实结果校准目标概率并更新实际依赖的特征转移。
- 用低预期但成功、高预期但失败的受控样本检验更新方向。
- 检查未执行候选、无关轨迹和 censored 样本没有被错误记功或惩罚。
- 新的更新应影响独立后续 episode 中的反向前驱排序、会合路径或候选分数。

验收：反馈方向和发生的预测误差一致，信用受路径与时间范围约束，并在未见轨迹上改善校准或实际效用。

### 阶段 5：层级接入

- 先接 stage-to-frame，再接 macro-to-stage。
- 所有层共享同一 feature / transition / search 语义，只改变 aggregation scope、预算和持续时间。
- 父层需求跨多个短程 replanning 保持，直到达成、失效或被更新。
- 与原生 Q/world planner、规则 planner 和局部-only 策略作同候选、同预算比较。

验收：确认下层排序发生预期变化，实际连续轨迹到达率或原生回报改进，并跨未见 episode / seed 复现后，才讨论接入 System 主入口。

## 6. 必须保留的机制诊断轨迹

每个关键决策记录：

1. 原始输入和静态派生特征，及哪些组合条件被满足。
2. 终点 feature set 如何反向拆解，依赖哪些 composition / predecessor 证据。
3. 当前特征如何正向展开，双方在哪些节点会合。
4. 候选动作对应的预测后继、目标概率、路径代价、风险、不确定度。
5. 局部与引导估值、排序变化、实际提交动作。
6. 新观测激活了什么特征，目标是否完成/失败/未知。
7. 学习前后被更新的 edge、权重、支持度、校准值和受影响 trace 项。

主分析从轨迹解释决策如何形成，再用总体回报和到达数据检验结果。只报告成功率或 NLL 不足以证明双向机制接线正确。

## 7. 主要风险及控制

- 把共现当组成或因果：分别存储 relation type，组合边要求 held-out 预测证据，转移边必须绑定真实时间顺序及条件。
- 反向搜索虚构可逆性：只检索真实支持的前驱分布，保留一对多前因、未知质量和校准不确定度。
- 搜索循环和组合爆炸：按最大深度、节点预算、重复状态检测和支持度门控控制；预算耗尽必须返回截断状态。
- 短程价值被目标 bonus 压过：先报告分项，按校准概率归一价值；对超过局部优势的改选单独记录后续命中与风险。
- 错误信用扩散：只沿本次搜索引用且实际执行的路径写入；做负对照和反事实审计。
- 任务特例进入共享层：共享代码不读取任务名称、坐标语义或字符模式；几何关系等由观测/节点适配器提供，并可替换为任何领域原生特征。
- 旧机制与新索引不一致：影子期记录 FeatureId 映射、来源版本和数据切分；不让读取索引与生产学习银行发生隐式共享修改。

## 8. 当前结论

本轮应从阶段 0 和阶段 1 开始。现有 StageGuidance 适合作为单向目标距离基线；NodeBank、EdgeBank、RuleBank、分层阶段记忆、FittedQ 与原生反馈提供可复用数据源。需要新增的核心能力是可追溯的静态组成图、动作条件化前驱/后继转移查询、双向会合及其 GoalTrace。

该文档是架构改造方案。它没有接入 System，也没有将双向搜索宣称为已验证能力。实现时应保持已有默认流程，按阶段验收并逐步启用。
