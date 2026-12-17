# 统一状态转移内核：理论、现状与改造计划（2026-12-17）

## 0. 定位

近期改动已经把系统自身的内容——规则、特征、证据、失败、画像、提案——从内部实现对象变成了可观察、可提议、可验证、可拒绝、可晋升、可组合的决策对象。

但当前状态仍是：

```text
世界层：文本/token/记忆/状态/动作
元层：  规则/特征/证据/失败/提案/版本/画像
```

两层都出现了“对象化”和局部提议/验证机制，却还没有共享同一套状态转移协议。结果是一个模块一套控制流、一类对象一套生命周期，系统还不能把自己当作一个连续的状态转移空间来学习。

本文档记录目标理论、当前实现边界和分阶段改造计划。所有新增机制保持 opt-in、默认关闭，不改变默认预测栈。

---

## 1. 核心命题

### 1.1 规则是状态转移，不是静态条目

一个原子规则应被理解为可复用的状态转移算子：

```text
T: (state/context, inputs) -> (next_state/result, outputs)
```

它不只包含“知识内容”，还包含：

- 输入/输出形状与类型；
- 适用条件/前置状态；
- 执行体；
- 结果或失败原因；
- 置信度、证据、版本、来源；
- 可作为后续转移输入的状态/绑定。

宏规则同样是一次状态转移，只是由小转移组合而成：

```text
T_macro = T_n ∘ ... ∘ T_2 ∘ T_1
```

组合后的整体仍然暴露输入/输出接口，因此可以继续作为新的转移原子参与复用、替换、特化和再组合。

### 1.2 自相似性

基础层和元层应遵守同一套转移模型：

```text
基础转移：改变世界/记忆/符号/特征状态
元转移：  改变规则库/特征库/证据/失败/提案状态
```

区别只在作用对象，而不是接口哲学。系统操作自身内容时，也不应退回到散落的 if/for 控制流，而应表达为可验证、可记录、可组合的状态转移。

### 1.3 从各处学习各类转移

经验来源不限于问答样本，而应包括所有可观测的状态变化：

- 记忆树 case：状态/上下文 → 读取/操作 → 新状态/结果；
- 对话：当前语境/绑定事实 → 表达/操作 → 新语境/新事实；
- 文本：片段/结构 → 解析/指针操作 → 绑定值；
- 代码/工具：输入状态 → 操作 → 输出/副作用；
- 结构化记录：字段/链接读取 → 中间状态 → 目标值；
- 成功、失败、冲突、反例、替代、修复轨迹；
- 元层执行轨迹：提议、验证、晋升、拒绝、历史复用。

学习的对象是：

```text
在什么状态/条件下可以执行什么转移，
转移后的状态/输出是什么，
哪些组合反复成功、哪些条件/分支会失败。
```

### 1.4 作为思考的原子

思考/推理在机制上应是：

1. 在当前状态上检索可用的转移；
2. 选择、组合、执行；
3. 得到新状态；
4. 以新状态继续匹配/选择下一步；
5. 失败时回退并记录失败步骤/上下文；
6. 把验证有效的路径或复合转移沉淀为新原子；
7. 新原子以后在其他状态上被复用，并可继续组合成更大规则。

---

## 2. 最小统一形式

目标统一协议：

```text
State:
  values     命名值/绑定
  context    世界或任务上下文（任意结构化对象）
  artifacts  系统自身内容引用（规则库、特征库、证据、失败等）
  metadata   来源/诊断等辅助信息

Transition:
  spec       id / version / level / inputs / outputs / kinds / metadata
  apply      State -> TransitionResult

TransitionResult:
  success / state_after / outputs / reason / confidence
  failure_kind / failed_step / trace / metadata

Trace / Episode:
  每次执行形成可审查轨迹；
  外部未来结果反馈形成 (episode, gain) 证据；
  不把发现时预测当成真实验证信用。
```

### 2.1 复合转移

```text
SequenceTransition(T1, T2, ..., Tn)
```

- 顺序执行；
- 任一步失败立即返回失败状态、失败步骤和已积累 trace；
- 组合结果自身具有新的 spec/level，可以作为新原子注册；
- 组合的输入/输出 kind 从首尾步骤继承；
- 未来可扩展条件分支、重试、替代、并行等结构算子。

### 2.2 元转移的目标

在统一协议下，以下操作本身也是转移：

```text
propose_rule
propose_feature
replace_step / specialize / split
compose_rules / compose_features
validate_candidate
promote_artifact / reject_artifact / retire_artifact
diagnose_failure
extract_transition_from_trajectory
reuse_rule / reuse_feature
```

它们与基础操作一样，应拥有规格、前置条件、结果、置信度、trace、证据与版本。

---

## 3. 当前已有基础与问题

### 3.1 已有基础

当前代码已经有可迁移的雏形：

- `core/arch/macro_rules.py`
  - `AtomicRule` / `MacroRule` / `RuleBinding` / `StepResult`
  - `MacroRuleExecutor`：递归展开宏规则
  - `MacroRuleProposer`：chain/reuse/specialize/generalize/split/substitute/merge/propose_from_failures
  - `MacroRuleController`：按 profile/evidence 检索、执行、仲裁、settle、失败记录
  - `RuleEvidence` / `RuleFailure` / 子规则信用传播
- `core/arch/feature_proposal.py` / `context_feature_library.py`
  - 原始特征算子扫描、发现评分、验证晋升、拒绝、尺寸惩罚
  - active 特征复用作父节点继续组合、`reuse_count`/`ancestor_keys`
- `core/arch/self_observation.py` 等已有自观察/记忆结构（各自处于默认 opt-in 边界内）

### 3.2 当前问题

1. **状态碎片化**：世界状态、规则状态、特征状态、验证状态、probe 局部变量互不统一；
2. **控制流外置**：验证/晋升/组合循环大量写在 probes 中，而不是以转移规则表达；
3. **宏规则与特征层割裂**：规则层的 composite/reuse 不能直接调用特征/记忆转移，反之亦然；
4. **元层缺少组合**：`propose -> validate -> promote/retire` 等链条在代码里固定编排，尚未成为可组合宏转移；
5. **转移学习薄弱**：证据多按局部对象维护；缺少统一的 `(state_before, transition, result, feedback)` episode 日志作为跨来源学习基础；
6. **跨层验证孤立**：局部 probe 准确率不能代表真正的跨层转移质量。

---

## 4. 分阶段改造计划

### P0：统一协议与日志（本轮开始）

- 新增 opt-in 的 `TransitionState` / `TransitionSpec` / `TransitionResult` / `Trace` / `Episode` / `Feedback` / `Stats`；
- 新增 `TransitionKernel`：有限注册表、执行、组合、episode/feedback 有界记录；
- 新增适配器：
  - `RuleTransition`：现有原子/宏规则作为基础转移执行；
  - `MacroChainProposalTransition`：宏规则提议作为元转移；
  - `MacroFailureRepairTransition`：失败驱动修复提议作为元转移；
  - `FeatureValidationTransition`：特征验证/晋升状态变更作为元转移；
- 保持默认系统路径不变，不把新机制接入默认预测。

### P1：现有生命周期迁移为转移

- 用统一 episode 记录所有探针/控制器的执行与反馈；
- 将特征/规则验证回调、晋升/拒绝、组合轮次迁移为统一转移会话；
- 元转移支持组合（例如 `diagnose -> repair_propose -> validate -> promote/retire`）；
- 统一 artifact 状态快照/引用语义，解决原地可变对象与不可变状态快照的差异。

### P2：转移学习与思考原子

- 从 episode/失败/成功/记忆轨迹中抽取候选转移；
- 以独立未来结果做验证、信用分配和冲突处理；
- 将有效复合转移注册为新原子，继续组合；
- 接入推理/规划/检索控制，形成跨层思考原子。

---

## 5. 实施边界与不变量

- 新机制全部 opt-in，默认关闭；
- 不引入任务特定字段、固定维度或人工风险标签；
- 只有终端实际结果可作为直接监督；
- discovery/验证分离，发现时证据不获得真实验证信用；
- 冻结测试不修改证据；
- 不把 memory/registers 塞进 `φ`；
- `docs/node-change-plan.md` 为用户自有文档，不修改；
- 文档必须区分“当前已实现”与“目标设计”。

---

## 6. 当前实现状态（本轮）

新增：

```text
core/arch/transition_kernel.py
  TransitionState
  TransitionSpec
  TransitionTrace
  TransitionResult
  TransitionOperator (runtime Protocol)
  FunctionTransition
  SequenceTransition
  compose_transitions
  TransitionEpisode / TransitionFeedback / TransitionStats
  TransitionKernel

core/arch/transition_adapters.py
  RuleTransition
  MacroChainProposalTransition
  MacroFailureRepairTransition
  RuleOutcomeTransition
  FeatureValidationTransition

core/arch/transition_runtime.py
  TransitionSession

core/arch/feature_transitions.py
  FeatureScanTransition
  FeatureCompositionTransition
  FeatureRejectionTransition

core/arch/transition_miner.py
  TransitionEpisodeMiner
  TransitionOutcomeSummary
  TransitionProposal
```

`TransitionKernel` 当前已实现：

- 有限转移注册表（按 `(transition_id, version)`，有容量上限）；
- `compose()` 生成并可选注册新的 `SequenceTransition`；
- `run()` 执行、记录 `TransitionEpisode` 并累计尝试/成功/失败统计；
- `observe_feedback(episode_id, gain)` 记录反馈并累计 gain 统计；
- 有界 episode/feedback 日志；
- 顺序组合失败时保留失败 transition/step、trace 和已完成输出。

`RuleTransition` 当前已实现：

- `AtomicRule` 与 `MacroRule` 统一适配为基础转移；
- 绑定输出合并进下一状态 `values`；
- 保留 macro `used_rules`、`value`、trace 步骤、失败步骤、confidence；
- 失败分类 `applicability`（condition_/missing_）与 `execution`。

元转移适配器当前已实现：

- `MacroChainProposalTransition`：从规则库状态提出 chain 候选，产出 rule_id/version/status/key，并更新 `last_proposed_rule` artifact；
- `MacroFailureRepairTransition`：根据 controller failure log 生成 substitute 候选列表；
- `RuleOutcomeTransition`：根据外部观察 gain 更新规则 evidence 并可能晋升，作为验证/信用结算元转移；
- `FeatureValidationTransition`：调用特征库 `record_validation`，把 status/gain/penalty 写入输出；
- `TransitionSession`：持有当前 `TransitionState` 与最近 episode id，封装运行、组合、反馈、统计和 reset。

P1 开头已支持元转移组合：

```text
meta.macro_chain_proposal -> meta.rule_outcome
  => compose 为 meta.propose_and_record（新的 level=2 元原子）

meta.macro_failure_repair -> meta.rule_outcome
  （RuleOutcomeTransition(target_artifact="last_repair_candidates")）
  => compose 为 meta.repair_and_record

meta.macro_predict -> meta.macro_settle
  => compose 为 meta.predict_and_settle
```

`MacroRulePredictTransition` / `MacroRuleSettleTransition`：

- predict 读取 `query_profile / inputs / baseline / learn / context`，调用 `MacroRuleController.predict`，输出 value/reason/rule_id/version/confidence/candidates/selected，并在 artifacts 保存 `last_macro_prediction`；
- settle 读取 `last_macro_prediction` 与 `actual`，调用 `MacroRuleController.observe_result`，记录 controller failure/settlement 与规则 evidence 变更，输出 settled/updated/reason/failure_count；
- 测试确认 `live_chain` candidate 经 predict + actual outcome 后晋升 active，宏规则与子规则 evidence 各 tries=1/hits=1。

### 统一 artifact 变更记录

`transition_kernel.py` 新增：

```text
ArtifactChange(key, before, after, metadata)
TransitionResult.artifact_changes
```

- 元转移在修改系统 artifact（规则库、特征库、controller、engine）时记录紧凑 before/after 快照；
- `SequenceTransition` 自动串联各步骤的 artifact_changes；
- 当前快照：
  - `rule_library`: macro rules `(id, version, status)`、atomic ids、evidence 条目数
  - `feature_library`: nodes `(id, version, status, evaluations, rejections, mean_gain)`
  - `feature_engine`: history / composition_decisions / attempted_pairs 数量
  - `rule_controller`: pending / failures 数量
- 实际测试验证：
  - `meta.propose_and_record` 记录两次 rule_library 变化：无规则 → candidate → active；
  - `meta.repair_and_record` 记录 failure repair 后候选的 evidence 更新与晋升；
  - `FeatureScanTransition` 记录 feature_library 与 feature_engine 双 artifact 变化；
  - `FeatureRejectionTransition` / `FeatureValidationTransition` 记录 feature_library 变化；
  - `meta.predict_and_settle` 记录 controller pending true→false 及 rule_library evidence/state 变化。

### P1 探针迁移：特征发现生命周期

`probes/feature_discovery_probe.py` 已完成统一转移会话迁移：

- 原语扫描：`meta.feature_primitive_scan`
- 内容门控拒绝：`meta.feature_rejection`
- 多折验证/晋升：`meta.feature_validation`
- 每轮特征组合：`meta.feature_composition_round`
- 组成统一 `TransitionSession` / `TransitionKernel` 日志。

实际真实数据运行（`feature_discovery_probe_v7_transition`）：

```text
与迁移前 v6 对比:
  evaluation 完全相等
  library_statuses 完全相等
  composition rounds 完全相等

transition episodes = 19
stats:
  meta.feature_primitive_scan@1    attempts=1  successes=1
  meta.feature_validation@1        attempts=12 successes=12
  meta.feature_rejection@1         attempts=3  successes=3
  meta.feature_composition_round@1 attempts=3  successes=3
```

每个 episode 记录：

```text
episode_id / transition_id / version / success / reason / outputs
artifact_changes 数量（库/引擎/控制器前后快照）
```

说明迁移只增加了统一追踪与元转移记录，不改变原预测/验证数值行为。

特征生命周期也已开始作为元转移：

```text
FeatureScanTransition
  调 FeatureProposalEngine.propose_primitives
  输出 proposed_ids / selected_ids / selected_count
  artifact 记录 feature_engine / feature_library / last_feature_proposals

FeatureValidationTransition
  调 ContextFeatureLibrary.record_validation
  输出 status / gain / size_penalty / adjusted_gain

FeatureRejectionTransition
  调 ContextFeatureLibrary.record_rejection
  输出 feature_id / status / rejections

FeatureCompositionTransition
  调 FeatureProposalEngine.propose_compositions
  输出 round_index / proposed_ids / selected_ids / selected_count
  artifact 记录 last_composition_round
```

实际测试验证：

- `FeatureScanTransition` 在周期流上扫描并注册 2 个候选；
- `FeatureValidationTransition` 将候选晋升为 active 并记录 adjusted gain；
- `FeatureRejectionTransition` 累加 rejection 计数和原因；
- `FeatureCompositionTransition` 对 active 特征执行一轮组合并记录 episodes；
- `meta.repair_and_record` 从失败日志提出修复候选，再根据 gain 结算并晋升为 active。

探针实际验证：

```text
meta.propose_and_record:
  trace = [meta.macro_chain_proposal@2, meta.rule_outcome@1]
  rule = probe_meta_lifecycle@1
  status = active
  evidence tries=1, hits=1
  session episode = 4
  artifacts = last_proposed_rule / last_updated_rule / rule_library
```

新增 opt-in 探针：

```text
probes/transition_kernel_probe.py
```

探针实际验证：

- 元提议转移产出 `probe_chain@1`，状态为 `candidate`，原始 evidence tries=0；
- 基础组合 `inc_then_double` level=1，输入 `x=3` 产出 `y=4, z=8`，trace 两步；
- 特征验证元转移把 `probe_offset` 从 candidate 验证为 active，并输出 gain/penalty/adjusted_gain；
- 三条执行形成统一 episode 1/2/3 与 feedback/stats 记录。

### P2 起步：episode 结果挖掘与替换提议

新增 `TransitionEpisodeMiner`：

- `summarize()` 按 `(transition_id, version)` 汇总：
  - attempts / successes / failures / success_rate
  - failure_reasons / failed_episode_ids / successful_episode_ids
  - feedback_count / mean_gain / positive_rate / negative_feedback
- `propose_from_outcomes()` 对失败或负反馈转移，按输入/输出 kind 接口匹配，寻找成功率高且反馈更好的已注册转移，生成 `kind="substitute"` 的 `TransitionProposal`；
- 提议只返回 `status="candidate"` 记录，不修改 evidence、不自动注册、不自动晋升；
- 证据包含 source/replacement 统计、源 episode ids、replacement episode ids 以及接口 kind。

测试验证：

```text
bad_op:  2 fails (bad_math), mean_gain=-1.5
good_op: 2 successes, mean_gain=1.25

proposal:
  kind = substitute
  source = bad_op@1
  replacement = good_op@1
  source_episodes = [1, 2]
  replacement_episodes = [3, 4]
  status = candidate

negative-feedback-only:
  soft_op 全部执行成功但反馈为负
  -> 仍能提议替换为 better_op
```

### 当前明确尚未实现（属于目标设计，不是现状）

- 默认预测栈尚未迁移到 `TransitionKernel`（`feature_discovery_probe` 已迁移，其余旧探针仍未迁移）；
- 已有 episode 结果挖掘/替换提议原型，但尚未实现自动验证、晋升或序列/复合转移自动抽取调度；
- 尚未实现元转移的自主递归组合执行；
- artifact 变更已记录紧凑 before/after 快照，但 artifact 本身仍是可变对象引用，尚未统一为不可变状态模型；
- `TransitionStats` 目前只统计，不参与默认仲裁或晋升；
- 特征/规则原有 evidence 与 `TransitionStats` 仍并存，尚未合并。

---

## 7. 本轮验收与后续

本轮验收最低标准：

1. 新协议/内核/适配器为独立模块且 opt-in；
2. 默认系统行为和原有测试不受影响；
3. 单元测试覆盖：
   - 状态不可变外层快照、带版本规格校验；
   - 顺序组合、作为新原子注册、失败步骤/trace；
   - `TransitionKernel` episode/feedback/统计与有界历史；
   - 规则适配器与 `MacroRuleExecutor` 行为一致；
   - 元提议/失败修复/特征验证适配器输出正确；
4. 文档明确当前实现/目标差距。

后续进入 P1 时，应先用统一转移日志替换现有探针内重复的验证/晋升循环，再谈自动转移学习和元转移宏规则。
