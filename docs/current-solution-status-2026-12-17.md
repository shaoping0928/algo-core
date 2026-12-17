# 当前方案、架构、现状与下一步（2026-12-17）

本文是当前符号/上下文/特征发现/宏规则/统一转移内核主线的阶段性总览，区分：

- 当前已实现并验证的内容；
- 尚未解决的问题；
- 下一步优先级与验收标准。

更细的专题文档：

- [上下文与特征发现](symbol-context-architecture-2026-12-17.md)
- [宏规则架构](macro-rule-architecture-2026-12-17.md)
- [统一转移内核](transition-kernel-architecture-2026-12-17.md)
- [学习系统 handoff](learning-system-handoff-2026-12-17.md)

---

## 1. 当前方案

### 1.1 总体目标

构建任务无关、可自监督生长的符号/状态转移系统：

- 代码只提供通用原始算子、记忆/状态基础设施和能力边界；
- 系统自身负责组合、提议、验证、记录、复用、再组合；
- 经验不只来自任务奖励，也来自所有可观测状态变化及其后续实际结果；
- 规则/特征/证据/失败/画像等系统自身内容被当作一等状态对象；
- 有效复合转移可作为新的“思考原子”，继续参与推理、检索、组合和验证。

### 1.2 分层方案

```text
符号/上下文状态层
  ContextFeatureModel / ContextualSymbolModel / VerifiedLongRangeMemory
  文本/符号流 -> 上下文特征、记忆检索、预测

规则/特征元层
  ContextFeatureLibrary / FeatureProposalEngine
  MacroRule / MacroRuleExecutor / MacroRuleController
  system artifacts: 规则库、特征库、证据、失败日志、画像、提案

统一转移内核
  TransitionState / TransitionSpec / TransitionResult
  TransitionKernel / TransitionSession
  Base transition + Meta transition + Sequence composition
  Episode / Feedback / Stats / ArtifactChange

经验挖掘层（起步）
  TransitionEpisodeMiner
  从 episode 成功/失败/反馈历史提出替换候选
```

关键原则：

- 系统内容与外部世界状态使用同一种 `State -> Transition -> Result -> State` 抽象；
- 基础转移和元转移都应可验证、可记录、可组合；
- 发现时预测不获得真实验证信用；
- 冻结评测不修改 evidence；
- 默认预测栈不变，新机制 opt-in / 默认关闭；
- 不引入任务特定字段、固定语义标签或人工风险标签。

---

## 2. 当前架构与核心文件

### 2.1 上下文/符号预测

| 文件 | 作用 |
|---|---|
| `core/arch/context_features.py` | suffix / structural context 特征模型、context vectorizer |
| `core/arch/contextual_symbol.py` | 在 SymbolWorldModel 外挂上下文特征与记忆预测 |
| `core/arch/verified_memory.py` | hidden-key 长程记忆检索、gating、centering/whitening |
| `core/arch/context_fusion.py` / `context_gate.py` | 残差融合头、学习式上下文 gate |
| `core/arch/feature_factors.py` | 稀疏 bucket feature factor 头 |

### 2.2 特征发现与组合

| 文件 | 作用 |
|---|---|
| `core/arch/context_feature_library.py` | 特征节点/库/证据生命周期、`FeatureContentGate`、`FeatureSizePenalty`、复杂度计算 |
| `core/arch/feature_proposal.py` | 原始算子扫描、discovery score、注册、组合、精确组合预留、内容/尺寸惩罚、迭代组合轮次 |

当前特征发现流程：

```text
原始算子扫描
  -> 自适应平滑 discovery score
  -> 内容门控（role MI / 低熵 / 大桶坍缩）
  -> factor head 多折验证
  -> 尺寸惩罚后的验证增益
  -> candidate/active/rejected 记录
  -> active 特征两两组合
  -> folded/product 组合、精确组合预留
  -> 晋升组合继续复用、再组合
```

### 2.3 宏规则层

| 文件 | 作用 |
|---|---|
| `core/arch/macro_rules.py` | `AtomicRule` / `MacroRule` / `MacroRuleProposer` / `MacroRuleExecutor` / `MacroRuleController` / `RuleLibrary` |

能力：

- 结构化提议算子：`chain / reuse / specialize / generalize / split / substitute / merge / merge_duplicates / propose_from_failures`；
- 提案不复制证据，默认是 `candidate`；
- `MacroRuleController` 按 profile + evidence 检索/执行/仲裁/结算；
- 成功/失败/冲突写 `RuleEvidence` / `RuleFailure`；
- 选中父规则和实际使用的子规则传播 credit；shadow 不计 credit；
- 支持嵌套宏复用和失败驱动替代候选。

最近修复：

- 等价重提议会合并新 profile contexts；
- `split` 失败会真正回滚注册，不再永久占用库容量；
- 包装条件使用稳定 signature，不再依赖闭包 `id`；
- `RuleLibrary.merge_into` 默认校验结构等价。

### 2.4 统一转移内核与元转移

| 文件 | 作用 |
|---|---|
| `core/arch/transition_kernel.py` | 状态/规格/结果/trace/episode/feedback/stats/artifact changes、组合、kernel |
| `core/arch/transition_runtime.py` | `TransitionSession`：持有 state、执行、推进、feedback、统计 |
| `core/arch/transition_adapters.py` | 规则执行、宏提议/失败修复/结算/预测/验证适配器 |
| `core/arch/feature_transitions.py` | 特征扫描/组合/拒绝元转移 |
| `core/arch/transition_miner.py` | 从 episode 失败/负反馈挖掘替换提议 |

已覆盖的转移：

```text
基础转移:
  RuleTransition                   AtomicRule / MacroRule 执行
  FunctionTransition               任意函数转移
  SequenceTransition               顺序组合，可作为新原子注册

宏规则元转移:
  MacroChainProposalTransition
  MacroFailureRepairTransition
  RuleOutcomeTransition
  MacroRulePredictTransition
  MacroRuleSettleTransition

特征元转移:
  FeatureScanTransition
  FeatureValidationTransition
  FeatureRejectionTransition
  FeatureCompositionTransition

元组合示例:
  meta.propose_and_record
  meta.repair_and_record
  meta.predict_and_settle
```

统一记录：

```text
TransitionEpisode
  episode_id / transition_id / version / state_before / result / metadata
TransitionResult
  success / state / outputs / reason / confidence / failure_kind /
  failed_step / trace / artifact_changes / metadata
ArtifactChange
  key / before / after / metadata
TransitionFeedback / TransitionStats
```

### 2.5 探针与诊断

| 探针 | 用途 |
|---|---|
| `probes/feature_discovery_probe.py` | 真实问答数据特征扫描/验证/组合，已迁移到统一 transition episode log |
| `probes/real_data_process_diagnostic.py` | 实际数据切分、UNK、评分/平滑敏感性、流程审计 |
| `probes/feature_composition_cycle_probe.py` | 受控交互流上的深度组合/复用机制验证 |
| `probes/simple_text_curriculum_probe.py` | 从常量/短周期到短问答模板的简单文本课程诊断 |
| `probes/simple_sentence_curriculum_probe.py` | 确定性循环句 6 级课程（v1 历史基线） |
| `probes/sentence_curriculum_probe.py` | 随机多阶梯句子课程 v2（T0–T6、val_combo 泛化验证、诊断审计、transition episode） |
| `probes/transition_kernel_probe.py` | 基础/元转移、session、元组合验证 |
| `probes/macro_rule_probe.py` / `macro_proposal_probe.py` / `macro_quality_probe.py` | 宏规则质量/不变式/负迁移 |
| `probes/macro_structured_text_probe.py` / `macro_structured_text_stress.py` | 结构化文本跨格式/压力/失败审计 |
| `probes/context_dependency_rule_probe.py` | 两跳事实上下文依赖规则 |

---

## 3. 当前质量与实验结论

### 3.1 真实问答数据特征发现（`feature_discovery_probe_v7`）

配置：`train=1600, discovery=200, val=300, test=300, vocab=512, hidden=128, epochs=2`。

迁移前后：

```text
v6 -> v7（接入统一 TransitionSession）
  evaluation 完全相等
  library_statuses 完全相等
  composition rounds 完全相等
  transition episodes = 19
```

v7 结果：

```text
baseline            3.2791 / 0.3687
shallow_context     3.1610 / 0.3930
deep_features       3.2048 / 0.3851
deep_plus_shallow   3.1194 / 0.4020
```

主动发现结果：

```text
active primitives: offset_scan_1, offset_scan_2, segment_length
active compositions:
  pair_folded(offset_scan_2, segment_length)
  pair_folded(pair_folded(offset_scan_2, segment_length), offset_scan_1)
```

### 3.2 宏规则/结构化文本

```text
macro_quality invariants: all true
profile matching: 1.0
profile mismatch: 0.0
determinism sweep: all active / all perfect / single-step 0
negative transfer: episode 1 纠正，post A/B = 1.0
structured text: 48/48 = 1.0（3 seeds × 8 formats）
macro_rule_probe: 16/16 = 1.0
context dependency two-hop: 6/6 = 1.0, one-hop 0/6
```

### 3.3 简单重复文本课程

阶段：常量、交替、周期 3/4/6、短问答模板重复、两模板交替。

尺寸惩罚加入后：

- 冗余组合 active 明显减少；
- 冻结 Top-1 维持 0.996–1.000；
- 微小 NLL 回退；
- 等价滞后原语仍会全部 active（如 `offset3 == offset7 == offset11`），原语冗余还未解决。

### 3.4 缩放实验

固定 `vocab=512, epochs=2`：

| hidden | train_pairs | baseline NLL/Top-1 | shallow NLL/Top-1 | deep+shallow NLL/Top-1 |
|---:|---:|---|---|---|
| 128 | 1600 | 3.2791 / 0.3687 | 3.1610 / 0.3930 | 3.1194 / 0.4020 |
| 256 | 1600 | 3.2624 / 0.3695 | 3.1480 / 0.3941 | 3.1101 / 0.4002 |
| 512 | 1600 | 3.2840 / 0.3680 | 3.1594 / 0.3956 | 3.1222 / 0.4025 |
| 128 | 4800 | 2.9828 / 0.4023 | 2.8244 / 0.4410 | 2.7892 / 0.4435 |
| 256 | 4800 | 2.9643 / 0.4004 | 2.8157 / 0.4391 | 2.7816 / 0.4428 |
| **256 (e4)** | **4800** | **2.9374 / 0.4102** | **2.7934 / 0.4451** | **2.7669 / 0.4460** |

其他参数结论：

- hidden=256 是当前较划算的上限（1.7x 成本，小幅改善）；
- hidden=512 在数据 1600/4800 下均无稳定收益；
- 1600 对数据上多跑 epochs 容易 NLL 回退；4800 对数据上 e4 相比 e2 全面提升；
- 4800 对数据下 factor_epochs=6 反而略降 deep 质量并改变 active 组合；
  - `h256 d4800 e4 f6`: deep NLL 2.8939 vs e4 f2 的 2.8856，deep+shallow 2.7700 vs 2.7669；Top-1 基本持平略高，但 active 组合均未晋升，`suffix_recency_2` 进入 active；
  - 说明更长 base 训练下提高 factor_epochs 仍会压掉组合边际增益，`e4 f2` 仍是综合最优；
- vocab=1024 改变有效 token 集合和 active 特征（offset_scan_2/3/segment_length/segment_dominant），但 deep+shallow 增量未超过 vocab512/e4；
- 当前最佳配置（综合 NLL/成本）：`hidden=256, train=4800, vocab=512, epochs=4, factor_epochs=2`；
  - e6 得到更高 Top-1（baseline 0.4148 / deep+shallow 0.4477），但 NLL 略差（baseline 2.9405 / deep+shallow 2.7682），且训练更久；
- 注意：不同 train_pairs 会导致抽样 val/test 改变，绝对指标不能跨列直接比较；vocab 变化也会改变有效 token 集合。

### 3.5 简易句子课程（`probes/simple_sentence_curriculum_probe.py`）

按“最简单句子 → 稍有结构句式”构造 6 级课程，避免复杂问答文本一开始就引入 OOV/格式噪声：

```text
one_svo:       小猫吃鱼。
two_svo:       小猫吃鱼。小狗吃肉。
five_svo:      五组简单 SVO 句循环
place_svo:     小猫在家里吃鱼。...
time_place:    早上，小猫在家里吃鱼。...
two_clause:    小猫在家里吃鱼，小狗在院子里吃肉。...
```

通过同一 `FeatureProposalEngine` + factor 验证（`max_offset=32`）：

| 级别 | active primitives | active compositions | base NLL/Top-1 | deep NLL/Top-1 |
|---|---|---|---:|---:|
| `one_svo` | offset 1-4 | 0 | 1.792 / 0.168 | 0.00493 / 0.999 |
| `two_svo` | offset 5,11,17,23 | 0 | 2.023 / 0.168 | 0.01933 / 0.995 |
| `five_svo` | offset 5,11,17,29 | 1 | 2.282 / 0.168 | 0.02484 / 0.995 |
| `place_svo` | offset 1,2,3,18 | 2 | 2.865 / 0.106 | 0.01405 / 0.999 |
| `time_place_svo` | offset 2,5,6,24 | 3 | 3.126 / 0.080 | 0.02438 / 0.996 |
| `two_clause_svo` | offset 1,2,17,20 | 2 | 3.120 / 0.111 | 0.01690 / 0.996 |

观察：

- 简单句课程中，系统从头就能发现有效滞后规则并把 base unigram NLL 从 1.8–3.1 降到 0.005–0.025，Top-1 达到 0.995–0.999；
- 句法稍复杂后（地点/时间/双分句），组合提议自然出现并通过验证 active；
- 当前 active 仍是确定性周期内的滞后/组合别名，尚未证明自然语言泛化；
- 但这组课程明显比复杂 QA 语料更适合作为早期学习/调试基线：词汇小、周期清晰、质量信号容易归因。

### 3.6 随机多阶梯句子课程 v2（`probes/sentence_curriculum_probe.py`）

设计与详细结果见 `docs/simple-sentence-curriculum-design-2026-12-17.md`。当前已实现 T0–T6 随机生成器、封闭词表、槽位诊断角色、固定 `train/discovery/val/val_combo/test_iid/test_combo` 切分，并接入统一 transition kernel episode 日志。

本轮新增/修正：

- `FeatureProposalConfig.include_zero_offset`（opt-in 默认 off；课程探针显式开启）：加入 `offset_scan_0` 直接前一词特征；
- `val_combo` 泛化验证流（与 `test_combo` 留出池互不相交）：候选特征/组合必须在 `val` 与 `val_combo` 的全部验证折上为正增益才晋升；
- 每级输出 active 角色 MI 审计、active bucket 划分 NMI 等价审计、逐验证流/折增益与 transition episode 统计。

最新结果（`train=8000, discovery=2000, val=2000, val_combo=2000, test=2000`, `max_offset=24, max_primitive_proposals=4`）：

| 级别 | active primitives | active compositions | IID NLL：base / shallow / deep | combo NLL deep | deep combo gap |
|---|---|---|---:|---:|---:|
| T0 `minimal_sv` | offset 0,1,3,4 | 1 | 2.0228 / 0.4622 / 0.4634 | 0.4646 | +0.27% |
| T1 `svo_recombine` | offset 1,3,5,7 | 0 | 2.3368 / 1.1079 / 1.0512 | 1.1499 | +9.39% |
| T2 `optional_modifier` | offset 0,1,3 | 0 | 2.5908 / 1.3067 / 1.2379 | 1.3713 | +10.78% |
| T3 `place_svo` | offset 0,6,13 | 0 | 2.7871 / 0.9423 / 0.9172 | 0.9250 | +0.84% |
| T4 `time_place_svo` | offset 0,4,9 | 0 | 3.0262 / 0.8734 / 0.7876 | 0.7891 | +0.19% |
| T5 `two_clause_svo` | offset 6,13,20 | 0 | 2.8919 / 1.0339 / 0.9281 | 0.9330 | +0.52% |
| T6 `shared_subject` | offset 0,13,14 | 0 | 2.8476 / 0.9735 / 0.8593 | 0.8525 | −0.78% |

关键变化：

- offset=0 使 T0 deep 从 0.927 降到 0.4634，基本追平 shallow bigram；
- `val_combo` 拦截了 T2 的 IID 过拟合组合（IID val +0.0264，val_combo −0.2225）；当前切分 T2 deep IID 1.2379 / combo 1.3713，均优于同切分 shallow（1.3067 / 1.4126）；
- 旧切分（未拆 `val_combo`）反例：primitive 预算升到 6 时 T1 组合把 IID NLL 降到 0.980 但旧 combo NLL 恶化到 1.752（gap +78.8%）；加入 `val_combo` 后该组合被拒绝；
- 注意：留出池已拆为 `val_combo`/`test_combo` 双池，新 `test_combo` 句子集合与旧切分不同，combo 绝对值不与旧表直接横比；
- T1/T2 的 combo gap 仍较大（+9.39%/+10.78%），是下一阶段迁移/泛化实验重点。

多轮复训实验（`--retrain-rounds 8`、`--factor-epochs 16/32`、全 24 offset 候选）与 IID Bayes Top-1 上限分析已写入设计文档 9.3：当前 Top-1 已接近生成分布上限（如 T0 75.5%/上限75%，T1 48.1%/47.9%，T6 58.6%/60.7%），继续增加复训轮次不再显著提升；T6 在放开全部 offset 候选后因 `offset_scan_6` active 提升约 5pp。

---

## 4. 当前明确未解决/风险

1. **真实语义规则质量仍弱**：current active features 仍主要是 offset/segment_length 等局部统计；没有真正实体/条件/关系泛化。
2. **UNK/OOV 表示**：真实数据约 18% UNK（answer 更高），OOV 折叠损伤内容；增大 vocab 到 1024 不自动解决。
3. **等价原语/重复规则**：简单文本中完全等价的滞后特征仍全部 active；缺少 partition-equivalence 去重。v2 课程探针已加入 active 划分 NMI 等价审计（当前未发现 NMI≥0.99 的等价对），但尚未在通用特征库中做自动去重/合并。
4. **残差拟合型验证增益**：因子头单独训练，未联合 refit；组合/新特征仍可能吃到前特征的欠拟合残差。
5. **`selection_budget` 永久 attempted**：未入选组合被写入 `_attempted_pairs`，后续轮次不再有机会验证。
6. **折叠组合碰撞**：真实数据 active 组合 98.88% 位置落在包含多 raw 值的折叠桶中。
7. **统一转移重构尚未全覆盖**：
   - `feature_discovery_probe` 已迁移；其余旧探针尚未全部迁移；
   - miner 只产生替换候选，尚未自动进入独立验证/晋升；
   - artifact 已有 before/after 快照，但底层对象仍是可变引用；
   - `TransitionStats` 与 Rule/Feature evidence 尚未合并。
8. **宏规则自动发现不足**：
   - 当前宏规则提案以显式算子 API + failure-driven repair 为主；
   - 缺少自动枚举/评分/预算选择的宏规则提议调度器；
   - 结构化文本探针仍偏合成/部分手写原子；
   - `macro_proposal_probe` 训练/测试 key 重叠，泛化证明力有限。
9. **缩放实验的公平性**：
   - 不同 train_pairs 抽样改变 test 集；
   - 需要固定 val/test 切分的统一 scaling probe 才能严格比较数据缩放；
   - 缩放实验的追加配置已纳入：e4 f6 与 e6 f2 均已结算。

---

## 5. 下一步方向（按优先级）

### P0：先修正验证与数据基础

1. **修 `selection_budget` 组合延期重试**：不要把未验证的组合永久写入 `_attempted_pairs`。
2. **等价特征/partition 去重 + 联合 refit**：
   - 检测相同或近等价的 bucket 划分；
   - 验证候选前对当前 active 特征联合重拟合，或提高因子头收敛后再测条件增益。
3. **固定切分的 scaling/validation 协议**：
   - 统一 train 扩展时保持 discovery/val/test 固定；
   - 输出 UNK/有效 token 覆盖率，避免跨词表误比较。
4. **继续处理 UNK/OOV**：全词表/分词/字符覆盖策略，避免 `<UNK>` 主导 bucket。

### P1：完成统一转移层迁移

5. 把 `feature_composition_cycle_probe`、`simple_text_curriculum_probe`、`macro_structured_text_probe/stress` 等验证/冻结循环迁入 `TransitionSession` + episode 日志。
6. 把 miner 生成的替换/组合候选接入独立验证会话；保持 candidate 状态、不自动晋升。
7. 记录 artifact 变更的更完整快照/不可变引用模型，避免 state_before 受原地修改影响。

### P2：转移学习与思考原子

8. 从统一 episode 历史中挖掘：
   - 失败/负反馈替换候选；
   - 状态条件特化/分支；
   - 成功路径顺序组合。
9. 以未来真实结果验证候选，通过 `min_confirmations`/独立折后晋升 active。
10. 让有效元转移/复合转移作为新原子进入下一层组合。

---

## 6. 约束与默认行为

- 新机制全部 opt-in，默认预测栈不变；
- 不引入任务特定特征名/固定维度/人工风险标签；
- 只有终端实际结果或独立验证结果可作为监督/信用；
- 发现时证据不能直接获得验证信用；
- 冻结评测前后 evidence 不得变化；
- 记忆/寄存器不进入 `φ`；
- `docs/node-change-plan.md` 为用户自有文档，禁止修改；
- 技术文档必须区分当前实现与目标设计。

---

## 7. 验证命令与当前测试

相关回归：

```powershell
python -m unittest tests.test_transition_kernel tests.test_contextual_symbol `
  tests.test_feature_composition_cycle_probe tests.test_context_dependency_rule_probe `
  tests.test_macro_rules tests.test_macro_proposer tests.test_macro_rule_probe `
  tests.test_macro_proposal_probe tests.test_macro_quality_probe `
  tests.test_macro_structured_text_probe tests.test_macro_structured_text_stress `
  tests.test_arch_symbol_world tests.test_arch_symbol_history_span `
  tests.test_arch_symbol_stage_conditions tests.test_arch_symbol_trace_feedback -q
```

最近一次结果为 95 tests OK；后续文档/缩放实验不改变默认代码路径。
