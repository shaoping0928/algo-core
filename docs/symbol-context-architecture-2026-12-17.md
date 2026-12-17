# 符号模型的上下文特征与长程记忆架构（2026-12-17）

本文梳理在 `SymbolWorldModel` 之上新增的可选上下文增强层、验证结果与当前边界。所有新增组件都是 opt-in；默认模型、外部动作空间和既有路径保持不变。

## 1. 当前数据流

```mermaid
flowchart TD
    T["符号流 tokens"] --> B["SymbolWorldModel\nbase logits / hidden / snapshot"]
    T --> CF["ContextFeatureModel\n后缀 n-gram + 结构特征"]
    T --> CV["ContextVectorizer\n通用哈希上下文向量"]
    B --> G["ContextGateHead\n学习式 base/context 门控"]
    CF --> G
    CV --> G
    B --> M["VerifiedLongRangeMemory\nhidden-key kNN + 验证统计"]
    M --> MG["门控记忆混合\nsimilarity / confidence threshold"]
    G --> P["预测分布"]
    MG --> P
    B --> R["ContextFusionHead\n可训练残差输出层"]
    CV --> R
    R --> P
```

`ContextualSymbolModel.generate` 在自回归生成时逐 token 组合：

1. 从 snapshot 读取基础模型分布；
2. 由 `ContextFeatureModel` 生成上下文特征专家分布；
3. 由 `ContextGateHead` 或 `ContextFusionHead` 融合；
4. 可选地用 `VerifiedLongRangeMemory` 在通过阈值时叠加记忆分布；
5. 沿用 `SymbolWorldModel.generate` 的 top-k、温度、重复惩罚和采样规则。

## 2. 核心模块

### 2.1 上下文特征

`core/arch/context_features.py`

| 组件 | 作用 |
|---|---|
| `ContextFeatureConfig` | 多阶后缀、结构扫描参数、结构特征混合权重 |
| `SuffixContextModel` | 多阶后缀计数与回退插值分布 |
| `StructuralContextModel` | 符号类别、行位置、连续重复长度等通用结构描述符计数 |
| `ContextFeatureModel` | 后缀 + 结构专家的可调混合分布 |
| `ContextVectorConfig` / `ContextVectorizer` | 将最近符号窗口、后缀、结构描述符哈希成固定维度上下文向量（供学习式门控/融合头使用） |

不使用任务名、固定字段或人工标签；类别只由符号本身和通用 Unicode/字符类别确定。

### 2.2 验证门控长程记忆

`core/arch/verified_memory.py`

| 组件 | 作用 |
|---|---|
| `VerifiedMemoryConfig` | k、温度、stride、相似度/置信度阈值、记忆混合权重 |
| `VerifiedLongRangeMemory` | 从训练流 hidden state 建立 stride 采样 kNN 记忆；检索返回 top-k 目标分布、top similarity、score gap、prediction confidence；按阈值门控混合 |

### 2.3 上下文包装器

`core/arch/contextual_symbol.py`

| 组件 | 作用 |
|---|---|
| `ContextualSymbolConfig` | 上下文特征配置、记忆配置、后融合权重 |
| `ContextualSymbolModel` | 包装基础 `SymbolWorldModel`：`fit_stream` 同时训练基础模型、上下文特征与记忆；`components` 暴露各专家概率；`predict_stream` / `evaluate_stream` / `generate` 支持各分支开关 |

### 2.4 学习式融合

`core/arch/context_fusion.py`

| 组件 | 作用 |
|---|---|
| `ContextFusionConfig` | 上下文向量、学习率、权重衰减、训练轮次和 batch |
| `ContextFusionHead` | 可训练残差输出层：`logits = base_logits + context_vector @ W + b`，零初始化保证起点等于基础模型 |
| `ContextFusionModel` | 包装 `ContextualSymbolModel`，训练融合头并支持预测/评测/生成 |

### 2.5 学习式门控

`core/arch/context_gate.py`

| 组件 | 作用 |
|---|---|
| `ContextGateConfig` | 门控特征向量、学习率、权衰、训练轮次、初始融合权重 |
| `ContextGateHead` | 标量 logistic 门控：`p = (1-g)*p_base + g*p_context`；特征包含上下文向量、base/context 熵、top-1 一致性、top-1 概率和 margin |
| `ContextGateModel` | 包装 `ContextualSymbolModel`；用独立校准集训练门控，预测/评测/生成时可选叠加记忆 |
| `build_gate_features` | 构造通用的门控元特征 |

## 3. 关键约束与不变量

- 新增组件全部 opt-in，不改变 `SymbolWorldModel` 默认实现、默认构造与既有测试；
- 门控和融合头只使用输入符号流、模型输出和通用描述符，不使用任务标签、成功条件或人工效用；
- 训练融合/门控使用下一 token 交叉熵，最终测试集冻结；
- 门控训练必须使用与模型/特征训练流分离的校准集，否则会被训练流上的特征记忆误导而严重过拟合；
- 记忆/门控阈值与混合权重只能在验证集选择，测试集只评估一次；
- 记忆读取与上下文专家都不直接修改基础模型参数或外部状态。

## 4. 实验结论（2026-12-17）

### 4.1 代码与文本生成现状

- 全项目 952 个 `.py` 文件（约 257 万 token）训练后，较长代码生成能复现局部语法和项目标识符，但整体语法结构、长程依赖和重复控制仍差；
- 仓库 Markdown 文本续写在严格清洗后输出全部为中文，但仍存在语法错误、重复和语义漂移；
- 语料替换为干净中文问答数据集后，模型能学到问答格式和常见开场白，但答案内容仍不可靠。

### 4.2 上下文特征与记忆规模实验

干净问答数据集：

| 配置 | baseline NLL / Top-1 | 后融合上下文+记忆 NLL / Top-1 |
|---|---:|---:|
| 3000 条，hidden128，vocab512，2 epochs | 3.0840 / 0.3896 | 2.9225 / 0.4330 |
| 6000 条，hidden192，vocab768，3 epochs | 2.9990 / 0.4156 | 2.8127 / 0.4622 |

- 扩大数据/参数/轮次有稳定收益；
- 上下文特征是主要收益来源，单独加记忆当前增益较小。

### 4.3 位置类型拆解

大规模实验（6000 条）上的拆解：

| 位置类型 | baseline NLL / Top-1 | 后融合上下文+记忆 NLL / Top-1 |
|---|---:|---:|
| answer_content | 3.5467 / 0.3254 | 3.3243 / 0.3822 |
| question_content | 3.1807 / 0.3768 | 2.9532 / 0.4271 |
| punct | 2.0315 / 0.5000 | 1.9816 / 0.5213 |
| format | 0.3316 / 0.9448 | 0.3339 / 0.9485 |

收益集中在内容位置，不是只来自 `问：`、`答：` 和换行格式。

### 4.4 学习式融合与门控

- **残差融合头**（32 维哈希向量 + 线性残差，冻结基础模型）：
  - 测试 NLL 2.9932 / Top-1 0.4189，相比 baseline 只有微弱改善；
  - 远低于固定后融合上下文模型（2.8253 / 0.4608）；
  - 说明低维哈希线性残差不是有效的上下文注入方式。
- **学习式门控**（使用独立校准集训练）：
  - 与固定后融合接近，略好于固定后融合的 Top-1；
  - 在 3000 条 / hidden192 / vocab768 / 3 epochs 的小规模复测中：
    - baseline `3.2064 / 0.3890`
    - 后融合上下文+记忆 `3.0431 / 0.4265`
    - 学习门控 `3.0458 / 0.4280`
    - 学习门控+记忆 `3.0366 / 0.4287`
  - 首次在训练流上直接训练门控时出现严重过拟合（NLL 退化到 3.57），改为独立 500 条校准集后恢复。

### 4.5 记忆诊断

- 大规模测试集上 hidden-key kNN 的 top similarity 平均约 0.713，阈值 0.5 时门控激活率 100%，缺少有区分度的过滤；
- 记忆单独使用时 NLL/Top-1 改善有限；
- 记忆相似度分布和检索精度仍需进一步诊断与改进。

### 4.6 诊断结果（`probes/context_diagnostics.py`）

小规模快速诊断配置：训练 1,600 条、门控校准 400 条、验证 300 条、测试 300 条；`vocab=512, hidden=128, epochs=2`。

| 方法 | NLL | Top-1 |
|---|---:|---:|
| baseline | 3.2335 | 0.3740 |
| context_raw | 3.7548 | 0.3816 |
| context_calibrated（ε=0.1 平滑） | 3.6241 | 0.3816 |
| posthoc_raw_context | 3.1164 | 0.3997 |
| posthoc_calibrated_context | 3.1257 | 0.3988 |
| learned_gate | **3.1114** | **0.4042** |

1. **上下文特征校准**：验证集选出的平滑系数 ε=0.1 将上下文专家单独 NLL 从 3.7548 降到 3.6241，但对后融合没有额外收益（3.1164→3.1257），说明固定后融合已经部分吸收了过度自信。
2. **学习式门控确实学到了有用信号**：
   - 测试集 gate 均值 0.258、标准差 0.052、范围 0.118–0.404；
   - gate 与“上下文专家相对基础模型的真实 log-prob 增益”的相关系数为 **0.507**；
   - gate 低区间 `[0,0.2)` 平均上下文增益 -0.242，上下文更好比例 11.6%；`[0.2,0.4)` 平均增益 +0.0099，更好比例 41.3%；
   - 门控偏向内容位置且整体保守（大多在 0.2–0.4）。
3. **hidden-key kNN 记忆当前精度不足**：
   - memory top-1 0.3295，低于基础模型 top-1 0.3740；top-5 仅为 0.4811；
   - 平均相似度 0.767、中位数 0.760，相似度分布偏平；
   - 阈值 0.5 时门控激活率 **99.96%**，几乎没有过滤作用；
   - 按相似度分桶：0.5–0.9 各桶记忆平均增益均为负；只有相似度 ≥0.9 的 1,797 个位置略正（gain +0.0106，memory top-1 0.632 vs base 0.617）；
   - 说明当前记忆键/检索需要多键、校准和严格验证，而不是继续用低阈值全量混合。
4. **内容收益仍成立**：
   - learned_gate 相对 baseline：answer_content NLL 3.9386→3.7729，Top-1 0.2554→0.2956；question_content NLL 3.4307→3.2994，Top-1 0.3302→0.3659；format 基本不变。

## 5. 当前遗留问题

1. **上下文特征仍是局部/结构特征**：后缀 n-gram + 结构描述符不能表达长程语义、实体绑定或复杂句法。
2. **学习式融合/门控尚未显著超过固定后融合**：需要更稳的校准、更丰富的上下文特征或真正的联合隐藏层训练。
3. **长程记忆精度不足**：hidden-key kNN 相似度分布偏平，阈值门控区分力弱；缺少多键检索、精确指针和候选验证。
4. **生成质量未同步改善**：next-token 概率指标改善尚未转化为长文本/代码/问答生成可用性。
5. **实验代码与核心边界**：部分实验逻辑仍留在 probes，需继续下沉/统一并补充回归测试。
6. **内存与扩展性**：整段概率数组 O(n×V) 占用大，后续需分块/流式实现。
7. **宏规则层尚未接入**：macro-rule/pointer 记忆和当前 SymbolWorldModel 上下文层仍是两套路径。

## 6. 代码与测试索引

```text
core/arch/
  context_features.py      ContextFeatureConfig / ContextFeatureModel
                           SuffixContextModel / StructuralContextModel
                           ContextVectorConfig / ContextVectorizer
  verified_memory.py       VerifiedMemoryConfig / VerifiedLongRangeMemory
  contextual_symbol.py     ContextualSymbolConfig / ContextualSymbolModel
  context_fusion.py        ContextFusionConfig / ContextFusionHead / ContextFusionModel
  context_gate.py          ContextGateConfig / ContextGateHead / ContextGateModel
  context_feature_library.py
                           ContextFeatureNode / ContextFeatureEvidence
                           ContextFeatureLibrary / FeatureProfile / FeatureProfiler
  feature_factors.py       FeatureFactorConfig / SparseFeatureFactorHead
  __init__.py              公共导出

probes/
  memory_code_knn.py
  memory_code_completion.py
  code_generation_probe.py
  memory_text_knn.py
  text_generation_probe.py
  dialogue_generation_probe.py
  contextual_symbol_probe.py
  context_memory_experiment.py
  context_fusion_probe.py
  context_gate_probe.py
  context_diagnostics.py
  deep_feature_growth_probe.py
  memory_precision_probe.py
  rule_content_diagnostic.py
  context_dependency_rule_probe.py

tests/
  test_contextual_symbol.py
  test_arch_symbol_world.py
  test_arch_symbol_history_span.py
  test_arch_symbol_stage_conditions.py
  test_arch_symbol_trace_feedback.py
```

## 7. 下一阶段建议

1. 已完成校准/记忆检索诊断（见 4.6）；下一步针对诊断结果调整实现：
   - 上下文特征继续作为内容修正主力，不单独替换基础模型；
   - 学习式门控保留独立校准集与保守初始化，进一步评估其相对固定后融合的稳定性；
2. 将上下文特征真正接入隐藏状态或联合训练路径，而不仅是输出端后融合；
3. 长程记忆升级为多键（hidden + 内容窗口 + 后缀指针 + 结构描述符）+ 相似度校准 + 验证门控，当前 hidden-key 记忆只在相似度 ≥0.9 的少量位置略正；
4. 在生成任务上做角色级质量评估，而不只看 teacher-forced NLL/Top-1；
5. 保持默认路径不变、opt-in、自监督和冻结评测不变量。

## 8. 代码评审与加固（2026-12-17）

只读子 agent 代码评审已返回，主要结论：默认路径与 opt-in 边界基本保持，任务无关与自监督目标基本满足；但发现若干正确性、内存与实验设计问题。本轮已修复以下高优先级项：

- `StructuralContextModel.distribution` 无计数时也保证归一化（支持任意 `structural_alpha`）；
- 位置越界/负位置在上下文分布和向量器中统一抛 `ValueError`；
- `ContextualSymbolConfig` 增加类型校验；`ContextualSymbolModel.reconfigure` 统一同步 wrapper/context/suffix/structural/memory 配置；
- `ContextualSymbolModel`、`ContextFusionModel`、`ContextGateModel` 的公共预测入口先统一 `normalize_ids`，避免 OOV/越界 ID 导致模型与上下文特征处理不同序列；
- `fit_context` 改为 hidden-only 流式读取，不再为取 hidden 而计算整段概率；`_softmax` 统一使用 `symbol_world._softmax`，空 prompt 显式拒绝；
- `ContextGateModel.fit_stream` 现在强制要求独立 `gate_tokens`，不再默认在同一训练流上拟合门控；`ContextGateConfig.weight_decay` 默认对齐为 `5e-3`；
- 宏规则执行器捕获原子规则异常并转为失败原因；嵌套宏保留子规则 sources；`settle` 对 `(rule_id, version)` 去重，避免嵌套子宏在同一事实上重复计分；
- 诊断探针修复 role mask 未与 valid 相交、top-5 硬编码和配置同步；融合/门控探针恢复 `memory.config`，避免后融合生成误用融合门控；
- 导出 `rule_interface`，并补充了相关回归测试。

评审指出、当前仍保留为后续改造项的问题：

1. **全量 `O(n×V)` 概率数组仍存在**：`ContextFeatureModel.separate_probabilities`、`components`、`fit_gate`、`ContextFusionHead.fit` 等仍会物化整段概率/特征矩阵；需要分块流式 API 和分块一致性测试。
2. **宏规则证据与接口仍有遗留问题**：shadow 规则信用、冲突记录范围、zero-gain 的均值/validated 口径、失败计数未进入评分、merge 晋升条件、条件签名 `id(condition)`、`split` 事务性、原子规则 `retire`、`RuleBinding` 可变 dict、step 输入/输出契约校验。
3. **生成采样逻辑重复且边界需统一**：三个包装器各自复制采样循环，需要共享采样 helper、参数有限性校验、UNK/零概率兜底和 disabled 模式等价比对。
4. **探针重复实现与实验泄漏**：`context_memory_experiment.py` 仍复制核心实现；探针之间存在交叉 import；宏规则探针存在 train/test key 重叠；结构化文本探针冻结记忆包含测试记录；需要统一下沉与明确协议。
5. **默认门控偏松**：`VerifiedMemoryConfig` 默认 `similarity_threshold=0.5, weight=0.1` 在诊断中几乎总是激活，建议默认关闭或要求显式校准。
6. **探索性诊断边界**：`context_diagnostics.py` 在测试集上做 gate 相关性/分桶分析仅用于探索解释，不作为确认性结论。

## 9. 第一版深层特征生长切片（2026-12-17）

新增核心：

- `core/arch/context_feature_library.py`
  - `ContextFeatureNode`：特征 id / 版本 / level / kind / params / status（candidate/active/shadow/retired）/ evidence / metadata；
  - `ContextFeatureEvidence`：经历次评估、验证增益、均值、拒绝次数、验证 token 数；
  - `ContextFeatureLibrary`：有界注册、版本、候选/active 状态和验证驱动晋升；
  - `FeatureProfile` / `FeatureProfiler`：将符号流转换为每个预测位置的稀疏特征桶；
  - 第一版通用特征原语：`symbol_offset`、`segment_start`、`segment_length`、`symbol_recency`。
- `core/arch/feature_factors.py`
  - `SparseFeatureFactorHead`：对单个特征候选学习一个稀疏 logit 残差表；
  - 零初始化，保证加入前等价于当前模型；
  - 只在验证集上比较加入前后 NLL，通过 `ContextFeatureLibrary.record_validation` 决定是否晋升。
- `probes/deep_feature_growth_probe.py`
  - 按候选顺序训练特征因子、验证后贪心晋升、冻结测试。

首版实验（训练 1600 条、验证/测试各 300 条；vocab=512, hidden=128, epochs=2）：

| 候选特征 | 验证 NLL 增益 | 状态 |
|---|---:|---|
| `deep_offset_8` | +0.00201 | active |
| `deep_offset_16` | -0.00046 | candidate（未晋升） |
| `deep_offset_32` | -0.00163 | candidate（未晋升） |
| `segment_start` | +0.00854 | active |
| `segment_length` | +0.00208 | active |
| `symbol_recency` | +0.00275 | active |

冻结测试：

| 方法 | NLL | Top-1 |
|---|---:|---:|
| baseline | 3.3136 | 0.3565 |
| shallow context | 3.1895 | 0.3819 |
| deep features only | 3.2988 | 0.3602 |
| **deep + shallow context** | **3.1795** | **0.3851** |

结论：

- 特征库/画像/验证晋升/因子预测机制已经跑通；
- 4/6 候选在验证集上晋升，两个更远 offset 被拒绝；
- 深层特征单独有小幅收益，叠加浅层上下文特征后额外降低 NLL、提升 Top-1；
- 目前增益仍然很小（相对 shallow context 约 NLL -0.3%、Top-1 +0.3 个百分点），并且主要来自片段/结构/重复特征；
- 说明需要继续增加真正的多尺度片段摘要、结构绑定和记忆画像特征，并扩大验证规模。

### 9.1 特征种类与组合扩展

后续扩展了 `FeatureProfiler` / `ContextFeatureLibrary`：

- `window_diversity`：最近窗口内不同符号数桶（通用多样性/新颖度）；
- `segment_dominant`：当前片段主导符号；
- `suffix_recency`：最近后缀模式再次出现的距离桶（通用模式绑定）；
- `pair_compose`：组合两个已注册父特征，精确笛卡尔桶（限制最大桶数，层级必须高于父特征）；
- `SparseFeatureFactorHead` 改为按活跃桶稀疏更新 Adam，避免大桶表的全量矩阵更新。

新增候选实验结果（同一 1600/300/300 划分）：

| 候选特征 | 验证 NLL 增益 | 状态 |
|---|---:|---|
| `deep_offset_8` | +0.00171 | active |
| `deep_offset_16` | -0.00114 | candidate |
| `deep_offset_32` | -0.00249 | candidate |
| `segment_start` | +0.00847 | active |
| `segment_length` | +0.00207 | active |
| `symbol_recency` | +0.00275 | active |
| `window_diversity_32` | -0.00075 | candidate |
| `segment_dominant` | +0.00198 | active |
| `suffix_recency_2` | +0.00065 | active |
| `compose_length_recency` | +0.00015 | active |

冻结测试：

| 方法 | NLL | Top-1 |
|---|---:|---:|
| baseline | 3.3136 | 0.3565 |
| shallow context | 3.1895 | 0.3819 |
| deep features only | 3.2962 | 0.3612 |
| **deep + shallow context** | **3.1784** | **0.3858** |

说明：

- 增加 `promotion_relative_gain`（默认 1e-4）后重新评估：`compose_length_recency` 的验证增益 +0.00015 但相对增益约 4.47e-5，未达到相对门槛，不再晋升；
- 再增加 2 折验证（`min_validations=2`）后：`suffix_recency_2` 因一折为负不再晋升，最终 5/10 晋升（`deep_offset_8`、`segment_start`、`segment_length`、`symbol_recency`、`segment_dominant`），5/10 保持 candidate；
- 对应冻结测试（2 折门槛）：shallow context 3.1895 / 0.3819 → deep + shallow context 3.1787 / 0.3849（NLL -0.0108，Top-1 +0.30 个百分点）；
- 特征收益仍以片段/结构/重复类特征为主，长距离 offset、窗口多样性、suffix_recency 与组合特征未通过验证；
- 多折和相对增益门槛已能抑制噪声晋升；多种子统计显著性与生命周期自动退休仍需后续补齐。

### 9.2 记忆 key 校准实验

`VerifiedMemoryConfig` 新增可选 `center_keys`、`whiten_keys`、`whitening_ridge`，在构建 hidden-key 记忆时对训练 key 做中心化或正则化白化，并在检索时对 query 做同一变换。默认关闭以保持既有行为。

使用 `probes/memory_precision_probe.py`（训练 1600 条、验证/测试各 300 条；`vocab=512, hidden=128, epochs=2`）：

| 变体 | 验证 memory top-1 | 测试 memory top-5 | 测试平均相似度 | 阈值 0.5 激活率 | 测试 gated NLL / Top-1 |
|---|---:|---:|---:|---:|---:|
| raw | 0.3132 | 0.4643 | 0.7682 | 0.9997 | 3.2976 / 0.3580 |
| centered | 0.3124 | 0.4633 | 0.7371 | 0.9933 | 3.2968 / 0.3583 |
| whitened | 0.3089 | 0.4531 | 0.6578 | 0.9137 | 3.2965 / 0.3582 |

- baseline 测试 NLL/Top1：3.3136 / 0.3565；
- 中心化/白化降低了相似度均值与门控激活率（激活率从 0.9997 降到 0.9137），验证了相似度偏平的问题部分来自 hidden key 分布；
- 门控混合 NLL 有小幅改善，但 memory top-1/top-5 本身没有提升，说明单靠线性 key 变换不足以解决长程记忆精度；
- 下一步仍需多键检索（内容窗口/结构/深层特征画像）和候选一致性验证。

## 10. 规则与特征内容诊断（2026-12-17）

新增 `probes/rule_content_diagnostic.py`，直接检查实际提议出的规则/特征内容，而不是只看聚合指标。

### 10.1 宏规则实际内容

`macro_proposal_probe` 提议出的规则内容：

```text
slots: key(kind=ref)
steps:
  s1: lookup_r1(key) -> s1.value
  s2: lookup_r2(s1.value) -> value
outputs: value
condition: 无
profile: 1 个初始画像
metadata: operator=chain, sources=(lookup_r1, lookup_r2)
```

- 内容实质是把两个已经写好并几乎直接返回答案的原子规则按接口连线；
- 没有条件、候选谓词、反例或竞争规则内容；
- 在线记录为 `key-0/key-1`，冻结探针仍查询相同 key 集合，存在训练/测试 key 重叠。

### 10.2 深层特征实际内容

在 300 条干净问答样本上统计每个特征的桶内容、角色纯度与角色互信息：

| 特征 | 唯一桶 | 最大桶占比 | 最大桶主导角色/纯度 | 角色互信息 | 诊断 |
|---|---:|---:|---|---:|---|
| `segment_start` | 8 | 67.9% | `answer_content` / 0.867 | **0.547** | 基本等价于“当前在问句/答句行”的格式角色标记 |
| `segment_length` | 5 | 32.6% | `answer_content` / 0.832 | 0.161 | 行内位置/长度代理 |
| `segment_dominant` | 85 | 75.0% | `answer_content` / 0.661 | 0.119 | 大量落在桶 1（`<UNK>`/默认主导），内容退化 |
| `deep_offset_8` | 513 | 16.8% | `answer_content` / 0.620 | 0.094 | 稀疏历史符号身份，包含较多 UNK |
| `symbol_recency` | 7 | 51.7% | `answer_content` / 0.554 | 0.036 | 多为“未在窗口内重复”的边界桶 |
| `window_diversity_32` | 7 | 54.8% | `answer_content` / 0.531 | 0.011 | 文本多样性信号弱，未通过验证 |
| `suffix_recency_2` | 8 | 76.6% | `answer_content` / 0.594 | 0.047 | 多为边界桶，单折有效但多折不稳 |

结论：

- 当前被验证晋升的深层特征中，`segment_start` 的收益主要来自**问答行角色标记**，不是深层语义；
- `segment_length`、`segment_dominant`、`symbol_recency` 也主要是位置、行结构、UNK/重复边界统计；
- 尚无证据表明当前特征表达了可复用的条件、关系或实体绑定；
- 探针场景（单轮问答，答案知识不在输入上下文中）本身缺乏长程上下文依赖，导致深层特征只能拟合格式和局部结构；
- 当前宏规则探针则因原子操作直接编码 oracle 关系，规则内容退化为接口连线。

### 10.3 修正方向

1. 换到上下文依赖真正影响答案的场景（多轮对话事实、上下文指代、多跳记录、代码符号绑定、含干扰/歧义的文本）；
2. 原子操作只做通用读取/指向，不把最终语义解析写死在原子规则里；
3. 提议器输出完整可读规则 DSL、触发失败、条件、绑定、正反例和激活样本；
4. 深层特征晋升前检查桶内容、角色纯度、UNK/边界占比与条件增量，拒绝格式代理；
5. 以内容位置的条件增益、反例率和跨绑定迁移作为核心指标，而非仅总体 NLL。

### 10.4 修正方向后的验证

1. **上下文依赖的两跳事实规则**  
   `probes/context_dependency_rule_probe.py` 中每个 episode 提供自己的原始 token 事实：

   ```text
   fact s0 = m0 . fact m0 = a0 . fact distractor = noise .
   ```

   原子操作 `lookup_fact` 只扫描当前上下文；`MacroRuleProposer.chain` 自动组合两次相同原子操作：

   ```text
   slots: subject
   s1: lookup_fact(subject) -> s1.value
   s2: lookup_fact(s1.value) -> value
   outputs: value
   ```

   结果：
   - 候选 2 次在线独立验证后晋升 `active`；
   - 冻结测试使用 6 个未见 subject/intermediate/answer 绑定，宏规则 6/6 = 1.0；
   - 单步 `lookup_fact` 只得到中间值，命中 0/6；
   - 冻结前后证据不变；
   - 歧义事实 `ambiguous_fact` 在 `s1` 失败并回退 `fallback`；缺失第二跳 `missing_fact` 在 `s2` 失败并回退 `fallback`，均写入失败日志。

2. **特征内容有效性门控**  
   `FeatureProfiler.audit` 返回桶数、最大桶占比、归一化熵；`deep_feature_growth_probe` 对候选计算角色互信息，超过 `max_role_proxy_mi=0.25` 直接以 `role_proxy` 拒绝。
   - `segment_start` 的角色互信息约 0.548，已不再晋升；
   - 剩余 4/10 特征通过：`deep_offset_8`、`segment_length`、`symbol_recency`、`segment_dominant`；
   - 冻结测试：shallow context 3.1895 / 0.3819 → deep + shallow 3.1841 / 0.3841，收益变小但更可信，不再包含明显的问答行角色代理。

### 10.5 自动特征发现与组合提议引擎

新增核心：

```text
core/arch/feature_proposal.py
  FeatureProposalConfig
  FeatureProposal
  FeatureProposalEngine
```

`FeatureProposalEngine` 的职责是：代码只提供原始算子和参数域，系统负责扫描、组合、提议、验证结算、记录、复用和再组合。

1. 自动扫描受限参数域：
   - `offset_scan`：默认偏移 1..max_offset；`include_zero_offset=True`（默认关闭）时加入 offset 0（直接前一 token 上下文）；
   - `window_scan`：窗口 (8,16,32,64)；
   - `structure_scan`：segment_start / segment_length / symbol_recency / segment_dominant / suffix_recency；
2. 用训练流 bucket→next-token 平滑分布、在验证流计算 next-token 似然增益作为 discovery score（合成机制探针另外拆分了 discovery 与 promotion 验证流）；
3. 按 score 排序，预算内选 top proposals 注册到 `ContextFeatureLibrary`，node.metadata 记录 `proposed_by / trigger / parents / discovery_score / discovery_rank`；
   - 未入选者明确记录 `status=not_selected, rejection_reason=selection_budget`；
4. 自动组合 active 特征：
   - `pair_compose` 是代码提供的通用组合算子，支持 `mode=product` 与 `mode=folded`；
   - `folded` 把左右桶笛卡尔积折叠到 `max_bucket_count` 内（`combined % min(product,max)`），避免大桶特征永远无法参与组合；
   - 节点 metadata 记录 `composition_round / composition_depth / composition_mode / raw_bucket_count / expression / ancestor_keys`；
   - 已尝试的特征对、祖先-后代关系不会重复组合，并在 `composition_decisions` 中记录 `already_attempted / ancestor_relation`；
   - 被用作组合父节点的特征会记录 `reuse_as_parent` 与 `reuse_count`；
5. `run_composition_rounds()` 迭代执行：
   - 每轮从 `library.active_nodes()`（包含已晋升的组合特征）重新生成组合；
   - 调用验证回调进行多折验证，晋升的 active 特征进入下一轮继续被复用、再组合；
   - 无新组合候选、无晋升或达到轮数上限时停止，并记录 `stopped_reason`；
   - 所有历史保留在 `engine.history`、`engine.composition_decisions` 和 `library.nodes()`。

新增诊断探针 `probes/feature_discovery_probe.py` 输出：

- `stages.1_scan`：按 operator 汇总候选数、正分候选数、入选数、最佳特征与分数；完整候选列表见 `primitive_proposals`；
- `stages.2_register_and_validate`：selected / promoted_active / rejected（含拒绝原因与多折增益）/ not_selected；
- `stages.3_composition_rounds`：每轮 `active_before / decisions / proposals / assessed / active_after / promoted / stopped_reason`；
- `stages.4_composition_decisions`：所有组合决策，含原始桶数、折叠后桶数、表达式、跳过/拒绝原因；
- `stages.5_frozen_registry`：完整库内容，含 key / level / status / bucket_count / expression / params / evidence / metadata（含 reuse_count）；
- 每条 proposal 的 operator / trigger / parents / params / expression / bucket_count / discovery score / 排名 / selected / 状态 / 拒绝原因 / 注册 metadata；
- selected 候选的 bucket content audit（桶分布、最大占比、熵、角色互信息）与 `content_samples`（实际上下文位置、桶、下一 token）；
- 多折验证增益。

#### 真实问答数据运行结果（`feature_discovery_probe_v3`，folded 组合）

- 扫描：41 个原语候选；入选 6 个，晋升 active 3 个（`segment_length`、`segment_dominant`、`symbol_recency`）；
- 验证拒绝：`segment_start`（role MI 0.548 → `role_proxy`）、`suffix_recency_2` 和 `window_diversity_64`（多折不稳）；
- offset_scan 1..32 discovery score 全部为负，未选入验证；
- 组合第 1 轮：
  - `pair_folded(segment_dominant, segment_length)`：1024 桶，folds [+0.00165, -0.00046] → 拒绝； 
  - `pair_folded(segment_dominant, symbol_recency)`：1024 桶，folds [+0.00054, +0.00010]，未达到相对/多折门控 → 拒绝；
  - `pair_folded(segment_length, symbol_recency)`：35 桶，discovery rank 3，未入选验证（`selection_budget`）；
  - 无组合晋升，停止原因 `no_promoted_compositions`；
- 冻结测试：
  - baseline 3.3136 / 0.3565；
  - shallow context 3.1895 / 0.3819；
  - deep features 3.3018 / 0.3605；
  - deep + shallow context 3.1832 / 0.3847。

#### 受控自监督机制探针（`probes/feature_composition_cycle_probe.py`）

用只依赖原始 token 的三阶 Markov 流（含主效应、二阶交互和三阶交互），代码只提供 `symbol_offset` 等原始算子，系统自动完成扫描/提议/验证/记录/复用/再组合：

- 原语晋升 active：`suffix_recency_2`、`symbol_recency`、`offset_scan_2`；
- 组合第 1 轮晋升 2 个 active：
  - `pair_folded(offset_scan_2, suffix_recency_2)`，folds [+0.0416, +0.0426]；
  - `pair_folded(offset_scan_2, symbol_recency)`，folds [+0.0053, +0.0069]；
  - 同时验证并拒绝 `pair_folded(suffix_recency_2, symbol_recency)`；
- 组合第 2 轮系统复用第 1 轮晋升的组合特征作为父节点再组合：
  - 晋升 `pair_folded(pair_folded(offset_scan_2, suffix_recency_2), pair_folded(offset_scan_2, symbol_recency))`（depth 2，active），folds [+0.00025, +0.00122]；
- 组合第 3 轮无新候选，停止 `no_new_composition_candidates`；
- 冻结测试：base uniform 1.3863 / Top-1 0.0 → deep features 0.2554 / 0.8940。

这是控制条件下的机制诊断：证明“代码提供原始算子，系统组合/提议/验证/记录/复用/再组合”的闭环真实可运行，不代表在真实文本上发现了语义特征。

诊断现有的局限仍然明确：

- 原始算子族由代码固定（这是设计前提，不是问题）；真正未解决的是在真实任务上发现可验证增益、可跨上下文复用的组合；
- 真实问答数据上折叠组合均未通过多折门控，当前收益主要来自原语局部统计特征；
- `feature_discovery_probe` 的 discovery score 与晋升验证仍共用同一 val，合成机制探针已拆分为 discovery/val；真实探针后续也需拆分以避免选择偏差；
- 折叠组合存在桶碰撞，`pair_compose` 仍是浅层桶拼接，不是语义关系/条件绑定表示；
- 因此当前完成的是“可运行、可审查的自动发现与迭代组合系统”，不是“真实语义特征/规则发现已解决”。

### 10.6 真实数据流程诊断（2026-12-17，修复前）

新增 `probes/real_data_process_diagnostic.py`，对 `feature_discovery_probe_v3` 的实际数据切分、发现评分、验证、组合和注册表做复盘；10.7 给出修复后的结果。

#### 10.6.1 数据切分与词表过程

- 全量干净数据：274,111 个有效问答对、37 条坏行、18,960,070 字符、4,822 个唯一字符；
- 探针只抽 2,200 对：train 1,600 / val 300 / test 300；
- 格式化后字符数：train 110,228 / val 20,751 / test 21,689；
- 词表只在 train 上取 top 511 + `<UNK>`，对全量语料覆盖 82.37%；
- UNK 率：
  - train 17.50%，val 18.59%，test 18.43%；
  - question 13.43% / 14.18% / 14.26%，answer 19.48% / 20.78% / 20.32%；
  - val 有 298/300 条含 UNK，test 300/300 条含 UNK；
- 答案平均长度约 43 字，问题约 20 字；
- 因为所有 OOV 字符都折叠为同一个 token 0，`segment_dominant` 的 top bucket 1（主导 token 为 `<UNK>`）覆盖 **73.61%** 位置，归一化熵仅 0.212；这是当前“深层特征”退化为 UNK/长度/格式代理的直接原因。

#### 10.6.2 发现评分过程的问题

- 原语扫描 41 个候选：
  - `structure_scan` 5 个，score 0.0659–0.2382，全部入选；
  - `window_scan` 4 个，score -0.0151–0.0200，1 个入选；
  - `offset_scan` 32 个，score **全部为负**，范围 -0.1092 到 -1.6825，0 个入选；
- 选中的 6 个中 5 个进入因子验证，`discovery_score` 与平均验证增益（这 5 个）Pearson 相关 0.964；在低基数结构特征上排序一致；
- 但高基数 offset 被评分公式系统性压死。固定平滑 `smoothing=0.5` 时，offset_1/2/8 的发现分数为 -0.109 / -0.698 / -1.456；同一数据上：
  - `smoothing=5`：offset_1 +0.368，offset_2 -0.123；
  - `smoothing=50`：offset_1 +0.718，offset_2 +0.330，offset_4 -0.023；
  - `smoothing=500`：offset_1 +0.672，offset_2 +0.402，offset_4 +0.156，offset_8 +0.041；
- 这说明当前 discovery score 的 bucket→next-token 查表模型对 513 桶的稀疏偏移特征存在严重低估；`offset_scan` 从未进入因子头验证，尽管此前因子头实验曾让 `deep_offset_8` 通过；
- 另外 `segment_start` 被 role MI 0.548 正确拒绝为 `role_proxy`，但现有门控没有检查“最大桶为 UNK/默认桶且占比过高”的情况，因此 `segment_dominant` 以 73.6% UNK 桶继续 active。

#### 10.6.3 组合过程

- 组合前 active：`segment_dominant@1`（513 桶）、`segment_length@1`（5 桶）、`symbol_recency@1`（7 桶）；
- 第 1 轮 3 对：
  - `pair_folded(segment_dominant, segment_length)`：原始 2565 → 1024 桶，score 0.2093 rank 1，folds [+0.00165, -0.00046] → 拒绝；
  - `pair_folded(segment_dominant, symbol_recency)`：原始 3591 → 1024 桶，score 0.1081 rank 2，folds [+0.00054, +0.00010] → 拒绝（相对增益不足）；
  - `pair_folded(segment_length, symbol_recency)`：原始/折叠均 35 桶，score 0.0971 rank 3 → `selection_budget` 未入选验证；
- 本轮无晋升，停止 `no_promoted_compositions`；真实数据只跑了 1 个组合轮次，没有 active 组合可供复用/再组合；
- 每个 active 原语 `reuse_count=2`，但复用只停留在“作为父节点被提议”；没有进入下一层再组合；
- 问题：两个 1024 桶折叠组合因为发现评分较高占满了 `max_compositions=2`，把唯一的紧凑 35 桶组合挡在验证之外；而两个大桶组合在因子验证中均失败。说明组合选择需要桶成本/验证可行性感知，而不是只看查表 discovery score。

#### 10.6.4 冻结测试与结论

| 模型 | NLL | Top-1 |
|---|---:|---:|
| baseline | 3.3136 | 0.3565 |
| shallow_context | 3.1895 | 0.3819 |
| deep_features | 3.3018 | 0.3605 |
| deep_plus_shallow | 3.1832 | 0.3847 |

按角色看，`answer_content`：

- baseline 4.0021 / 0.2391；
- deep features 3.9910 / 0.2428；
- shallow context 3.8280 / 0.2731；
- deep + shallow 3.8225 / 0.2761。

结论：真实数据上当前深层特征只带来很小增益，且内容上仍偏向长度、格式、UNK 主导与局部重复统计；组合环节因发现评分偏差 + 桶预算选择问题未产生任何 active 组合。

建议优先修复：

1. 词表/UNK 过程：扩大词表或改变 OOV 表示，避免单个 `<UNK>` 符号主导 segment 统计；
2. discovery score 改成基数感知/与因子头一致的评分，或对 offset 等高基数算子保底送入验证；
3. 内容门控增加 UNK/最大桶占比/低熵检查；
4. 组合选择做成本感知或按桶数分层保底，并考虑因子化组合而不是 1024 桶查表；
5. `feature_discovery_probe` 拆分 discovery 与 promotion 验证流，消除选择偏差。

### 10.7 修复后真实数据流程（2026-12-17）

已落地的修复：

1. `FeatureProposalConfig.adaptive_smoothing=True`：discovery score 的有效平滑改为 `smoothing * max(1, vocab / 8)`，避免 0.5 的总伪计数压死 513 桶 offset 特征；
2. `FeatureContentGate`：同时检查 role MI、归一化桶熵、最大桶占比；默认 `max_role_mi=0.25, min_normalized_entropy=0.25, max_top_bucket_share=0.8`；
3. `FeatureProposalConfig.reserve_exact_composition=True`：组合选择时优先保留 `raw_bucket_count <= max_bucket_count` 的紧凑精确组合，并在节点 metadata 记录 `selection_policy`；
4. `feature_discovery_probe` 新增独立 `discovery_pairs=200` 流，discovery score 只在该流上计算，val 300 条只用于多折晋升验证；
5. `feature_discovery_probe` 接入内容门控和自适应平滑，结果写入 `feature_discovery_probe_v4`。
6. `FeatureProposalConfig.include_zero_offset`（默认 `False`，opt-in）：简易句子课程探针显式开启以补上 `offset_scan_0` 直接前词上下文；与 `val_combo` 泛化验证流的组合结果见 `docs/simple-sentence-curriculum-design-2026-12-17.md`。

#### 10.7.1 原语发现与验证变化

```text
offset_scan:
  32 个候选中 3 个正分，2 个入选
  offset_scan_1  score=0.7090  -> active  folds [+0.03845, +0.03976]
  offset_scan_2  score=0.2994  -> active  folds [+0.01497, +0.01772]

segment_length score=0.2402 -> active  folds [+0.00406, +0.00390]
segment_start  score=0.2181 -> 拒绝 role_proxy（role MI 0.548）
segment_dominant score=0.2001 -> 拒绝 low_bucket_entropy（top bucket 占 0.736，归一化熵 0.212）
suffix_recency_2 score=0.0955 -> 拒绝（folds [-0.00049, +0.00261]）
```

#### 10.7.2 组合、复用、再组合变化

第 1 轮：

```text
pair_folded(offset_scan_1, segment_length)
  score=0.5626 rank=1
  status=candidate，拒绝 role_proxy（audit role MI 0.2966）

pair_folded(offset_scan_2, segment_length)
  score=0.2930 rank=2，1024 桶
  status=active，folds [+0.00519, +0.00392]

pair_folded(offset_scan_1, offset_scan_2)
  score=0.2561 rank=3
  未入选 selection_budget
```

第 2 轮系统复用第 1 轮 active 组合特征再组合：

```text
pair_folded(pair_folded(offset_scan_2, segment_length), offset_scan_1)
  composition_depth=2，1024 桶
  status=active，folds [+0.00497, +0.00535]
```

同时记录到：

- 父子包含关系被跳过：`ancestor_relation`
- 已尝试组合对不再重复：`already_attempted`
- 第 3 轮无新候选：`no_new_composition_candidates`

#### 10.7.3 冻结测试

```text
baseline           NLL 3.2791 / Top-1 0.3687
shallow_context    NLL 3.1610 / Top-1 0.3930
deep_features      NLL 3.2048 / Top-1 0.3851
deep_plus_shallow  NLL 3.1194 / Top-1 0.4020
```

（v4 因新增 200 条 discovery 样本，验证/测试切分与 v3 不同，不能逐项直接对比。）

#### 10.7.4 词表扩大实验

另用 `--vocab 1024` 跑了一次：

```text
offset_scan_1  拒绝 role_proxy
offset_scan_2  active，folds [+0.01988, +0.02079]
segment_length active，folds [+0.00514, +0.00472]
segment_dominant 拒绝（folds [-0.00033, +0.00199]）
suffix_recency_2 拒绝 top_bucket_collapse
```

组合仅 `pair_folded(offset_scan_2, segment_length)` active，之后无新候选（`no_new_composition_candidates`），没有出现 depth 2 复用。说明扩大词表本身不等于更好；当前默认仍保留 512 词表，词表/OOV 表征问题仍未彻底解决。

#### 10.7.5 仍存在的问题

- 真实数据仍有约 18% UNK，OOV 折叠成单一 token 对特征内容的影响仍在；
- 1024 桶折叠组合仍依赖哈希碰撞，`deep_features` 单独仍弱于 `shallow_context`，收益主要来自 `deep + shallow` 叠加；
- 内容门控目前基于桶分布统计，会拒绝低熵/高集中桶，但也可能拒绝稀疏但有用的特征，需要继续校准；
- 当前真实数据场景仍是单轮问答，答案知识不在 prompt 上下文中；下一步仍应结合真正依赖上下文的数据评估组合/复用价值。

### 10.8 简单高重复文本课程诊断（2026-12-17，尺寸惩罚前）

新增 `probes/simple_text_curriculum_probe.py`，从最简文本逐步增加复杂度：

```text
constant_a       "aaaa..."        周期 1
alternating_ab   "abab..."        周期 2
cycle_abc        "abcabc..."      周期 3
run_aaab         "aaab..."        周期 4
run_aaabbb       "aaabbb..."      周期 6
repeated_qa_simple  "问：你好\n答：你好\n" 周期 10
repeated_qa_two     两个短问答模板交替，周期 20
```

每个水平使用 train 3600 / discovery 800 / val 800 / test 800 token，unigram 概率作为 base logits，同一套 `FeatureProposalEngine`、因子头验证、内容门控、discovery/val 分离流程（`max_offset=24`，默认最多 4 个原语候选、3 个组合候选）。

#### 10.8.1 学习结果

| 水平 | active 原语 | active 组合 | base NLL/Top-1 | deep NLL/Top-1 |
|---|---|---|---:|---:|
| `constant_a` | 无（全部 `low_bucket_entropy`） | 无 | 0.0000 / 1.000 | 0.0000 / 1.000 |
| `alternating_ab` | offset1,2,3,4 | 无 | 0.6931 / 0.501 | 0.00065 / 1.000 |
| `cycle_abc` | offset1,2,3 | `pair_folded(offset1, offset2)` | 1.0986 / 0.333 | 0.00281 / 0.999 |
| `run_aaab` | suffix_recency_2, offset3,7,11 | 无 | 0.5627 / 0.750 | 0.00064 / 1.000 |
| `run_aaabbb` | offset2,5,8,11 | 无 | 0.6931 / 0.501 | 0.00271 / 0.999 |
| `repeated_qa_simple` | offset4,9,14,19 | `pair_folded(offset4, offset9)` | 1.7474 / 0.200 | 0.00883 / 0.996 |
| `repeated_qa_two` | offset9,19,4,8 | 3 个组合 active | 2.0250 / 0.200 | 0.00876 / 0.996 |

#### 10.8.2 诊断结论

1. **简单重复文本确实能学会**：只靠代码提供的原始 offset/recency 算子和自动组合，几类周期文本的冻结 Top-1 都达到 0.996–1.000，NLL 从 0.56–2.02 降到 0.0006–0.0088。
2. **但学到的“规则”是滞后查表别名，不是最小规则**：
   - `run_aaab` 中 offset3、7、11 都是等价确定性特征（lag ≡ 3 mod 4），全部被晋升 active；
   - `repeated_qa_simple` 中 offset4、9、14、19 全部是等价确定性滞后，全部 active；
   - 系统没有偏向最小周期/单一规则，而是把多个冗余滞后特征一起收进库。
3. **验证指标会把冗余特征/组合误判为有增益**：
   - `alternating_ab` offset1 首轮 folds `[+0.618, +0.618]` 后，等价 offset2 仍以 `[+0.067, +0.067]` 晋升，offset3 `[+0.0066, +0.0065]`，offset4 `[+0.00064, +0.00060]` 也继续 active；
   - `cycle_abc` 已有 offset1/2/3 后，组合 `pair_folded(offset1, offset2)` 仍以 folds `[+0.00050, +0.00106]` 晋升；
   - `repeated_qa_simple` 已有 offset4 后，组合 `pair_folded(offset4, offset9)` 仍以 `[+0.00168, +0.00043]` 晋升；
   - `repeated_qa_two` 同时晋升 3 个组合（`offset4×offset9`、`offset19×offset4`、`offset8×offset9`）。
4. **原因**：因子头单独训练且未完全收敛，前一 active 特征留下的拟合残差会被等价滞后特征继续吃分；`promotion_gain=1e-4` 与相对增益门控在 NLL 已接近 0 时仍然放行。当前验证衡量的是“残差还能拟合多少”，不是“是否提供了新的条件信息”。
5. **`constant_a`**：unigram 已经完美，所有候选特征因单桶低熵被 `FeatureContentGate` 拒绝；这一层系统不需要规则，行为合理，但也说明门控是基于桶形状而非条件增益。

#### 10.8.3 后续修复方向

- 晋升前做等价桶划分 / 冗余检测，避免等价滞后特征重复入库；
- 验证组合时必须基于当前 active 特征联合重拟合或做条件增益检验，不能用未收敛残差作为新信息；
- 对简单周期文本引入最小描述偏好（优先单周期规则，而非多个等价别名和冗余组合）；
- 在简单课程中先确认只学一个最小规则，再增加需要二层组合的课程。

### 10.9 特征尺寸惩罚（2026-12-17）

针对简单课程中“等价滞后特征/冗余组合因残差拟合被晋升”的问题，加入核心尺寸惩罚：

```text
core/arch/context_feature_library.py
  FeatureComplexity:
    leaves / compositions / depth / nodes / bucket_count / bucket_bits
  FeatureSizePenalty:
    per_node = 2e-4
    per_bucket_bit = 1e-5
    penalty = per_node * nodes + per_bucket_bit * log2(bucket_count)
```

- `ContextFeatureLibrary` 新增 `FeatureSizePenalty` 配置、`vocab_size` 与 `complexity(node)`；
- `record_validation` 记录原始 gain、`size_penalty`、`adjusted_gain` 与 `adjusted_relative_gain`，晋升门控使用调整后增益；
- `ContextFeatureEvidence` 记录新增字段：
  - `size_penalty_last / size_penalty_sum`
  - `adjusted_gain_last / adjusted_gain_sum`
  - `adjusted_relative_gain_last / adjusted_relative_gain_sum`
- `FeatureProposalEngine._score` 也在发现分数中扣除尺寸惩罚：
  - `raw_discovery_score`
  - `size_penalty`
  - `discovery_score = raw_discovery_score - size_penalty`
- 节点 metadata 与 proposal summary 记录 `complexity / bucket_count / raw_discovery_score / size_penalty`。

#### 10.9.1 简单重复文本课程变化

修复后同一课程（`simple_text_curriculum_v2`）：

| 水平 | 原组合晋升 | 尺寸惩罚后 |
|---|---|---|
| `cycle_abc` | `pair_folded(offset1, offset2)` active | 全部组合拒绝 `validation_gain_below_threshold` |
| `repeated_qa_simple` | `pair_folded(offset4, offset9)` active | 全部组合拒绝 |
| `repeated_qa_two` | 3 个组合 active | 仅 `pair_folded(offset4, offset9)` active，其余拒绝 |
| `constant_a` | 无 | 无 |
| `alternating_ab` | 无 | 无 |
| `run_aaab` | 无 | 无 |
| `run_aaabbb` | 无 | 无 |

冻结 Top-1 仍保持 0.996–1.000，没有因为尺寸惩罚损失简单任务性能；但等价 offset 原语仍全部 active（它们尺寸相同；等价特征去重仍需后续处理）。

例如 `cycle_abc` 组合：

```text
pair_folded(offset_scan_1, offset_scan_2)
  folds [+0.00050, +0.00106]
  size_penalty = 0.00065
  调整后第一折 = -0.00015
  -> candidate，validation_gain_below_threshold
```

#### 10.9.2 真实问答数据验证

真实数据 `feature_discovery_probe_v6` 结果保持不变：

```text
offset_scan_1  active  raw_score 0.7090  penalty 0.00029 -> 0.7087  folds [+0.03845,+0.03976]
offset_scan_2  active  raw_score 0.2994  penalty 0.00029 -> 0.2992  folds [+0.01497,+0.01772]
segment_length active  raw_score 0.2402  penalty 0.00022 -> 0.2400  folds [+0.00406,+0.00390]
```

组合仍正常晋升：

```text
pair_folded(offset_scan_2, segment_length)
  penalty 0.00070, folds [+0.00519, +0.00392]
  -> active

pair_folded(pair_folded(offset_scan_2, segment_length), offset_scan_1)
  penalty 0.00110, folds [+0.00497, +0.00535]
  -> active depth 2
```

冻结测试不变：

```text
deep_plus_shallow: NLL 3.1194 / Top-1 0.4020
```

尺寸惩罚主要压掉小增益、较大表达式的冗余组合，不压掉真实数据上仍有足够边际增益的组合；简单文本上的等价滞后原语去重仍是下一步。

### 10.10 审查后诊断（2026-12-17）

审查当前未提交改动时修复了：

- `core/arch/__init__.py` 重复导出清理；
- `FeatureProfiler` / `FeatureProposalEngine` 词表长度不一致的显式校验；
- `feature_complexity` 在无词表时对不依赖词表的原语按真实桶数计算；
- `simple_text_curriculum_probe` 词表只从 train 构建，消除 test 字符泄漏；
- `real_data_process_diagnostic` 平滑敏感性补上自适应值 32.0。

进一步诊断确认了四个问题：

1. **等价原语重复晋升**（简单课程 warmup 后桶数组完全相等）：
   - `alternating_ab`: offset1 == offset3，offset2 == offset4；
   - `run_aaab`: offset3 == offset7 == offset11；
   - `run_aaabbb`: offset2 == offset8，offset5 == offset11；
   - `repeated_qa_simple`: offset4 == offset14，offset9 == offset19。
2. **残差拟合导致虚假增益**：
   `alternating_ab` 上 offset1 因子头训练 4/16/64/128/256 epochs 时，offset2 的增量验证增益分别为 0.0672 / 0.0115 / 0.00177 / 0.000827 / 0.000614——收益主要来自前一因子头未收敛，而不是 offset2 提供新信息。
3. **`selection_budget` 永久封死未验证组合**：
   真实数据 v6 中 `pair_folded(offset_scan_1, offset_scan_2)` 第 1 轮因 `selection_budget` 未入选，第 2/3 轮都只记录 `already_attempted`，从未进入验证。
4. **折叠组合碰撞率极高**：
   真实数据 active 组合 `pair_folded(offset_scan_2, segment_length)` 的 2,401 个观察到的 raw bucket 折叠到 1,022 个桶，**98.88%** 的位置所在折叠桶包含 >1 个不同 raw 值（每桶最多 3 个 raw 值）。

### 10.11 大参数/大数据质量缩放实验（2026-12-17）

在真实问答数据上用 `feature_discovery_probe` 进行缩放对比，默认 `vocab=512, epochs=2`，统一转移内核与发现流程保持不变。

#### 10.11.1 固定 train=1600（同一 val/test 切分）：只放大 hidden

| hidden | train_seconds | baseline NLL/Top-1 | shallow NLL/Top-1 | deep+shallow NLL/Top-1 |
|---:|---:|---|---|---|
| 128 | 22.07 | 3.2791 / 0.3687 | 3.1610 / 0.3930 | 3.1194 / 0.4020 |
| 256 | 37.62 | 3.2624 / 0.3695 | 3.1480 / 0.3941 | 3.1101 / 0.4002 |
| 512 | 67.84 | 3.2840 / 0.3680 | 3.1594 / 0.3956 | 3.1222 / 0.4025 |

- hidden 128→256：baseline/shallow/deep+shallow NLL 改善约 0.5%/0.4%/0.3%，Top-1 变化只有 ±0.002 左右；
- hidden 512 相比 128：NLL 基本没有改善（baseline 甚至略差），Top-1 只有零散 +0.001–0.003；
- 训练耗时按 128→256→512 增长约 1.7x / 3.1x；
- 发现结果完全一致：active 仍是 offset_scan_1/2、segment_length 与 2 个组合；说明单纯加宽模型没有改变特征发现结构。

#### 10.11.2 固定 hidden=128 vs 256，train=4800（同一 val/test）

| hidden | train_seconds | baseline NLL/Top-1 | shallow NLL/Top-1 | deep+shallow NLL/Top-1 |
|---:|---:|---|---|---|
| 128 | 64.05 | 2.9828 / 0.4023 | 2.8244 / 0.4410 | 2.7892 / 0.4435 |
| 256 | 108.93 | 2.9643 / 0.4004 | 2.8157 / 0.4391 | 2.7816 / 0.4428 |

- train=4800 下 hidden 128→256 仍只有约 0.3%–0.6% NLL 改善，Top-1 反而略低 0.001–0.002；
- 相对固定 hidden=256 的 train=1600 运行，增大数据后绝对 NLL 明显下降（3.262→2.964），但这组运行的抽样 val/test 切分随 train_pairs 改变，不能直接当作纯数据缩放结论；
- 所有规模下的发现状态与组合轮次完全一致。

#### 10.11.3 深层特征的增量收益

同一运行中 `deep_plus_shallow` 相对 `shallow_context`：

| 配置 | NLL 增量 | Top-1 增量 |
|---|---:|---:|
| h128, d1600 | -0.0416 | +0.0090 |
| h256, d1600 | -0.0379 | +0.0061 |
| h512, d1600 | -0.0372 | +0.0070 |
| h128, d4800 | -0.0352 | +0.0026 |
| h256, d4800 | -0.0341 | +0.0036 |

结论：模型/数据变强后，深层特征带来的增量收益反而略微缩小（约 0.03–0.04 NLL，Top-1 ≤0.9%）。单纯扩大 hidden 尺寸不能解决语义特征质量；当前更值得投入的是数据/词表/OOV 表示、规则内容质量和独立验证，而不是继续只加参数。

### 10.12 训练轮数与特征验证轮数扫描（2026-12-17）

固定 train=1600、hidden=128、factor_epochs=2，只改变 SymbolWorldModel 训练 epoch：

| 模型 epochs | train_seconds（并行运行，仅参考） | baseline NLL/Top-1 | shallow NLL/Top-1 | deep+shallow NLL/Top-1 |
|---:|---:|---|---|---|
| 2 | 22.07 | 3.2791 / 0.3687 | 3.1610 / 0.3930 | 3.1194 / 0.4020 |
| 4 | 59.95 | 3.2864 / 0.3749 | 3.1560 / 0.4009 | 3.1272 / 0.4069 |
| 6 | 84.62 | 3.3739 / 0.3722 | 3.1961 / 0.4002 | 3.1734 / 0.4041 |

- epochs 2→4：shallow/deep+shallow Top-1 提升（0.3930→0.4009 / 0.4020→0.4069），但 baseline/shallow/deep+shallow NLL 整体变差；
- epochs 6：NLL 和 Top-1 同时回退，表现出小数据过拟合/优化漂移；
- 所有 epoch 配置 active 特征与组合完全一致。

固定 hidden=256 下：

| 模型 epochs | baseline NLL/Top-1 | shallow NLL/Top-1 | deep+shallow NLL/Top-1 |
|---:|---|---|---|
| 2 | 3.2624 / 0.3695 | 3.1480 / 0.3941 | 3.1101 / 0.4002 |
| 4 | 3.3436 / 0.3684 | 3.1834 / 0.3932 | 3.1585 / 0.4038 |

同样 NLL 变差；仅 deep+shallow Top-1 略升。说明当前 1600 对数据不足以支撑更长 epoch 的大模型训练。

固定 hidden=128、epochs=2（base logits 不变），只把特征因子验证 `factor_epochs` 从 2 提到 6：

| factor_epochs | 冻结 deep NLL/Top-1 | 冻结 deep+shallow NLL/Top-1 |
|---:|---|---|
| 2 | 3.2048 / 0.3851 | 3.1194 / 0.4020 |
| 6 | 3.1965 / 0.3863 | 3.1172 / 0.4024 |

- active / candidate 状态完全一致；
- primitive 验证增益提升（例如 offset_scan_1 folds 0.03845/0.03976 → 0.04869/0.04981）；
- 组合的边际增益下降（offset_scan_2 × segment_length folds 0.00519/0.00392 → 0.00287/0.00167）；
- 说明更充分的因子头拟合并未改变发现结构，但减少残差伪增益，并让 deep 特征略微更有效。

结论：在当前小数据规模上，增加训练 epoch 的收益不稳定，容易 NLL 回退；增加 factor epochs 更安全且能略微改善 deep 质量。下一步应把更多数据（如 3200/4800）与更多 epoch/因子轮数组合测试，而不是在 1600 对上继续多跑 epoch。

### 10.13 4800 对数据上的组合参数实验（2026-12-17）

固定 train=4800、hidden=256、vocab=512、因子验证 2 epochs：

| 配置 | baseline NLL/Top-1 | shallow NLL/Top-1 | deep NLL/Top-1 | deep+shallow NLL/Top-1 |
|---|---|---|---|---|
| h256 e2 f2 | 2.9643 / 0.4004 | 2.8157 / 0.4391 | 2.8985 / 0.4145 | 2.7816 / 0.4428 |
| h256 e4 f2 | **2.9374 / 0.4102** | **2.7934 / 0.4451** | **2.8856 / 0.4210** | **2.7669 / 0.4460** |
| h256 e2 f6 | 2.9643 / 0.4004 | 2.8157 / 0.4391 | 2.9087 / 0.4128 | 2.7860 / 0.4428 |
| h256 e2 vocab1024 | 3.0879 / 0.4017* | 2.9230 / 0.4433* | 3.0422 / 0.4103* | 2.9000 / 0.4450* |

\* vocab1024 的有效 token 从 16,605 变为 18,970（更多字符不再映射为 UNK），NLL 与其他组不可直接横向比较。

发现：

- 在 4800 对数据上，h256 e4 相比 e2 **所有指标一致改善**：baseline Top-1 +0.0098、shallow Top-1 +0.0060、deep+shallow Top-1 +0.0033，NLL 也全部下降；
- 与 1600 对时 e4 变差相反，数据量足够后增加训练轮数开始有效，说明之前是数据不足导致过拟合/校准漂移；
- h256 d4800 e2 f6:
  - baseline/shallow 不变；
  - deep 与 deep+shallow 反而略差；
  - active 组合全部未晋升，`suffix_recency_2` 进入 active；
  - 说明更高 factor_epochs 改变边际增益判定，但不保证质量提升；
- vocab1024:
  - 有效 token 增加（18,970 vs 16,605），deep 特征发现结构变化；
  - active primitive 变为 offset_scan_2、offset_scan_3、segment_length、segment_dominant；
  - active 组合为 offset_scan_2 × segment_length 以及 depth2 再组合的 offset_scan_2 × segment_length × segment_dominant；
  - deep+shallow 相对 shallow 增量约 NLL -0.0231 / Top-1 +0.0017，没有优于 vocab512 e4。

追加实验：`h256 d4800 e4 f6` 已完成：

```text
baseline            2.9374 / 0.4102
shallow_context     2.7934 / 0.4451
deep_features       2.8939 / 0.4211
deep_plus_shallow   2.7700 / 0.4472

active:
  offset_scan_1, offset_scan_2, segment_length, suffix_recency_2
  （组合均未晋升，组合轮次停在 no_promoted_compositions）

对比 e4 f2:
  NLL 略差（deep 2.8856→2.8939，deep+shallow 2.7669→2.7700）
  Top-1 几乎持平/略高（deep+shallow 0.4460→0.4472）
```

说明在更长 base 训练下继续提高 factor_epochs 仍然会压缩组合边际增益，且没有带来稳定的 NLL 收益；`e4 f2` 仍是当前综合最优。

`h256 d4800 e6 f2` 也已完成：

```text
baseline            2.9405 / 0.4148
shallow_context     2.7907 / 0.4469
deep_features       2.8952 / 0.4252
deep_plus_shallow   2.7682 / 0.4477
```

对比 e4 f2：

- NLL 略差（baseline 2.9374→2.9405，deep+shallow 2.7669→2.7682）；
- Top-1 全部更好（baseline 0.4102→0.4148，shallow 0.4451→0.4469，deep+shallow 0.4460→0.4477）；
- active 特征和两个组合保持不变，round1/2 仍晋升组合，round3 no_new_composition_candidates；
- 因此 e4 偏向 NLL/校准，e6 偏向 Top-1；综合当前仍保留 e4 f2 作为默认推荐配置，e6 可作为 Top-1 取向候选。
