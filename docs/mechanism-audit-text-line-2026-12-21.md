# 机制盘点：核心底座 vs 文本线（2026-12-21）

> 方法与局限：本盘点依据 `core/arch` 全部 164 个模块的 docstring，加上对 `probes/`、`tests/` 的引用检索。**没有逐个阅读实现**，所以"能否直接接入文本"一栏是基于接口和用途的判断，需要在接入时用实验确认。

## 1. 结论

1. 核心底座里已经有"联想、提议、验证、预测"的原生机制，并且在控制任务和部分文本探针里验证过。
2. 近期文本线（`peer_knowledge`、`peer_planner`、`hierarchical_stage`、`entity_binding`）基本绕开了这些机制，是另起的一套。
3. 其中有一个明确的重复造轮子：槽位绑定。核心里的 `FailureDrivenPointerRules` 本来就是"只在预测失败时，从近期上下文取锚点，在聚焦的记忆树节点里解析相对指针"，信号只来自预测失败，没有手写模板。

## 2. 核心机制与文本线的对照

| 你说的环节 | 核心底座里的原生机制 | 验证范围（引用检索） | 文本线现状 | 处置建议 |
| --- | --- | --- | --- | --- |
| 联想 | `pointer_search`（共现提议路径）、`reference_memory`（`ReferenceTreeMemory` + `FailureDrivenPointerRules`）、`memory_nodes`、`memory_registers`、`memory_runtime`、`transition_memory` | `tests/test_reference_memory.py`、`fuzzy_pointer_probe`、`pointer_search_probe`、`failure_tree_probe` | 用 `EpisodeMemory`（字面后缀键计数）代替 | 优先接入。这是槽位问题的原生解法 |
| 提议 | `feature_proposal`（`FeatureProposalEngine`，通用算子扫描、按验证似然增益排序、带来源记录）、`feature_transitions`、`rule_quick_screen`、`residual_search` | 13 个探针引用，含 `sentence_curriculum_probe`、`neuro_symbolic_*` | `StandaloneRuleKB.discover_depth1` 只在我给的白名单特征上找"特征=常量" | 优先接入。把文本特征提议交给 `FeatureProposalEngine` |
| 验证 | `rules.RuleLearner`（建、更、拆、合、剪，仅用真实反馈）、`transition_kernel`（提议、验证、组合、晋升、退役共用协议）、`rule_archive`、`transition_shadow` | `RuleLearner` 8 个探针；`TransitionKernel` 9 处引用 | 自写的留出集验证和 BIC 门槛 | 可复用 `TransitionKernel` 的生命周期，避免两套验证口径 |
| 预测 | `symbol_world`（`SymbolEncoder`、`NodeBank` 电路场、`EdgeBank`、`SymbolWorldModel`）、`predictive_state`、`termination` | `SymbolWorldModel` 14 个探针 | 神经主干 + 感知适配器 | 文本主线已经有原生入口，但近期没走它 |
| 分层阶段与交接 | `stage_bridge`（55 处引用）、`stage_memory`、`stage_demand`、`stage_dynamics`、`predictive_stages`、`dyadic_stages`、`stage_forecast` | 控制任务里广泛验证 | 我新写了 `hierarchical_stage` | 重复造轮子，需要对照后合并或替换 |
| 工作记忆与寄存器 | `memory_registers`、`decision_registers`、`register_feedback`（延迟的事实性误差归因）、`register_validation` | `test_memory_runtime`、`failure_tree_probe` | `SlotBindingMemory` | 重复造轮子 |
| 目标反推与规划 | `rule_planner`、`rule_meeting`、`sequence_planner`、`virtual_nodes`（双向转移像） | 控制任务验证 | `peer_planner` | 需要对照 |
| 符号压缩 | `symbol_chunker`（因果 BPE，零语言先验） | 已用于记忆树 | 近期文本线没有用 | 可作为分块输入 |

## 3. 我新写的模块，逐个定性

| 模块 | 与核心的关系 | 保留价值 |
| --- | --- | --- |
| `input_adapter` | 核心里没有对应物，是神经降级为感知适配器的边界 | 保留 |
| `peer_knowledge`（`StandaloneRuleKB`、`EpisodeMemory`、`PeerEvidenceArbiter`） | 规则库是简化版；仲裁器是核心里没有的"多来源可信度仲裁" | 仲裁器保留；规则库应并入 `rules` / `TransitionKernel` 生命周期 |
| `peer_planner` | 与 `rule_planner`、`virtual_nodes` 功能相近 | 待对照后决定 |
| `hierarchical_stage` | 与 `stage_*` 一族功能重叠 | 待对照；可能降级为对照基线 |
| `entity_binding` | 与 `reference_memory` 的失败驱动指针规则目标相同，且含手写中文模板 | 降级为对照基线，不再扩展 |

## 4. 待验证的关键问题

1. `FailureDrivenPointerRules` 在真实中文对话上能否学出"回答内容来自上文某实体"这类指针？它在文本上目前只有 `fuzzy_benchmark` 和单测，没有 CrossWOZ 级别的验证。
2. `FeatureProposalEngine` 的算子集合是否包含文本需要的"复制、相等、滞后、组合"？
3. `stage_bridge` 的接口是为连续状态和动作设计的，离散字符流需要什么适配？
4. 文本里"回答是否正确"的反馈信号，除了下一字误差，还能不能引入更强的信号？

## 5. 建议的下一步（需要实验确认，不预设结论）

1. 把 `entity_binding` 和 `hierarchical_stage` 固定为对照基线。
2. 用 `ReferenceTreeMemory` + `FailureDrivenPointerRules` 接 CrossWOZ，去掉手写模板，复测 `八达岭长城` 的电话/地址命中和 `星辰湖` 的拒答。
3. 同时把文本特征提议接到 `FeatureProposalEngine`，对比"我写的白名单"和"通用算子扫描"。
4. 如果 1、2 的结果不够，再看缺的是算子、验证口径还是反馈信号，针对性补通用能力。

## 6. 判决性实验：指针/复制规则能否救回基线预测错的位置（CrossWOZ，字符级）

脚本：`scratch/pointer_upper_bound.py`、`scratch/pointer_rescue_check.py`（在会话 scratch 目录，未入库）。基线是在 2,500 段训练对话上训的 3 阶字符 n-gram（top-1 回退）；评估为开发集 200 段、75,069 个位置，其中内容字（词频排名 ≥150）17,918 个。规则的记录取同一对话之前的各轮，策略是"规则唯一解析时覆盖基线"。

| 项目 | 数值 |
| --- | --- |
| 基线 top-1 | 全部 62.9%，内容字 59.3% |
| 天花板（基线错且目标字在历史里出现） | 全部 16,609（22.1%），内容字 1,951（占内容字 10.9%，占全部位置 2.6%） |

| 规则 | 范围 | 触发 | 精确率 | 救回 | 误伤 | 净增 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 字后缀 | 全部 | 21,183 | 54.6% | 1,177 | 4,745 | −3,568 |
| 2 字后缀 | 全部 / 内容字 | 15,225 / 3,156 | 59.3% / 65.7% | 1,117 / 328 | 2,093 / 133 | −976 / +195 |
| 3 字后缀 | 全部 / 内容字 | 10,003 / 2,183 | 66.8% / 74.5% | 843 / 256 | 860 / 26 | −17 / +230 |
| 4 字后缀 | 全部 / 内容字 | 6,606 / 1,480 | 72.6% / 80.1% | 594 / 188 | 444 / 17 | +150 / +171 |
| 对角 `(-k,+k)` k=1..4 | 全部 | 33,041 | 34.7% | 1,319 | 11,713 | −10,394 |

结论：
1. 短锚点（单字、对角）直接覆盖基线是净亏损，这与第 2 节"噪声规则占多数"一致。
2. 锚点越长越可靠，3–4 字后缀在内容字上精确率 75–80%、误伤很少，但绝对净增只有 +170～+230（约 0.3 个百分点）。
3. 75,069 个位置中，基线错误且目标字在历史中出现的有 16,609 个，占全部的 22.1%。若只考察其中的内容字，则为 1,951 个，占全部的 2.6%。两个比例都是假设能完美选取复制位置的上界。
4. 所以"槽位"价值不在 top-1，而在具体事实答对与否（比如 `八达岭长城` 的电话），而 top-1 看不到这个。下一步应换成任务级指标：基于对话自动构造"问属性—答值"的评测，分别统计值在当前对话里（对话内指针）和只在知识库里（跨对话事实检索）两种情形的答对率。
