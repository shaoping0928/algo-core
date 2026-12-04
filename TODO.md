# TODO（多 Agent 协同主线与任务看板）

> **维护约定（2026-11-28 整理）**：本文件面向**多 Agent 协同开发**，提供可直接冷启动接手的项目背景、当前现状、代码入口/复现口径、硬约束契约与可认领的下一步任务。2026-11-27 及更早的完整过程记录已无损归档至 `docs/archive/TODO-*.md`（见文末「历史归档索引」）。

---

## 一、项目背景与核心研究命题

`algo_core` 的目标是构建一套**严格任务无关（task-agnostic）的通用长程世界模型与决策基座**——不依赖手工任务规则、词法分词器、语法先验或硬编码惩罚，仅从原始离散符号流或连续观测-动作-反馈交互中自监督演化出**多时间尺度结构记忆与长程规划能力**。

项目目前沿两条已打通、正在汇合的主线演进：
1. **连续控制 / 长程阶段决策主线（Phase 1–17，已阶段性收口）**：解决帧级规划近视与变物理迁移问题。通过自监督阶段切分、生存方差树（`survival_tree`）、串联主动剪枝搜索、在线 LCB 转移/需求校准与节点变量抽象（`DynamicsClassNode`），在延迟控制基准 `cap=5000` 上将 600 局均分推进至 **`1996.0`**（零调参未见 240 局 **`2512.3`**），并在 `DelayedCartPole(lag=2)` 零改动跨任务通关（`369.3`，`18×` 随机）。详见 [TODO-2026-11-27.md](docs/archive/TODO-2026-11-27.md)。
2. **符号序列 / 语言上下文整合与原地状态空间主线（当前核心发力点）**：
   - **核心痛点**：早期高阶符号记忆本质上是局部 N-gram/块级统计，续写易退化为“只看前几个字的局部判断”；
   - **核心理念（用户明确要求）**：每接收或输出一个符号，必须在**已有的持久节点状态上做连续原地修改**（而非每步重建无状态表示），且节点的时间常数（快/慢衰减）与上下文整合策略必须**由数据与反馈端到端自学习**（核心主题自动长成大电容慢衰减、瞬态语法细节自动长成小电容快充快放）。

两条主线在 **S5 分层预测** 汇合。压缩树在不同尺度上保留历史状态与变化，父层预测较远的可达方向，叶层细化当前一步。当前优先验证长历史能否通过低维修正改善真实下一字预测，计划见[当前主线](#当前主线真实下一字与长历史)。连续控制的 `ffd17ac` 和 `d731005` 是状态表示与受控更新的历史参考，机制与评测口径见 S5。

---

## 二、当前现状与可复用资产（接手即用）

### 2.1 运行环境与硬件底座
- **Python 解释器**：`C:\workspace\code\.venv-ft\Scripts\python.exe`（Python `3.14.5t` free-threaded，`gil_enabled=False`，24 核 CPU，NumPy `2.5.4`）。
- **GPU 计算底座**：**AMD Radeon RX 9070 XT（`gfx1201`，32 CUs，13.53 GB VRAM）**，通过零外部依赖原生 Windows `OpenCL.dll` 驱动（[core/compute/opencl_gpu.py](core/compute/opencl_gpu.py)）。当前 `32×32` 寄存器分块 SGEMM 实测 **`5.60 TFLOPS`**，支持全量 64M token 流常驻独立显存零拷贝 BPTT（注：Windows 任务管理器需在 GPU 视图切换为 `Compute_0 / Compute_1` 及「专用 GPU 内存」观察）。
- **语料路径**：`C:\workspace\code\data\wiki_zhihu\corpus.txt`（中文维基 + 知乎混合语料）。

### 2.1b 主要启动命令与输入 / 输出目录

> 以下命令均在仓库根 `c:\workspace\code\algo_core` 下用 PowerShell 执行；`$PY = C:\workspace\code\.venv-ft\Scripts\python.exe`。脚本内路径为硬编码常量（脚本顶部），换机器请先改 `ROOT / corpus_path / ckpt_*`。

| 用途 | 命令 | 耗时 / 资源 |
|---|---|---|
| **核心单测（48 条）** | `& $PY -m unittest tests/test_context_integrator.py tests/test_scalability_and_arbitration.py tests/test_circuit_gpu.py tests/test_policy_pool.py tests/test_structural_memory.py tests/test_recency_kernel.py tests/test_context_decision.py tests/test_temp_context.py tests/test_sequence_stage.py tests/test_class_policy.py tests/test_virtual_node_dag.py -v` | ~18s，需 GPU 的用例会自动使用 OpenCL |
| **64M 符号层从零构建**（16M seed + 3×16M 流式摄取 + 保存检查点） | `& $PY scripts/lm/train_and_eval_64m_full_v3.py` | ~10 min，RSS ≤ 8.6 GB；覆盖写 `checkpoints/wiki_zhihu_64m_v2000.pkl.gz` |
| **64M 2 层 SSM 训练 + `@260M` 评测 + P1/P2/P3 续写**（原 `H=512` 基线流程，需先有上面的符号层检查点） | `& $PY scripts/lm/train_and_eval_64m_2layer_ssm.py` | ~14 min（训练 718s，吞吐 ~178 ktok/s）；RSS ≤ 9.6 GB，显存 ~2.3 GB；训练完成后**覆盖写**同一检查点 |
| **64M `V=2000` P0-1+P0-2 升级训练 + 严格盲测**（`H=768×2` + 门控快权重 `FW=64` + 双流 Chunk） | `& $PY scripts/lm/train_and_eval_64m_p01_p02.py` | ~22 min（训练 1216s，吞吐 `105.3 ktok/s`）；RSS `8.85 GB`，显存 `4.23 GB`；写独立 `checkpoints/wiki_zhihu_64m_v2000_p01_p02.pkl.gz` |
| **64M `V=4096` 扩词表 P0-1+P0-2 全量构建与盲测**（`<UNK>=0.29%` + 符号层 + 双流 Chunk + `FW=64` + `H=768×2`） | `& $PY scripts/lm/train_and_eval_64m_v4096_p01_p02.py` | ~30 min（符号层 ~5 min + GPU-BPTT 1437s，`89.1 ktok/s`）；RSS `9.50 GB`，显存 `4.46 GB`；写独立 `checkpoints/wiki_zhihu_64m_v4096_p01_p02.pkl.gz` |
| **仅评测续写**（加载已有检查点，不训练） | `& $PY scripts/lm/eval_64m_ssm_rollouts.py` | ~1.5 min |
| **256M 全量构建 / 评测**（可选，对照上限） | `& $PY scripts/lm/train_and_eval_256m.py` | ~9 min，RSS ≤ 11.5 GB；写 `checkpoints/wiki_zhihu_256m_v2000.pkl.gz` |
| **长任务提示** | 以上脚本均会持续 print 日志；建议后台运行并将输出重定向，如 `& $PY scripts/lm/train_and_eval_64m_2layer_ssm.py *> results/lm_run_$(Get-Date -f yyyyMMdd_HHmm).log` | — |

阶段价值与续写诊断（仓库根目录；不读 `@260M`。输出都在 `results/ssm_training_check/multiscale_stage_16m/sibling_value/`）：

| 用途 | 命令 | 耗时 / 输出 |
|---|---|---|
| **兄弟去向对照**（16M 内切分，平均回报与瓶颈回报） | `& $PY scripts/lm/diagnose_sibling_value.py` | ~1 min；`report.json` |
| **32 字终点续写**（起点固定为提示末阶段，排序不变则不改第一步） | `& $PY scripts/lm/eval_sibling_continuation.py` | ~1 min；`rollout.json` |
| **候选证据影子**（控制器 1–3 步候选的支持与缺口原因） | `& $PY scripts/lm/diagnose_candidate_evidence.py` | ~40 s；`candidate_evidence.json` |
| **有支持前缀的观测回报**（16M 叶子前缀的均值与区间，不重排） | `& $PY scripts/lm/diagnose_supported_value.py` | ~1 min；`supported_value.json` |
| **64M 支持率与续写对照** | `& $PY scripts/lm/eval_supported_value_64m.py` | ~2 min；`supported_value_64m.json` |
| **续写价值与实际回报的差距** | `& $PY scripts/lm/diagnose_value_gap.py` | ~1.5 min；`value_gap_64m.json` |
| **相对差值与预测区间**（`[0,48M)` 拟合，`[48M,64M)` 校准，开发集配对） | `& $PY scripts/lm/eval_residual_value.py` | ~1.5 min；`residual_value.json` |
| **16M 同起点同候选读出对照**（候选字后的固定 32 字回报） | `& $PY scripts/lm/diagnose_readout_interface.py` | `readout_interface.json` |
| **16M 摘要推进对照**（冻结首次出口读出，16、32、64 步） | `& $PY scripts/lm/diagnose_summary_advance.py` | `summary_advance.json` |
| **16M 固定摘要的动作增量对照**（三个开发窗口，首次出口） | `& $PY scripts/lm/diagnose_action_increment.py` | `action_increment.json` |
| **16M 动作增量配对续写**（三个窗口各 4 条，每条 24 字） | `& $PY scripts/lm/eval_action_increment_rollout.py` | `action_increment_rollout.json` |
| **16M 同叶动作修正复核**（首次出口、定点阶段及动作证据置换） | `& $PY scripts/lm/diagnose_action_correction.py` | `action_correction.json` |
| **首次采样分歧的单步回放**（分歧后两支均用局部策略） | `& $PY scripts/lm/diagnose_increment_fork.py` | `increment_fork.json` |
| **四段 4M 动作转移稳定性**（独立重拟合、支持量分组与状态字段对照） | `& $PY scripts/lm/diagnose_transition_stability.py` | `transition_stability.json` |
| **循环逐层轨迹与增量消融**（同提示、同随机数） | `& $PY scripts/lm/diagnose_loop_layers.py` | `loop_layers.json` |
| **冻结支持门控复核**（开发窗口选定，复核窗口只评估） | `& $PY scripts/lm/diagnose_support_gate.py` | `support_gate.json` |
| **固定写回的单专家消融**（循环样本与普通续写） | `& $PY scripts/lm/diagnose_expert_ablation.py` | `expert_ablation.json` |
| **支持量与分块一致性收缩**（全体起点配对 NLL） | `& $PY scripts/lm/diagnose_reliability_shrink.py` | `reliability_shrink.json` |
| **固定写回的联合专家消融**（保留零个或一个指定专家） | `& $PY scripts/lm/diagnose_joint_ablation.py` | `joint_ablation.json` |
| **一致性收缩的两两配对与实际衰减**（冻结配置，复核窗口） | `& $PY scripts/lm/diagnose_agreement_pairs.py` | `agreement_pairs.json` |
| **关闭三专家后的剩余评分链**（固定前缀与写回字） | `& $PY scripts/lm/diagnose_remaining_layers.py` | `remaining_layers.json` |
| **用留块出口误差筛选动作修正**（全体起点配对 NLL） | `& $PY scripts/lm/diagnose_block_error.py` | `block_error.json` |
| **类级策略分量对照**（同前缀、同一组 16 个候选） | `& $PY scripts/lm/diagnose_class_parts.py` | `class_parts.json` |
| **局部与类转移键的支持量回放**（各阶计数、回退及语料延续率） | `& $PY scripts/lm/diagnose_repeat_support.py` | `repeat_support.json` |
| **留块误差连续缩放复核**（16 步，全体起点配对 NLL） | `& $PY scripts/lm/diagnose_error_scale.py` | `error_scale.json` |
| **重复延续与结束的提案校准**（留出真实前缀，二阶、四阶及融合） | `& $PY scripts/lm/diagnose_repeat_calibration.py` | `repeat_calibration.json` |
| **类级候选逐层漏召回复核**（固定 16 项输出预算，局部、类级与融合） | `& $PY scripts/lm/diagnose_candidate_drop.py` | `candidate_drop.json` |
| **局部与类级候选合并**（最小类分数回退，最终仍取 16 项） | `& $PY scripts/lm/diagnose_merged_candidates.py` | `merged_candidates.json` |
| **完整控制器的局部补回空间**（对齐真实前缀，16 项预算） | `& $PY scripts/lm/diagnose_controller_addition.py` | `controller_addition.json` |
| **64M 与 160M 固定候选对照**（真实字名次和教师强制 NLL） | `& $PY scripts/lm/diagnose_scale_64_160.py` | `scale_64_160.json` |
| **64M 与 160M 动作条件的定点预测**（冻结 SSM，8、16、32 步） | `& $PY scripts/lm/diagnose_action_horizon.py` | `action_horizon.json` |
| **64M 与 160M 的定点阶段和首次出口读出**（共用 24 个阶段） | `& $PY scripts/lm/diagnose_stage_horizon.py` | `stage_horizon.json` |
| **阶段和首次出口基线与 SSM 修正**（同批起点，按语料块重采样） | `& $PY scripts/lm/diagnose_stage_baselines.py` | `stage_baselines.json` |
| **低维正则化 SSM 首次出口读出**（摘要冻结，独立选参与复核） | `& $PY scripts/lm/diagnose_stage_residual.py` | `stage_residual.json` |
| **16 步冻结读出的文本候选分叉**（同起点，影子对照） | `& $PY scripts/lm/diagnose_stage_candidate_fork.py` | `stage_candidate_fork.json` |
| **16 步读出的延迟控制配对**（原物理与变重力） | `& $PY scripts/lm/eval_stage_residual_paired_control.py` | `stage_residual_paired_control.json` |

近期语言训练诊断（输出在 `results/ssm_training_check/`，使用开发窗口）：

| 用途 | 命令 | 输出 |
|---|---|---|
| 区间目标与单点目标对照 | `& $PY scripts/lm/eval_future_observation_targets.py` | `future_observation_targets_4m/summary.json` |
| 区间辅助权重 `0.5 / 1.0 / 2.0` | `& $PY scripts/lm/eval_future_observation_targets.py --lower-weights` | `future_observation_target_weights_4m/summary.json` |
| 两种损失分层与分头的梯度诊断 | `& $PY scripts/lm/diagnose_future_gradient_parts.py` | `future_gradient_parts.json` |
| 仅下一字、全共享、只回传到第二层的 4M 对照 | `& $PY scripts/lm/eval_future_gradient_scope.py` | `future_gradient_scope/summary.json` |

**输入**
- 语料：`C:\workspace\code\data\wiki_zhihu\corpus.txt`（字符级；前 16M 字符构建词表，`<UNK>=0`：`V=2000` 时 `@260M` UNK=`2.62%`，`V=4096` 时 UNK=`0.29%`）；训练区间 `[0, 64M)`（或 256M 扩展 `[0, 256M)`），开发选参区间 `@257M`，封存评测区间 `@260M`（取 20,000 字，使用 `ev[5000:11000]`，`n=5876` / `5990`），**禁止用于训练或选参**。
- 检查点：`checkpoints/wiki_zhihu_64m_v4096_p01_p02.pkl.gz`（最新 `V=4096` 旗舰）或 `checkpoints/wiki_zhihu_64m_v2000_p01_p02.pkl.gz`（`V=2000` 对照）；原基准 `checkpoints/wiki_zhihu_64m_v2000.pkl.gz` 保留未覆盖。

**输出**
- 检查点目录：`checkpoints/`（`wiki_zhihu_64m_v4096_p01_p02.pkl.gz` `304.03 MB`、`wiki_zhihu_64m_v2000_p01_p02.pkl.gz` `275.02 MB`、原 `wiki_zhihu_{4m,16m,64m,256m}_v2000.pkl.gz`）。
- 评测与续写日志：`results/`（最新留档 `results/train_64m_p01_p02_v2000.log`、`results/train_64m_p01_p02_v4096.log`、`results/v4096_p01_p02_12prompts.log`、`results/ssm_training_check/256m_quality/`）。
- 单次实验的临时/一次性脚本请放各自 agent 的 scratch 目录，不要入库；可复用脚本放 `scripts/lm/`。

**最小代码调用（复用最新 `V=4096` P0-1+P0-2 检查点做续写/评测）**
```python
import sys, os
ROOT = r"c:\workspace\code\algo_core"; sys.path.insert(0, ROOT)
for dp, _, _ in os.walk(os.path.join(ROOT, "core")):
    if "__pycache__" not in dp: sys.path.insert(0, dp)
from substrate_bundle import StructuralSubstrateBundle
b = StructuralSubstrateBundle.load(os.path.join(ROOT, "checkpoints", "wiki_zhihu_64m_v4096_p01_p02.pkl.gz"))
ctrl = b.make_controller(use_arbitrator=True, lookahead_depth=2, lookahead_beam=5)
ctrl.stateful_weight = float(b.metadata.get("union_blend_alpha_dev", 0.45))  # V=4096 为 0.45；V=2000_p01_p02 为 0.65
ctrl.self_stateful_beta = 0.0
```
详细续写循环（`decide_with_lookahead` + 温度 0.65 采样 + `observe(source="self")`）见 `scripts/lm/eval_64m_ssm_rollouts.py`。

### 2.2 现役代码架构速查
| 模块路径 | 职责 | 关键类 / 入口 |
|---|---|---|
| [core/compute/opencl_gpu.py](core/compute/opencl_gpu.py) | 原生 OpenCL 计算内核 | `OpenCLAccelerator`（`5.60 TFLOPS` 32×32 SGEMM、前向融合 GRU/RC 步进、快权重 Delta-Rule LDS 单核扫描 `fast_weight_scan_{fwd,bwd}`、双流块嵌入累加 `embed_add_1`、Softmax-CE-Grad、AdamW、显存常驻切片） |
| [core/memory/learnable_ssm_policy.py](core/memory/learnable_ssm_policy.py) | **当前核心状态空间策略** | `LearnableStateSpacePolicy`（1/2/3 层残差门控 RC、P0-1 门控快权重关联矩阵 $M_t$、P0-2 双流 Atom+Chunk 输入、96 步 GPU-BPTT、原地状态更新、高 $\tau$ 慢通道选择性锚定） |
| [core/memory/stateful_context_policy.py](core/memory/stateful_context_policy.py) | 前代固定 EMA 门控策略 | `StatefulContextPolicy`（保留兼容与 GPU 批量推理对照） |
| [core/memory/context_integrator.py](core/memory/context_integrator.py) | 块级多线索上下文整合 | `ContextualIntegrator`（均值中心化嵌入、内容门控贝叶斯融合、14K 领域块与整块承诺） |
| [core/memory/temp_context.py](core/memory/temp_context.py) | 工作记忆与电路场宿主 | `TemporaryContextMemory`、`ElectronicCircuitNodeField`（自学习每节点 R/C 时间常数） |
| [core/memory/substrate_bundle.py](core/memory/substrate_bundle.py) | 统一构建与检查点序列化 | `StructuralSubstrateBundle`（24 核并行拟合、流式分块摄取、16 GB 治理、`save/load`、`make_controller`） |
| [core/planning/context_decision.py](core/planning/context_decision.py) | 统一决策与前瞻控制器 | `ContextDrivenDecisionController`（4 专家 LOO 仲裁 + `UnionBlend` + 深度 2 束宽 5 批量前瞻） |
| [core/stage/](core/stage/) / [core/env/](core/env/) / [core/runner/](core/runner/) | 连续控制/变物理主线 | `StageRegimeSummarizer`、`OnlineRegimeContinuationUpdater`、`OnlineFeatureDemandUpdater`、`DynamicsClassNode` |

### 2.3 当前最新检查点与验证基线（2026-11-28 P0-1 + P0-2 更新）
- **最新 64M 可复用检查点**：
  - `checkpoints/wiki_zhihu_64m_v2000.pkl.gz`（`256.95 MB`，原 64M 2L `H=512` 基准）；
  - `checkpoints/wiki_zhihu_64m_v2000_p01_p02.pkl.gz`（`275.02 MB`，64M `V=2000` `H=768×2 + FW64 + DualChunk`）；
  - `checkpoints/wiki_zhihu_64m_v4096_p01_p02.pkl.gz`（`304.03 MB`，64M `V=4096` `<UNK>=0.29%` + `H=768×2 + FW64 + DualChunk`）。
- **核心单元测试（48/48 绿灯，~17.9s）**：
  ```powershell
  C:\workspace\code\.venv-ft\Scripts\python.exe -m unittest `
    tests/test_context_integrator.py tests/test_scalability_and_arbitration.py `
    tests/test_circuit_gpu.py tests/test_policy_pool.py tests/test_structural_memory.py `
    tests/test_recency_kernel.py tests/test_context_decision.py tests/test_temp_context.py `
    tests/test_sequence_stage.py tests/test_class_policy.py tests/test_virtual_node_dag.py -v
  ```
- **严格零重叠 64M 演进基线（`@260M ev[5000:11000]`, `n=5876`, 同口径 `V=2000`；末两行附全量 `V=4096`）**：

| 阶段 / 模型配置 | 规模 | Top-1 | Top-8 | SameCls | SemAlign | CenteredSem | 留出 CE / PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `STATE_ONLY`（1 阶原地 Ridge） | 64M | 8.80% | 27.60% | 9.00% | — | — | — |
| `GATED_ONLY`（1 层 256 门控） | 64M | 20.68% | 45.06% | 23.35% | — | — | — |
| `SELECTIVE_ONLY`（1 层 512 门控 GPU） | 64M | 21.82% | 47.31% | 24.29% | — | — | — |
| `DEEP_2L_ONLY`（固定 EMA 2 层 GPU） | 64M | 23.64% | 50.00% | 27.74% | — | — | 4.321 / 75.3 |
| 1 层 48 步 `SSM_ONLY`（7.79 MB） | 64M | 28.85% | 54.03% | 32.74% | 74.85% | 53.39% | 3.997 / 54.4 |
| 纯符号记忆层 `L4` 基线 | 64M | 29.17% | 55.14% | 32.61% | 77.37% | 55.11% | — |
| 历史 256M 全量符号基线（4× 数据） | 256M | 29.70% | 56.70% | 32.50% | — | — | — |
| 1 层 64M `UnionBlend (a=0.45)` | 64M | 31.52% | 59.17% | 34.72% | 77.84% | 55.89% | — |
| 2 层 96 步 `SSM_2L_ONLY`（`H=512`, 13.80 MB） | 64M | 31.76% | 57.11% | 35.33% | 75.05% | 54.77% | 3.805 / 44.91 |
| 2 层 64M `UnionBlend`（冻结 `@257M a=0.55`） | 64M | 32.90% | 61.06% | 36.15% | 77.57% | 56.62% | — |
| **P0-1+P0-2 `V=2000` SSM-only**（`H=768×2, FW64, DualChk`） | **64M** | **33.17%** | **59.33%** | **36.57%** | 75.48% | 55.63% | **3.637 / 37.98** |
| **P0-1+P0-2 `V=2000` UnionBlend**（冻结 `@257M a=0.65`） | **64M** | **34.33%** | **62.29%** | **37.49%** | 77.69% | 57.32% | — |
| **P0-1+P0-2 `V=4096` SSM-only（`V=2000` 子集 `n=5876`）** | **64M** | **34.04%** | **60.89%** | **37.71%** | 74.98% | 66.00% | **3.532 / 34.21** *(raw 34.78)* |
| **P0-1+P0-2 `V=4096` UnionBlend（`V=2000` 子集, 冻结 `a=0.45`）** | **64M** | **34.58%** | **62.39%** | **37.68%** | **78.15%** | **69.37%** | — |
| **P0-1+P0-2 `V=4096` 全量（`n=5990`, `<UNK>=0.29%`）** | **64M** | **34.24%** *(SSM 33.71%)* | **61.72%** *(SSM 60.22%)* | **37.35%** | 77.23% | 68.55% | **3.618 / 37.27** *(SSM)* |

> **质量评测协议复核（2026-11-28）**：旧 64M 训练脚本在 `@260M ev[5000:11000]` 上扫 alpha 并选最优值，再用同片段报告冠军指标；因此 `a=0.65` 和相应 UnionBlend 指标属于开发结果，不能作为盲测结论。现改为 `@257M` 选择、`@260M` 冻结参数后单次报告。现有 64M 检查点的拆分复测在 `@257M` 选得 `a=0.55`；固定后 `@260M n=5876` 为 Top-1 `32.90%`、Top-8 `61.06%`、SameCls `36.15%`、SemAlign `77.57%`、CenteredSem `56.62%`，SSM CE/PPL `3.805 / 44.90`。Alpha 的盲测 Top-1/Top-8 与历史数值接近，但基线/超参对照应以后续严格拆分实验为准。P1/P2/P3 续写只在冻结 alpha 后运行一次并保留作盲测记录。

- **已验证涌现特性与最新盲测续写（2026-11-28 P0-1+P0-2）**：
  - **两级自学习 RC 时间常数**（$\tau = 1/\mathrm{mean}(z_t)$）：`V=4096` 版 Layer-1 快句法 `[p50=1.50, p95=5.58]` 步，Layer-2 慢篇章 `[p50=4.93, p75=43.04, p95=93.92]` 步；`V=2000` 版 Layer-2 `p95=96.47` 步。
  - **3 段 100 字盲测续写**（depth=2, beam=5，冻结 `@257M` `alpha`）：
    - `P1(立冬/日历 @260M+16367)`：`V=4096` `24.5 ms/step` | **`3gram_rep=1.0%`** | `cos(p)=0.933` | **`cos(gt)=0.800`**（`V=2000` 为 `17.9 ms/step`, `rep=4.1%`, `cos(gt)=0.670`）
    - `P2(个税/BI数据 @260M+19122)`：`V=4096` `22.6 ms/step` | **`3gram_rep=12.2%`** | `cos(p)=0.896` | **`cos(gt)=0.882`**（`V=2000` 为 `18.8 ms/step`, `rep=12.2%`, `cos(gt)=0.853`）
    - `P3(Wiki-上海广场 @260M+82)`：`V=2000` `19.0 ms/step` | **`3gram_rep=6.1%`** | **`cos(gt)=0.795`**；`V=4096` 消除了「淮海中路/淮海公园」`<UNK>`（`23.2 ms/step`, `rep=16.3%`, `cos(p)=0.716`）

### 2.4 当前明确暴露的 4 个短板（下一阶段强化靶点）
1. **单标量快权重衰减门退化，尚未锁死跨句实体**：自然语料下单个标量 $\lambda_t$ 收敛到 `~0.008`（退化为 1–2 步局部双线性），导致长程具体实词仍会滑向通用口癖（如 `P1` 丢掉「立冬/农历」）。
2. **单字触发导致的“联想跳轨”与实体幻觉**：实测 8 条情景续写中，`i=179` 从「指甲」因“甲”字跳到「甲骨文/甲状腺/甲午战争」，`i=111` 从「武洛社」跳到「武田信重/武则天」，`P3 V=4096` 因「香港」复读「香港大学/南京大学」；另在混入篇内检索时 `i=187` 复读升至 `31.6%`。
3. **`V=4096` 已覆盖 256M，文本质量仍有缺口**。训练吞吐达到 `118.2 ktok/s`。纯 SSM 在 `@260M` 的 PPL 和 Top-8 分别为 `34.31` 和 `61.15%`。三条固定续写仍有跳题和重复，见 S2 的配对验收。
4. **跨模态统一尚未闭环**：端到端 GPU-BPTT `LearnableStateSpacePolicy` 尚未反哺连续控制 / 变物理多世界基准。

---

## 三、多 Agent 协同硬约束（所有 Agent 必须遵守）

1. **任务无关红线**：`core/` 内严禁引入中文分词器、正则/标点特判、词性表、硬编码复读惩罚或任务专用几何特征。
2. **默认规模与零泄漏红线**：序列实验默认使用 **64M**（`0..64M`），评测严格锁定 **`@260M ev[5000:11000]`** 及 `P1/P2/P3`，严禁将 `@260M` 任何片段用于训练或超参过拟合。
3. **内存与显存红线**：主机 RSS 严格 `≤ 16 GB`（当前 ~`8.8–9.5 GB`）；RX 9070 XT 显存可用空间 `13.53 GB`（当前 64M 训练约用 `4.2–4.5 GB`，可安全扩至 `8 GB`）。
4. **原地状态与数值一致红线**：所有新状态机制必须支持严格原地 `observe()` 与无副作用 `fork_step()`；相同已提交前缀的预测与符号来源无关，真实反馈通过学习接口更新。新增 OpenCL GPU 内核必须补充 **GPU vs CPU 数值一致性单测**（`atol <= 5e-4`）。
5. **仓库整洁与提交规范**：临时实验脚本写到 scratch 目录、不提交大体积二进制检查点（`checkpoints/*.pkl.gz` 不入 git）；每次合入前须跑通 48 条核心单测，并如实更新本文件实测数据。

---

## 四、下一步可认领任务看板（Next Tasks）

> 各任务相互解耦，可由不同 Agent 并行认领推进；认领时请在任务标题后标注 `[IN PROGRESS: <agent>]`，完成后勾选并回填实测指标与 commit hash。

### 当前主线：真实下一字与长历史

**当前问题**

- **模型已经能用长历史，新增的阶段预测能力还未转化为下一字收益。** 三组 4M 训练在 `@247.4M / @249.2M` 上，完整历史都比仅最近 32 字的下一字 NLL 低约 `0.20` 纳特，三组之间的差距很小。冻结的区间权重 `0.5` 曾在 `@253.4M / @255.9M` 将 32 步定点阶段 NLL 降低 `0.00291 / 0.00284`，下一字 NLL 贴近对照，较早历史的额外收益只在一个窗口成立。定点阶段和首次出口是两种目标，后者尚无稳定收益。[区间权重复核](results/ssm_training_check/future_observation_target_weights_4m/stage_history_confirmation.json)
- **梯度去向和共享范围已做对照。** 在同一已训练模型的四批真实前缀上，第一层、第二层、快头、慢头的「下一字 / 区间」梯度范数为 `0.469 / 0.030`、`0.384 / 0.021`、`0.071 / 0.002`、`0.078 / 0.002`，平均余弦为 `+0.067 / +0.035 / +0.007 / −0.070`。区间梯度最大的一份在第一层；慢头四批均反向，但区间梯度约为下一字梯度的 `3%`。`[60M,64M)` 对照的三组是仅下一字、`0.5` 区间梯度全共享、`0.5` 区间梯度只进第二层。相对仅下一字组，后两组的完整历史 NLL 改善在两窗分别为 `−0.0006 / −0.0008` 和 `+0.0005 / +0.0006`，Top-8 差小于 `0.2` 个百分点，配对区间均跨零；32 步首次出口 NLL 约 `1.283–1.285`。本轮到 4M 收口。[梯度诊断](results/ssm_training_check/future_gradient_parts.json) · [4M 配对报告](results/ssm_training_check/future_gradient_scope/summary.json)
- **分布可区分还不足以重排候选。** 文本的 chunk 对齐复核中，255 个起点的提交与分叉状态逐项一致，实际首字给出口预测带来的额外增益仍跨零，替代首字缺少各自的真实后果标签。延迟控制的分歧样本中，细小的出口改分会推翻首选，现有后段价值表未覆盖主要回报差。16 步出口读出冻结为影子诊断。[文本分叉复核](results/ssm_training_check/multiscale_stage_16m/sibling_value/stage_candidate_fork.json) · [控制分歧](results/ssm_training_check/multiscale_stage_16m/sibling_value/control_disagreement.json)

**下一轮任务与验收**

1. [ ] **直接学习真实下一字的长历史修正。** 冻结同一个 SSM 和词表，从同一真实起点分别重放完整前缀和最近 32 字。两路都按各自可见历史匹配 chunk。以短历史的下一字 logits 为固定基线，用低维、零初始化的读出把两路状态的差映成 logits 修正。只用真实下一字拟合，投影、正则和停止步数用独立训练与选参语料确定。
2. [ ] **做足对照，确认收益来自真实的较早历史。** 同批起点比较冻结短历史、冻结完整历史及短历史加修正。负对照保持末 32 字和目标字一致，置换更早的前缀并重新计算整段状态及接缝处的 chunk。主指标是全体起点的下一字 NLL 和真实字 Top-8，按语料块计算配对区间。进入下一阶段需在两个独立窗口优于冻结的完整历史基线，且置换较早历史后证据减弱。32 步阶段预测作为辅助诊断。
3. [ ] **通过后再验证实际续写。** 在固定提示、候选预算与随机数下做配对续写，记录首处分歧、上下文保持、真实参考后缀 NLL 和重复轨迹。只有稳定的下一字收益才进入 16M 复核。本轮按符号序列的原生预测误差学习，`@260M` 继续封存。

### 已结项：效率筛查与 P0-1/P0-2 基础合体
- **效率结论**：推理缓存与数组合并将前瞻延迟从约 `88–114` 降至 `18–24 ms/字`；GPU-BPTT 融合达到约 `125 ms/批`。梯度采样、混合窗调度、截断反传及反向融合等试验没有稳定收益，维持完整 `T=96` 反传。
- **架构结论**：P0-1 快权重 Delta-Rule 已完成 GPU/CPU 一致性验证；P0-2 双流 Atom+Chunk 与 `V=4096` 已完成 64M 基线。`@260M` 记录为 Top-1 `34.58%`、Top-8 `62.39%`、SSM PPL `34.21`。过程与细节见上方基线表及归档日志。

## 五、下一阶段强化看板（S1–S5）

**框架约束**：快慢状态和历史利用策略以各任务的原生预测目标或回报学习，使用全流样本衡量整体效果。词频、实体复现、同首字干扰和特定环境的延迟仅用于诊断分组。共享机制在语言序列和延迟连续控制上使用同一套状态更新与决策准则，分别通过各自的输入输出接口接入。

**分层预测共用契约**：语言生成、Flappy 和其他任务共用阶段发现、压缩合并、各层转移预测、目标保持与重选、候选估值和信用分配规则。任务适配层只把原生观测、候选动作、真实结果或反馈转换为共享接口。词法、实体、断句、柱子几何和任务阶段标签只用于结果解读或诊断，禁止写入共享机制的阶段切分、目标选择、打分或剪枝逻辑。预测跨度与置信门通过统一校准流程确定，禁止用任务名称分支或为个别样例设例外。

> 任务可独立认领；认领时在标题后标注 `[IN PROGRESS: 名称]`，完成后更新结果与 commit hash。质量评测遵守本文件的数据隔离约束；性能目标按相同配置与口径记录。

### S1（P0-1 强化）：多头各向同性快权重 + 慢槽保真
- **目标**：缓解单字触发的联想跳轨与跨句实词丢失。
- **方向**：将快权重拆为多个各向同性衰减头，保留慢头以绑定篇内实体，快头继续学习局部变化。
- **进度**：训练和推理支持多个独立快权重矩阵，默认兼容单头检查点。首轮用 4 个 16 维头，其中两个慢头的衰减范围为 `[0.90, 0.995]`。49 条核心单测通过，包含多头 CPU/OpenCL 数值一致性和分支状态隔离。
- **首轮对照**：从同一个 64M `V=4096` 检查点出发，单头和四头各续训 4M 字符。开发片段 `@257.6M` 的纯 SSM PPL 为 `34.43 / 34.58`，Top-8 为 `60.75% / 60.78%`。`@257.8M` 的 12 个提示各用两个配对种子，目标字串命中 `3/24 → 4/24`，剔除「安徽省」里的子串「徽省」后均为 `3/24`。第 40 字后的命中均为 `3/24`，3-gram 重复率为 `10.67% / 11.01%`。本轮仅使用开发片段，尚未进行 `@260M` 验收。记录见 `results/ssm_training_check/s1_pilot.log` 和 `s1_pilot_rollout_extension.log`。
- **四组续训对照**：同一四头检查点各续训 4M 字符，交叉比较 96/256 步反传和慢头衰减下限 0.90/0.98。各组均为 162 次更新、3,981,312 个训练位置。为匹配每步位置数，并行流分别为 256 和 96，切流方式随窗口配置变化。新衰减范围通过 49 条核心单测。
- **结果**：`@258.9M` 上，四组整体 PPL 为 `36.21 / 36.22 / 36.22 / 36.23`。延长反传后，间隔 97–192 步的目标 PPL 从 `34.89` 降至 `34.46 / 34.47`，间隔 193–384 步从 `44.50` 降至 `44.01`，低频子集 Top-8 命中保持 `12/44` 和 `8/31`。提高衰减下限把慢头中位衰减从约 0.92–0.93 提到 0.98，预测收益接近零。
- **续写与决策**：`@259.05M` 上每组 12 个提示 × 2 个种子。按字串命中为 `4/4/3/4`（每组 24 次），剔除排版符号后为 `2/2/1/2`，均来自同一个「橄榄」提示。3-gram 重复率为 `11.01% / 11.31% / 11.90% / 12.07%`。保留 256 步配置作为预测对照，续写质量优化转向完整短语的检索和候选评分。未使用 `@260M` 验收集。详见 `results/ssm_training_check/s1_factorial.log`。
- **验收**：`@260M` Top-1 `≥35.0%`、PPL `<33.5`；重点续写中保留提示里的关键实体，情景集跳轨减少；核心测试通过，GPU/CPU 误差 `≤5e-4`。

### S2（P0-2 强化）：`V=4096` 扩展至 256M + 输出层提速
- **目标**：从 160M 检查点续训 `[160M,256M)`，保持词表、Chunk 映射、单头 SSM 和下一字训练目标。
- **验收**：`@260M ev[5000:11000]` 全 `V=4096` 的纯 SSM Top-8 `≥63.0%`、PPL `<33.0`，另用冻结控制器配对复核 P1/P2/P3。GPU 训练吞吐按实际 BPTT 位置计，目标 `≥100 ktok/s`，主机 RSS `≤16 GB`。
- **GPU 定位与提速**：`[160M,164M)` 上输出层三次 SGEMM 共约 `81.5 ms/批`，`softmax_ce_grad` 约 `1.4 ms/批`。新增可选的 `64×64` FP32 SGEMM，对齐的大矩阵启用，其他形状走原来的内核。同批数据配对实测从 `87.2` 提到 `115.2 ktok/s`，三次输出投影从 `82.0` 降到 `45.4 ms/批`，31 次更新后 17 组权重逐位相同。[基线剖析](results/ssm_training_check/s2_v4096/profile_base.json) · [优化后剖析](results/ssm_training_check/s2_v4096/profile_wide_short.json) · [权重对照](results/ssm_training_check/s2_v4096/parity.json)
- **扩展收敛试跑**：从 64M 检查点续训新语料 `[64M,80M)`，固定词表 / Chunk 映射、模型结构和 next-token 目标；4 个连续 4M 分片共 648 次更新，分片间保留同一进程内 Adam 状态。固定开发片段 `@257.2M` / `@258.3M`（各约 9.2k 字）基线 PPL 为 `35.60 / 35.04`，+16M 后为 `34.64 / 34.54`，CE 分别下降 `0.0273 / 0.0146`；区块配对 bootstrap 95% 区间分别为 `[-0.0373,-0.0168] / [-0.0317,0.0119]`，其中第二段改善尚不显著。训练采样 CE `3.5819`，实测约 `89 ktok/s`（仍低于 `100 ktok/s`）；训练用 BPTT 位置数为 `15,925,248`。这初步支持增加数据后仍可继续学习，但只有两个开发窗口，不能证明 256M 收敛，也未触碰封存集 `@260M`。模型快照和完整指标见 `results/ssm_training_check/v4096_scale_80m_run2/summary.json`，日志见 `results/ssm_training_check/v4096_scale_80m_run2.log`，复现实验脚本为 `scripts/lm/check_v4096_scale_convergence.py`。

- **80M→128M 扩展**：固定同一 `V=4096` Atom+Chunk 和 SSM，续训 `[80M,128M)`。从模型快照重建 Adam，12 个 4M 分片共 1,944 次更新，分片间连续使用同一 Adam 状态和余弦学习率（`0.0004 → 0.0002`）。固定开发窗口 `@257.2M / @258.3M / @257.7M / @259.1M` 共 36,747 个有效目标。按字符汇总的 PPL 从 64M 到 128M 为 `38.13 → 37.11 → 36.98 → 36.49 → 36.14`；128M 对比 80M 的四段 CE 均下降 `0.0222–0.0354`，四段配对区块 bootstrap 95% 区间均低于 0。训练到 128M 的开发集损失仍在下降；256M 收敛及前瞻决策质量需独立验证。封存集 `@260M` 未使用。结果和检查点见 `results/ssm_training_check/v4096_scale_128m/summary.json`，日志见同目录旁的 `v4096_scale_128m.log`。

- **128M→160M 扩展**：沿用四个固定开发窗口，从 128M 权重重建 Adam，以 `0.0003 → 0.0002` 续训 `[128M,160M)`，共 1,296 次更新。汇总 PPL `36.1436 → 36.1150 → 35.6915`。128M→144M 的 CE 变化 `−0.00079`（配对区块 95% 区间 `[-0.00436, 0.00279]`），144M→160M 为 `−0.01180`（`[-0.01532, -0.00830]`）。160M 相对 128M 的四段 CE 配对区间均低于 0，暂时的平缓没有延续到 160M。封存集 `@260M` 未使用。结果与快照见 `results/ssm_training_check/v4096_scale_160m/summary.json`。

- **160M→256M 已完成**。以 `0.0003 → 0.0002` 续训 24 个 4M 分片，载入时重建 Adam，随后 3,888 次更新连续使用同一状态。`95,551,488` 个 BPTT 位置用时 `808.73s`，训练吞吐 `118.2 ktok/s`。计入读语料、开发评测与保存快照后，从 160M 基线评测结束计 `882.98s`（`108.2 ktok/s`）。训练中观察到的系统进程峰值 RSS 为 `10.99 GB`。四个开发窗口汇总 PPL 从 `35.69` 降到 `34.72`，Top-8 从 `59.92%` 升到 `60.49%`。核心单测 `51/51` 通过。[训练汇总及快照](results/ssm_training_check/s2_v4096/retrain_256m/summary.json) · [训练日志](results/ssm_training_check/s2_v4096/train_256m.log)
- **封存验收已完成，两项质量目标均未达成**。冻结两份检查点和评测脚本后读取 `@260M`。`ev[5000:11000]` 的 5,990 个有效目标上，160M→256M 的 PPL 为 `35.10 → 34.31`、Top-1 为 `34.57% → 35.14%`、Top-8 为 `61.00% → 61.15%`。256M 减去 160M 的区块配对 NLL 差为 `−0.0228`（95% 区间 `[−0.0308, −0.0148]`），Top-8 差为 `+0.15` 个百分点（区间 `[−0.28, +0.55]`）。[冻结配置](results/ssm_training_check/s2_v4096/frozen_256m.json) · [封存报告及续写全文](results/ssm_training_check/s2_v4096/sealed_comparison.json)
- **固定提示配对续写**。同控制器、同采样种子，每条 100 字。P1 跳到银行内容，重复三字 `30 → 47`。P2 保持数据分析话题，重复三字 `20 → 48`。P3 写回「香港九龙仓集团」，同时出现公司名称循环，重复三字 `48 → 42`。256M 保留为下一字预测基线。后续质量实验先在开发窗口验证真实下一字的长历史增益，再复核续写中的上下文保持和重复。

### S3（P1-2 强化）：测试期惊喜度门控自适应与情景检索防复读
- **目标**：利用外部上下文中的高惊喜度信息进行受控适应，同时避免检索导致的重复和串扰。
- **验收**：长文档后段 PPL 优于冻结基线；情景目标召回提升且 3-gram 重复率不反弹；通过 KL / 置信下界护栏验证。
- **首轮检索对照**：固定 64M `V=4096` 检查点，在开发片段 `@259.32M` 选 12 个提示，各用两个配对种子续写 100 字。检索仅索引提示里已读完的 2–4 字模型块。关闭检索 / 首字提议 / 整段评分提议的目标字串命中为 `3 / 6 / 6`（每组 26 次目标机会），3-gram 重复率为 `8.63% / 9.91% / 9.91%`。首字与短语组有 23/24 条输出完全一致，短语组直接提交了 4 个目标字串。原型见 `results/ssm_training_check/scratch/run_s3_phrase_rollouts.py`。
- **瓶颈**：短语组检索到的目标覆盖 14/26，全部进入最终 Top-8，其中 4 次由检索采样写出。用参考续写的真实前缀复看 17 个目标位置，17 个都有符合距离条件的提示索引和后缀支持，只有 8 个越过上下文匹配阈值，且这 8 个都进入候选。优先验证检索键和候选混入强度，验收时同时检查内容片段命中与复读。惊喜度门控尚未接入。日志见 `results/ssm_training_check/s3_phrase_rollouts.log` 和 `s3_phrase_target_diagnosis.log`。
- **检索信号诊断**：修正参考前缀回放（避免重复推进已消费前缀，并跳过重叠目标）后，在 `@259.5M` 的 12 个提示中得到 20 个目标位置。20/20 的 chunk ID 与 `ContextualIntegrator.unit_atoms_` 映射完全一致，因此排除运行时 ID 错位。目标上下文分数仍全为 `0`：20 个目标只有 1 个在全局前向图中有入边，且该提示当时的活动槽没有连到任何目标；主要缺口是前向关联图对检索短语覆盖不足，而非 ID 映射。此样本上只有 5 处有同首字干扰；零分上下文的排序无信息，融合排序不能证明优于余弦。下一步应构造有明确同首字干扰的候选池并验证补充关联信号，另检查前向图的低频目标覆盖。数据见 `results/ssm_training_check/s3_retrieval_diagnostic.json` 与 scratch 脚本。
- **候选稀疏关联对照**：`scripts/lm/eval_s3_phrase_association.py` 只用 `[0,64M)` 统计候选短语之前 32 个解析单元中的共现，单次共现降权，排除与候选共享组成字的线索。`@258.0M` 校准和 `@259.2M` 验证各取 100 个真实前缀，每处 16–32 个已读候选并含同首字干扰，排除也吻合参考的嵌套短语。目标已知在候选池内，因此这里只评估排序。验证段目标非零覆盖从原图的 `43/100` 提到 `100/100`；训练出现次数不超过 1,000 的 12 例中从 `1/12` 提到 `12/12`，同首字 MRR 均为 `0.917`。校准选出的融合权重 `0.5` 在验证段整体 MRR 为 `0.372`，余弦为 `0.369`，Top-4 为 `40% / 41%`；同首字 MRR 为 `0.833 / 0.823`。验证段没有低频首字样本，稀疏信号暂不混入采样。下一轮优先收集低频且后缀不同的同首字案例，并比较最近上下文与全局活动槽的区分能力。结果见 `results/ssm_training_check/s3_phrase_association.json`。
- **状态与策略诊断**：`@259.2M` 固定参考前缀，分别取 100 个同首字干扰目标和 49 个低频首字目标。纯 SSM 从最近 32 字改为完整前缀后，目标首字 Top-8 分别由 `39/100 → 49/100`、`3/49 → 12/49`，低频组首字 NLL 由 `8.00 → 5.87`。屏蔽四头检查点的慢头读出，低频组 Top-8 仍为 `11/49`。低频组根部 Top-8 为 `10/49`，其中 39 个漏掉的目标有 30 个在纯 SSM 的 Top-16 以外。两步前瞻保留同一组 Top-8，在两个组的 Top-1 分别由 `14 → 19`、`5 → 6`。给定正确首字，100 例组中自生成模式的模型在发生分歧的字符处胜过干扰 `96/113`；低频组无可比较的同首字后缀。冻结读出用于诊断长程状态中的可读信息。学习改造使用同输入下有历史和短历史的预测差异衡量历史价值，训练和验收以全流样本及跨任务对照为准。数据见 `results/ssm_training_check/s3_state_policy_diagnosis.json`。
- **冻结状态读出初试**：固定 64M SSM，从 `[60M,64M)` 取 500 个远距复现位置和 500 个无需召回的位置，训练含空动作的候选读出。`@258M` 用随机前缀的空样本将误提议率校准至约 5%。`@259.2M` 的 184 个目标位置上，余弦、纯静态特征、第一层、第二层和双层读出的 Top-1 分别为 `51.5 / 62 / 72 / 88 / 83`；45 个低频首字目标为 `16 / 29 / 31 / 35 / 35`。第二层对照中，过门后正确提议为 `40/184`（余弦 `22.5/184`），但目标附近的空位置误提议升至 `18/184`（余弦 `10/184`）。随机前缀中，第二层正确提议 `2/12`，误提议 `6/148`（余弦 `3/12`、`8/148`）。此结果说明第二层状态含有可读取的历史信息。短语读出及其门控属于语言诊断，框架后续用可学习的历史利用策略衡量预测收益和使用历史的代价。脚本为 `scripts/lm/eval_s3_frozen_readout.py`，结果见 `results/ssm_training_check/s3_frozen_readout.json`。
- **输出逐字诊断**：在开发集复现三条历史续写，固定生成前缀做单机制消融。橄榄油两种子在第 44 和第 10 字采到「球」。纯 SSM 的「球」概率为 `1.98% / 9.95%`，前瞻后为 `18.83% / 21.12%`，移除工作记忆专家后为 `7.43% / 10.87%`，移除 SSM 融合后为 `38.44% / 23.84%`。上下文积分器把「橄榄」关联给「油」，也将「特」「级」的证据投影自「球队」给「球」。篮球案例中，`Skip` 后纯 SSM 的「写」排 622；结构候选「（」经前瞻从 `14.57%` 升到 `29.20%`。后续数字「1」的关联来自 `13/26/12/11`；第 91 字「日」靠上下文和工作记忆进入「日本」分支。只替换转题处的一个字并复用后续随机数，可改变接下来的 20 字。采样、候选融合、关联投影和自回归反馈均有具体证据。逐字轨迹与关键步见 `results/ssm_training_check/rollout_context_trace.json` 和 `rollout_context_focus.json`。
- **线索来源与前瞻门槛**：`scripts/lm/diagnose_rollout_evidence.py` 回放同一前缀并记录槽的最后写入范围。「特」和「级」分别来自提示第 221、222 字的同一处「特级初榨」；只合并它们对「球队」的边，「球」的上下文分归零，前瞻概率 `18.83% → 17.26%`、`21.12% → 19.19%`，仅第二种子改采「油」。两处局部索引仍偏向「球」（`45.90% / 36.52%` 对「油」），工作记忆主动注入另加约 `0.10` 原始分。在篮球第 91 字，「日」由外部「节」与自生成数字片段「01」共同支持。单独移除 `01 → 日`，根概率 `10.83% → 9.37%`、名次 `5 → 8`，前瞻概率却 `20.17% → 0.41%`。在关闭根部关联融合的同一次评分下，只将「日」换进第 5 个展开位置，根概率保持 `9.11%`，前瞻概率从 `0.41% → 17.20%`。优先检验通用的前瞻分数校准，以及结构单元信用是否沿匹配路径传递。结果见 `results/ssm_training_check/rollout_evidence_provenance.json`。

### S4（P1-1 收口）：`V=4096` 前瞻推理 GPU 合批
- **目标**：对候选分支状态推进与 readout 合批，减少逐分支推理开销。
- **验收**：前瞻延迟 `<15 ms/step`，输出分布与 CPU 参考保持既定数值一致性。

### S5（P2-1）：跨模态统一状态底座与分层预测
- **目标**：为 SSM 增加连续观测投影，验证语言序列与连续控制共用状态底座的可行性。
- **验收**：在 `DelayedCartPole(lag=2)` 和变物理基准上完成迁移评估，不降低既有 `369.3` 基线。
- **通用多步预测初试**：用同一起点的递归状态预测未来第 2、4 步的固定观测表示，辅助位置按时间选取。探针对照与联合训练使用相同数据和预测头，差别是辅助梯度是否更新共享状态。语言两组从同一四头检查点各训练 3,981,312 个位置。在两段开发集上，权重 `0.2` 的多步 MSE 下降约 `0.01%–0.02%`，下一字指标基本持平。权重 `2.0` 的多步 MSE 下降约 `0.07%–0.14%`，下一字 NLL 升约 `0.02%`。同位置的最近 32 字对照中，完整历史把基线 NLL 从 `4.625 → 4.532`、`3.690 → 3.522`，说明存在可利用的历史信号。
- **连续控制对照**：复用两层递归前反传和未来观测损失，以当前观测和已发动作预测后续观测。权重 `0.05` 下，两个配对初始化在同物理 `lag=2` 的两步 MSE 降 `8.2%–10.0%`，一步 MSE 升约 `1.0%–1.7%`；改变重力和杆质量后，两步收益仍为 `5.2%–6.1%`。结果见 `results/ssm_training_check/future_observation_control*.json`。
- **Flappy 跨任务结果与旧路径回归**：动作按生效帧对齐，区间权重 `0.5` 的两组初始化使 32 步定点阶段 NLL 下降 `0.279 / 0.238`，一步观测 MSE 约翻倍，结果限于离线预测。`d731005` 与当前版各自从头复训后，原生控制路径的 48 组留出配对逐局持平，均值 `695.6` 帧，最长 `4,082` 帧。该路径仍由线性世界模型推进，区间预测 SSM 尚未进入实际决策。[Flappy 区间训练](results/flappy_replay_check/phase17_short/interval_learning/report.json) · [从头复训配对](results/flappy_replay_check/fair_retrain_ab/comparison.json)

#### 通用长短程分层预测

##### 当前背景与瓶颈

- **两条状态链路**。提示压缩树用节点的观测摘要和记忆槽参与候选生成。阶段出口预测有独立的阶段编码与统计表。早期出口查询只读最近 32 字的单个叶标签，无法区分同一阶段的不同入口和停留过程。16M 改造已把叶相似性、上一阶段、停留步数和较早摘要接到影子查询。每个决策点只从已提交的历史准备一次，前瞻各层共享这个起点。
- **摘要质量已提高，仍需验证怎样用于长程目标**。16、32、64 步的首次出口预测在两段开发集上均改善。首轮校准选中近邻与入口/停留特征。较早 64 字摘要在固定时点的 64 步状态预测中更有用，这两种目标应各自校准。父类合并对父层自身的首次出口预测损失较小，近期优先级是改善节点摘要与转移读出。
- **候选动作证据稀疏**。两个开发窗口的三步真实前缀支持率约为 `11%–12%`，实际前瞻候选中叶层和父层分别为 `24.1% / 35.9%`。新摘要改善了同一批有支持样本的预测。未知动作路径仍保留未知概率。高层信号目前只记录，闭环续写与控制收益待验证。
- **在线树与底层反馈的 16M 配对**。在线树每 32 步关闭一个叶节点，相邻节点逐层合并，分叉共享已关闭节点。以全局均值、最近叶和最近四叶父节点预测后续两段的冻结观测摘要。高层读出拟合于 `[156M,160M)`，底层投影从零初始化并用下一字损失更新。两组从同一 160M 快照续训 `[160M,176M)`，各 651 次更新、15,998,976 个位置。高层预测的 MSE 相对只看最近叶的拟合基线下降 `0.03092 → 0.02783`、`0.03011 → 0.02753`。但两个开发窗口的下一字 NLL 分别增加 `0.00047 / 0.00054`，配对 95% 区间为 `[+0.00001,+0.00093] / [+0.00002,+0.00104]`。Top-8 配对区间均跨零。错配较早历史或在同一前缀关闭反馈后，两窗的 NLL 差也都跨零。训练吞吐 `118.3 → 115.8 ktok/s`，55 条核心与新增测试通过。按需回忆留到高层信号能稳定改善下一步预测后验证。下一轮优先检查冻结的区间均值目标保留了哪些对后续预测有用的信息。[配对报告](results/ssm_training_check/online_history_16m/summary.json) · [关闭反馈对照](results/ssm_training_check/online_history_16m/feedback_ablation.json)

##### 后续分层规划路线

- **摘要内容的同容量复核**。冻结 176M 对照 SSM，在 `@249.8M` 的 12,246 个真实下一字位置上拟合等容量读出。每 32 步存一个 24 维叶向量，分别取观测均值、叶内预测状态均值或叶末预测状态；保留相同的全局、叶、父层汇总，排除最近 64 步。两个独立窗口 `@252.8M / @255.2M` 各约 3,060 个目标，完整前缀比最近 32 步降低 NLL `0.198 / 0.182`。最近 32 步加预测状态均值后，相对最近 32 步的同模型基线变化为 `−0.0068 / +0.0100`，两窗配对区间跨零。仅置换较早摘要，损失增加 `0.0469 / 0.0330`，两窗区间在零以上。三种摘要接到完整历史基线后，NLL 都上升 `0.016–0.032`，配对区间均在零以上。预测状态摘要保留了部分与前缀匹配的信息，现有线性读出没有稳定恢复短历史的缺失信息，也没有补足完整历史。后续以独立窗口检验摘要能否预测完整历史相对短历史的下一字概率差，再判断是否值得重新接入底层反馈。[摘要内容对照](results/ssm_training_check/tree_summary_information/summary.json)

- **阶段级预测到短程选择的轨迹验证（2026-12-04）**。把高层估值深度作为唯一变量，固定 Flappy 世界模型、6 帧短程视界、束宽 16、风险与局部价值项以及全部 64 条终点候选，比较 0、1、8 阶段估值；阶段反馈只使用训练期真实阶段转移及 dopamine/pain。三个冻结模型、两个新开发窗口共 378 个配对起点。8 阶段估值相对 1 阶段估值在 21 个起点改变首动作，证明当前阶段链价值可以把短程搜索从局部排序上推开。两个被比较候选都落在已支持阶段、且纯局部与 1 阶段决策一致的严格子集只有 9 个。固定首个 6 帧后接相同实际动作时，这 9 对为 3 胜、3 负、3 平；只执行分歧的首动作，随后以同一 6 帧短程策略重规划，9 对全部打平。按每一步重新规划的 24 个世界 × 3 个冻结模型检查中，纯局部、1 阶段、8 阶段的平均生存帧为 `106.1 / 141.6 / 157.3`；8 阶段相对 1 阶段的配对均值差 `+15.8`，95% 世界重采样区间 `[−2.0,+35.7]`，尚不确定。阶段估值已改变规划排序，但远期目标跨多次短程提交的稳定收益尚未证实。[阶段候选与分支轨迹](results/flappy_replay_check/regime_guidance_trace_dwell6.json)
- **显式阶段需求仍未到达短程搜索**。`OnlineStageDemandProvider → StageDemandSelector → StageDemandHeuristic → beam rank` 的代码链路存在，目标会在阶段内保持并影响束保留排序。使用 5k 行训练的 seed 100/104 和相同三个新评估世界，实际调用选择器 224 次，全部以 `no_supported_nonterminal_sibling` 退出，rank hint 为 0；seed 100 的拒绝例中，候选目标类型在训练记录中曾以终局出现，因此被选择器安全规则排除，即使当前这条边是非终局转移也不能作为目标。[在线需求轨迹](results/flappy_replay_check/stage_demand_live_trace_100_5k.json) · [选择器拒绝样例](results/flappy_replay_check/stage_demand_rejections_100.json)
- **接下来的验证顺序**。先区分“目标阶段价值”和“安全抵达目标的需求”。改进目标可靠性与目标支持表示，使非终局边的证据不被同类型其他终局样本整体否决；保持 OOD/未知时 abstain。再在相同短程候选和预算下记录选定目标、每步需求分数、候选保留/淘汰、实际目标到达与反馈，并对照无需求和单阶段目标。验收需要同一长程目标在多次短程重规划中持续影响局部收益评估，且配对实际反馈改善。当前控制只在独立诊断中成立，显式需求 provider 没有激活，均未接入默认决策流程。

当前执行顺序见[真实下一字与长历史](#当前主线真实下一字与长历史)。下面保留分层规划的后续验证顺序。

- **策略采纳门的文本对照**。通用门按已完成评价单元的配对效用记胜负，复用 Wilson 下界。用 176M 普通 SSM 和摘要反馈 SSM 回放 64 个块，前 5 块中摘要分支赢 3 块，LCB 为 `0.383`。`0.15` 从第 6 块起采纳，`0.65` 全程保留基线。摘要分支全程胜 `25/64`，低阈值回放 NLL 增加 `0.00050`。冻结选择后在 `@255.4M / @258.8M` 复核，摘要分支 NLL 增加 `0.00085 / 0.00061`，配对区间均高于零。两条策略各续训 `[176M,180M)` 的 `3,981,312` 个训练位置和 162 次更新后，NLL 差为 `+0.00027 / +0.00025`，区间跨零。八条同随机数纯 SSM 续写中七条分歧，重复三字片段共 `49 → 63`。本轮保留基线。数据中归纳的结构规则也可作为候选，用同样的配对协议验证留出收益。[门控回放](results/ssm_training_check/history_policy_adoption/summary.json) · [续训与续写](results/ssm_training_check/history_policy_adoption/continuation.json)
- **策略采纳门的效应量改造**。`PolicyAdoptionGate` 现在要求固定评价预算内同时满足 Wilson 胜率下界与配对平均效用增量下界，并在第 16 个独立评价块冻结决策；效应量下界使用块级均值的正态近似，调用者提供同尺度效用。复用上述保存的块级 NLL 做冻结回放：首个 16 块中摘要分支胜 `7/16`，胜率 LCB `0.321`，平均 NLL 恶化 `0.000412`，效用增量 LCB `−0.001133`，`meta_lcb=0.15/0.65` 都选择普通基线。两个原复核窗均保持基线的 NLL 与 Top-8。结果在 [效应量门回放](results/ssm_training_check/history_policy_adoption/effect_gate_replay.json)，可用 [回放脚本](scripts/lm/replay_policy_adoption_effect_gate.py) 重算。此处复用既有评测记录，未重跑模型；正态近似结果用于方法筛查，实际新提案仍需在独立留出窗口复核。下一步把通用门接到数据驱动的结构提案上，评估原生任务效用与候选覆盖，不把语言模式写进门控规则。
- **通用门接入自发现的类转移提案**。以训练于 64M 语料的 `ClassLevelSequencePolicy` 为结构提案器，用同一 176M SSM、同一真实前缀和同一字符目标，冻结配置为 top-32、12 个类、类内局部权重 `0.5`、语义权重 `1.5`，提案分布以 `0.10` 权重加入 SSM。门在 `@257.2M` 前 16 块冻结；提案赢 `8/16`，Wilson LCB `0.379`，平均效用增量 `+0.00108`，但 95% 正态下界 `−0.00569`，所以保留 SSM。真实后继进入结构提案 top-32 的比例约 `49.5–50.0%`。其余校准窗 `@258.3M` 的 NLL 改善 `0.00890`（区块 bootstrap 95% `[0.00031,0.01804]`）；两个冻结复核窗的 NLL 改善为 `0.00594`（`[−0.00215,0.01494]`）和 `0.01491`（`[0.00585,0.02465]`）。Top-8 在两个复核窗改善 `0.337 / 0.426` 个百分点，区间均高于零。自由续写仍暴露风险：8 条同前缀、同随机数的 48 字对照有 7 条文本改变，重复三字片段合计 `46 → 85`；其中一条进入空格循环。对应位置的类转移将空格概率从 SSM 的 `0.512` 提到 `0.721`，融合后为 `0.533`；后续进入空格历史后，SSM 自身也把空格概率推至 `0.9` 左右。该提案降低观测路径 NLL，却未通过固定预算采用门，且采样样本显示循环放大风险，继续保持影子模式，不加语言专用抑制规则。数据和逐块分数见 [结构提案复核](results/ssm_training_check/structural_proposal_gate/summary_blocks.json)，固定随机数续写及逐步分布见 [续写分叉记录](results/ssm_training_check/structural_proposal_gate/rollouts_trace.json)；复现脚本为 [教师强制配对评估](scripts/lm/eval_structural_proposal_adoption.py) 与 [自由续写诊断](scripts/lm/eval_structural_proposal_rollouts.py)。下一步先改善候选分布的跨块校准与支持量表达，再用新的独立留出集和更大配对续写预算复核；`@260M` 未使用。
- **结构提案的跨块权重校准与扩展复核**。在 `@256.0M` 的 32 个连续块上，按四个连续折选择混合权重，测试 `0 / 0.025 / 0.05 / 0.10 / 0.20`，四折都选 `0.05`。独立 `@256.5M` 采用门使用 32 块，提案赢 `23/32`，Wilson LCB `0.634`，平均 NLL 改善 `0.01476`，效用下界 `+0.00573`；真实后继提案覆盖 `49.6%`，因此门通过。冻结权重在 `@259.4M` 复核，NLL 改善 `0.02180`（区块 bootstrap 95% `[0.01190,0.03520]`），Top-8 提高 `0.574` 个百分点（`[0.280,0.894]` 个百分点），提案覆盖 `48.7%`。随后在 `@259.5M`、`@259.55M`、`@254.9M` 三个窗口各做 24 对、每条 64 字、共享随机数的自由续写，固定权重 `0.05`、温度 `0.65`。重复三字片段合计 `511 → 340`（减少 `33.5%`）；72 对中 35 对减少、12 对持平、25 对增加，按窗口分层的配对 bootstrap 平均差为每条 `-2.38`，95% 区间 `[-4.85,-0.13]`。三个窗口的单独样本仍有差异：`@254.9M` 是 8/8/8（减少/持平/增加），因此不能据此宣称所有窗口和文本质量都稳定改善；当前只得到重复指标的正向证据。72 对文本均发生变化。提案仍只在文本脚本影子评估中启用，未修改运行时默认。完整校准、门控和确认分数见 [跨块校准报告](results/ssm_training_check/structural_proposal_calibration/summary.json)，续写见 [@259.5M](results/ssm_training_check/structural_proposal_calibration/rollouts_2595m.json)、[@259.55M](results/ssm_training_check/structural_proposal_calibration/rollouts_25955m.json)、[@254.9M](results/ssm_training_check/structural_proposal_calibration/rollouts_2549m.json)；复现入口为 [校准与确认脚本](scripts/lm/eval_structural_proposal_calibration.py) 和 [配对续写脚本](scripts/lm/eval_structural_proposal_rollouts.py)。下一步应在冻结参数下做更广的独立提示/窗口复核，并同时衡量参考后缀概率、可读性和重复，再决定是否将低权重提案接入在线策略；不以语言专用规则压复读，`@260M` 未使用。
- **256M 强基座上的结构提案续写复核**。使用 S2 `V=4096` 的 `ssm_covered_256m.pkl.gz`，结构提案仍来自原 64M 符号类模型，冻结混合权重 `0.05`、温度 `0.65`，在 `@259.5M / @259.55M / @254.9M` 各生成 24 对、每条 64 字，同提示共享随机数。72 对中基线/提案重复三字总数 `525 → 300`（减少 `42.9%`），34 对减少、11 对持平、27 对增加；按窗口分层的配对 bootstrap 平均差 `−3.125`，95% 区间 `[−6.194,−0.431]`。首处分歧中位在生成第 3 字，说明采样路径很早就改变；但抽查两路文本都明显脱离提示主题，重复指标没有证明上下文质量提升。对应同提示的 176M 记录为 `511 → 340`，跨检查点比较只作描述，不能视作质量显著改善。256M SSM 仍按原下一字目标训练，提案仅在生成评测时以 `0.05` 混合；`0.15` 是独立采纳门的 Wilson 胜率下界阈值，不是混合权重，也未用于这次 256M 评测门控。提案仍为影子评估。复现脚本支持 `--model` 指定冻结 SSM；汇总见 [256M 配对续写](results/ssm_training_check/structural_proposal_calibration/rollouts_256m_summary.json)，逐条输出见三个 `rollouts_256m_*.json`。下一步先诊断强基座首次分歧处的状态/候选评分，再决定是否继续调提案；质量评估加入盲评与上下文保持，不能只看重复数。
- **结构提案软目标蒸馏 32M 对照**。从同一 `64M V=4096` 检查点分别续训 `[64M,96M)`，比较普通下一字训练与 5% 结构提案监督。提案分布来自冻结的 64M 自发现类转移策略；每个监督位置以 `95%` 概率沿用真实后继，以 `5%` 概率从提案中采样，构成真实标签/提案分布软目标的无偏采样估计。两臂都训练 `31.85M` 个 BPTT 位置、1296 步、OpenCL，同学习率计划。两个留出窗上，提案监督后的纯 SSM NLL 分别比普通臂差 `+0.00723 / +0.00686`，配对区块 95% 区间 `[+0.00423,+0.01005] / [+0.00439,+0.00942]`；Top-8 变化 `+0.065 / −0.130` 个百分点。72 个配对续写中，普通臂/蒸馏纯 SSM/蒸馏加在线提案的重复三字总数为 `485 / 487 / 553`；各比较的分层 bootstrap 区间均跨零。提案监督臂的真实下一字 NLL 在两个留出窗都显著退化；自由续写却出现明显路径差异：普通臂与蒸馏纯 SSM 在 71/72 对文本不同，中位共同前缀仅 2 字；蒸馏纯 SSM 与在线提案在 72/72 对不同，中位共同前缀也为 2 字。重复指标的逐对区间仍跨零，不能据此给整体可读性排序。当前结论是机制改变了输出分布，但质量收益未证实；先保留影子评估，不接入默认训练或推理。另用四个自拟提示各续写 80 字，三路都很快转入泛化问答/百科模板，未稳定接住题意；蒸馏主要改变表层措辞，在线提案偶尔引入数字列表或空格段。[自拟提示对照](results/ssm_training_check/structural_distill_32m/custom_prompt_comparison.json)模型与逐块数据见 [32M 对照报告](results/ssm_training_check/structural_distill_32m/summary.json)，续写见 [三路径配对结果](results/ssm_training_check/structural_distill_32m/rollouts.json)，复现脚本为 [训练对照](scripts/lm/train_structural_proposal_distill_32m.py) 和 [续写评估](scripts/lm/eval_structural_distill_rollouts.py)。
- **完整历史分布差的独立复核**。冻结同一 176M SSM，在 `@249.8M` 拟合完整历史相对最近 32 / 64 字的状态差投影，比较三种相同容量的树摘要和知道真实状态差的 24 维投影参照。树摘要排除最近 64 字。新窗口 `@253.8M / @254.7M` 上，从最近 32 字扩到 64 字，NLL 降 `0.1035 / 0.0901`，从 64 字扩到完整前缀再降 `0.0785 / 0.0701`，两段的配对区间均低于零。以最近 64 字为起点，叶内预测状态均值使到完整分布的 KL 降 `0.00564 / 0.00602`（约 `8%`），换错较早摘要后新增 `0.01340 / 0.01629`，配对区间均高于零。真实下一字 NLL 降 `0.00780 / 0.00512`，第二窗区间跨零。知道真实差值的 24 维投影可使真实下一字 NLL 降 `0.01795 / 0.01493`。下一轮保持树跨度、读出容量和拟合目标相同，比较均值摘要与按模型预测误差保留叶内细节的摘要，复核时同时看原生 NLL 与完整分布复现。当前读出留在诊断路径。[分布差复核](results/ssm_training_check/tree_teacher_delta/summary.json)
- **候选路由与叶内加权的九组对照**。同一冻结 176M 检查点、32 步叶跨度、每叶 24 维以及相同的残差读出，比较均值、状态变化加权、惊喜度加权与固定汇总、余弦 Top-1 / Top-3 的组合。两个新窗口 `@251.6M / @256.45M` 各 3,058 个目标。固定均值相对最近 64 字降低 NLL `0.00960 / 0.00721`。两种加权在固定汇总上的 NLL 差均小于 `0.0002`，配对区间跨零。Top-1 / Top-3 相对同加权的固定汇总，NLL 配对区间都跨零，KL 增加约 `0.00036–0.00066`，两窗区间都在零以上。同树同节点年龄分布的错配路由还使 KL 增加约 `0.0004–0.0006`，说明余弦匹配携带少量信号，当前用它替换固定汇总会丢掉更多。直接提供真实状态差时，24、48、96 维投影分别恢复约 `23%/28%`、`35%/34%`、`50%/49%` 的长程 NLL 收益。保留固定摘要为对照，优先检验增加真正可用的摘要容量，以及按未来预测增量学习节点价值。当前路由与加权只用于诊断。[路由与加权报告](results/ssm_training_check/tree_routing_and_weighting/summary.json)

1. **学习并更新多尺度节点摘要**。逐步把影子接口验证过的字段带入持久节点状态，区分当前阶段附近的变化、阶段入口和历史摘要。以各任务的原生观测和反馈更新，模拟分支使用只读快照。分别验证定点状态、首次出口和停留时间，再决定父层需保留哪些子阶段差异。
2. **校准动作影响和共享证据**。在同一起点、同一高层目标下比较候选对其可达概率的增量。候选前缀按实际生效顺序对齐，包括延迟动作。用留出转移检验哪些前缀产生可共享的状态变化，比较精确前缀、抽象前缀和仅状态摘要的预测。分别报告覆盖率、未知概率和有支持样本上的增益。
3. **验证从高层方向到低层选择的闭环**。先做同前缀的影子排序，再做固定搜索预算的开关配对。分别记录候选保留、目标到达和任务原生指标。用 16M 或 32M 开发数据迭代并保留 `@260M` 封存集，随后用相同的学习与决策规则验证延迟控制和变物理。

##### 历史提交参考

| 提交 | 当时的改造与结果 | 本轮参考 |
| --- | --- | --- |
| `ffd17ac`（Phase 16） | `ControllableFeatureDemand` 从真实观测中发现具有预测价值的成对关系差，并用于需求估计。Flappy `cap=5000` 的 600 局均分 `564.9 → 1178.6`，未见 240 局 `634.1 → 1399.2`。见 [关系发现与需求估计](core/stage/feature_demand.py)。 | 用真实转移学习相对状态和可控关系，检验这些关系是否比单变量更能解释未来结果。 |
| `d731005`（Phase 17） | `OnlineWorldRefitGate` 在留出转移的残差达到改善门槛后更新世界模型，并同步刷新可控需求。相同 Flappy 评测口径下，600 局均分 `1178.6 → 1996.0`，未见 240 局 `1399.2 → 2512.3`。见 [残差门控重拟合](core/runner/world_refit.py)。 | 以真实预测误差决定是否更新，并在状态/转移模型更新后重新校准下游估值。 |

历史参数、评测划分和负对照可用 `git show ffd17ac:TODO.md` 和 `git show d731005:TODO.md` 查阅。Phase 17 同期把宏块前瞻延长至 `H=14..18` 的对照只有一个种子获得正收益，未达到合入条件。共享转移与证据回退的设计见 [多视窗转移设计](docs/multiview-transition-design.md)。

Phase 17 的残差门控在短评测预算下只做过一次检查：5 局约 390–551 帧时，留出相对增益 `0.2875` 未过 `0.30`。为避免小样本噪声触发换世界，门控现在同时要求留出干净行 ≥ `--world-online-min-clean-rows`（默认 `500`），且相对增益严格大于 `max(--world-online-refit-gain, z·SE)`（默认 `z=1.64`）；预算不足时保持基础世界不变（abstain）。同一份权重的 static/online 配对用 `probes/flappy_online_arm_probe.py`，避免每个臂重新训练造成的混淆。

按历史协议（6 训练种子 × `eval 200–299`，`cap=5000`，旧门控 `min_clean_rows=0, z=0`）在 `929108d` 上复跑：全量 600 局均分 `2330.8`（median `992.0`，p90 `5000`，`17024` passes），未见 240 局（`eval 260–299`）均分 `3604.9`；6/6 个种子都触发了世界重拟合（`rel_gain 0.3096–1.0`，干净留出行 `467–10921`）。因此 5 局 screen 的“从未触发”是评测预算问题，不是门控过严；新统计门在该规模下仍会接受全部种子，其中 `seed 102` 因首检 `clean=467 < 500` 会推迟到下一个 5 局边界。聚合脚本见 `probes/summarize_historical_run.py`。

单种子质量追踪（`probes/single_seed_quality_track.py`，seed 100，`eval 200–299`）：前 51 局均值约 `330–450` 帧，第 52 局（`eval 251`）起连续打满 `cap=5000`；世界重拟合在第 55 局才接受，因此该种子的跃迁由决策侧在线更新先行触发，长局带来的干净行只是让重拟合随后通过。`seed 101` 与 `seed 104` 则分别在重拟合后的下一局跃迁（第 `10→11`、`35→36` 局），重拟合是直接触发。同一机制在不同种子上有不同瓶颈顺序，单看总分无法区分。

逐局事件 trace（`--online-trace`，`probes/online_event_trace.py`）定位到 seed 100 第 52 局：`adaptive_active` 在该局首次由 `False` 翻 `True`，而 `begin_episode` 在 `evaluate` 之前调用，所以这是唯一能解释当局突变的**前置**事件。同局 `demand_updated` / `regime_updated` 也为真，但它们发生在 `evaluate` 之后（demand 每 4 局、regime 每 2 局），此前已多次例行更新且未引起跃迁，不能解释该局。世界重拟合到第 55 局才接受，是后续结果。结论：该种子的质量跃迁由 `AdaptiveSearchController` 解锁自适应加深触发。

反事实确认（seed 100，唯一改动 `--chain-meta-lcb 1.0`，保持 `--chain-adaptive` 但永不满足解锁条件）：前 51 局与原 run 逐位一致（`+0`），第 52 局不再跃迁（`482` 而非 `5000`），全 100 局均值 `367.6`（原 `2618.6`），没有一次打满 cap；世界重拟合始终未接受（`last_rel_gain=-14.247`）。因此原 run 第 55 局的 refit 是自适应解锁带来长局后的下游结果，不是跃迁原因。对照脚本见 `probes/compare_seed_runs.py`。

`meta_lcb` 扫描（seed 100，100 局，其余参数与历史 run 一致；`probes/meta_lcb_sweep_summary.py`）：`0.30` 均值 `4091.1`（92/100 局 active，持续解锁第 17 局），`0.50` `3022.8`（64/100，持续第 43 局），`0.65` `2618.6`（49/100，持续第 52 局），`0.70` `2527.4`（47/100，持续第 54 局），`1.00` `367.6`（0/100）。active 局的均值 `4429–5000` 帧，inactive 局 `207–339` 帧；最终均值随**持续解锁局数**推后单调下降，首次零星的 unlock（0.30/0.50 均在第 6 局）不决定跃迁。世界重拟合的接受局数与增益也随持续解锁推后：`20/0.804`、`45/0.977`、`55/0.971`、`55/0.383`、未接受。单 seed 结果不能直接改默认，下一步按协议做 3-seed screen。

3-seed × `meta_lcb` 矩阵（seed 100/101/105，各 100 局，`probes/meta_lcb_seed_matrix.py`）：均值（0.15 / 0.30 / 0.45）为 100：`4127.8 / 4091.1 / 2204.5`，101：`3099.5 / 2771.9 / 2724.6`，105：`2260.8 / 2209.0 / 2690.7`；历史 0.65 参考为 100 `2618.6`、101 `3404.2`、105 `579.0`。每个种子的最优点不同：100 偏好 0.15/0.30，101 偏好 0.65，105 偏好 0.45。0.15/0.30 相对 0.45 只有 `2/3` 同向（105 回退），相对 0.65 也是 `2/3`（101 回退）。`0.45` 在 seed 100 上因审计门把 active 压到 `46%`、持续解锁拖到第 69 局，均值反而不如 0.15/0.30；105 在 0.45 下 active `74%`、均值 `2690.7`，高于 0.15/0.30 的 `2261/2209`。结论：不做全局默认改动，下一步做 6-seed screen 或按种子/在线校准阈值，并优先检查审计门在弱种子上的阻塞行为。

6-seed × `meta_lcb` 矩阵（`probes/meta_lcb_six_seed.py`，每 seed 100 局，0.65 列为历史 600 局 run 的同 seed 切片）：均值（0.15 / 0.30 / 0.45 / 0.65）为 100：`4127.8/4091.1/2204.5/2618.6`，101：`3099.5/2771.9/2724.6/3404.2`，102：`1242.8/1245.6/1426.0/1488.1`，103：`619.2/533.6/451.0/2719.8`，104：`3174.9/3174.9/3174.9/3174.9`，105：`2260.8/2209.0/2690.7/579.0`。逐 seed 方向计数：`0.15 vs 0.65` = `2/6`（100、105 正），`0.30 vs 0.65` = `2/6`，`0.45 vs 0.65` = `1/6`（仅 105 正），`0.15 vs 0.30` = `4/6`。6-seed 聚合：0.15 `2420.8`、0.30 `2337.7`、0.45 `2111.9`、0.65 `2330.8`。**全局下调不满足 ≥5/6 同向，不改默认**：103 在低阈值灾难性回退（`2719.8 → 619.2/451.0`），105 反向（`579.0 → 2690.7`），104 对该阈值完全不敏感。下一步转向按种子/在线校准阈值，或解剖审计门为何在 103 上保护、在 105 上阻塞。

审计门解剖（`probes/audit_gate_dissect.py`，6 个定向 trace；trace 现在记录 `stage_ok/audit_ok`、决策时刻的 `stage_lcb/audit_lcb`、`base_median`、`audit_win`）：

- `100@0.45`：`stage_fail=54`、`audit_block=0`、`active=46`，持续解锁第 69 局；timeline 显示 `stage_lcb 0.275→0.460`，第 69 局过 0.45 才 active，audit LCB 始终 `0.833`。**stage gate 是唯一阻塞者**。
- `103@0.15`：`stage_fail=8`、`audit_block=0`、`active=92`（win 80 / loss 12），active 均值 `643.9`。前 5 局保守基线 `[312,152,72,232,472]`，`base_median=232`，`0.55×232=127.6`，所以 152 帧也算 win；audit 的 8 局 warmup 内早期回退被后续 win 稀释，第 8 局起 stage 放行后 adaptive 连续接管，**审计门没有机会刹车**。
- `103@0.65`：`stage_fail=57`、`active=43`、持续第 60 局；`stage_lcb 0.586→0.663` 过线后 active 直接 `5000`，保守段均值 `1254.7`。**同一个 refit（第 10 局、gain≈1.0）下，晚 50 局再启用 adaptive 就从 ~640 变成 5000。**
- `105@0.15` vs `0.45`：两者 audit 都几乎全 win（base_median 仅 `102–132` / `592–712`），差异来自 stage：`stage_fail 7 vs 26`，0.45 把 active 压到 74% 且 active 均值 `3229.3`（0.15 为 `2389.9`）。**stage 阈值在这里充当质量过滤器。**
- `104@0.15`：`stage_fail=5`、`audit_block=87`、`active=8`；第 14 局 `audit_lcb 0.357→0.214 < 0.25` 后永久阻塞，`base_median=312`，adaptive `152 < 0.55×312` 判 loss。**audit gate 在这里是保护者。**

结论：两个门负责不同失败模式。stage gate 决定“何时允许 adaptive”，其 LCB 轨迹是种子特异的；audit gate 只做“相对当前保守基线的灾难性回退保护”，而基线在 adaptive 连续后不再更新，只能看到早期保守值，无法比较“继续保守 + refit 后”的反事实，所以 103 的 600 帧 adaptive 被当成 win，直到永远回不到 5000。refit 在 103/105 的第 10–15 局就已接受（gain≈1.0），差异不在 refit 触发，而在 adaptive 介入时机与审计基线。

强制 warmup 反事实（seed 103，`meta_lcb=0.15`，`--adaptive-min-episodes K`，`probes/delay_sweep_summary.py`）：K=0 均值 `619.2`，K=20 **`3822.0`**，K=40 `3209.9`，K=60 `2675.3`，K=80 `2096.8`；0.65 参考 `2719.8`。分块均值：K=20 在 21–40 局直接到 `4045`（保守段只有 `1174`），随后稳定在 `4859–4969`；K=40/60/80 只是把同一段收益往后推。说明 refit（第 10 局）后约 20 局足够让在线模型成熟，再启用 adaptive 最优；**103 的问题是 adaptive 介入过早，不是 0.15 阈值本身**。下一步在 6 seeds 上验证 `meta_lcb=0.15 + --adaptive-min-episodes 20`。

6-seed 低阈值 + warmup（`0.15 + --adaptive-min-episodes 20`，`probes/warmup_six_seed.py`）：均值（0.15+W20 / plain 0.15 / 0.65）为 100：`3870.4 / 4127.8 / 2618.6`，101：`3481.0 / 3099.5 / 3404.2`，102：`1488.1 / 1242.8 / 1488.1`，103：`3822.0 / 619.2 / 2719.8`，104：`3007.2 / 3174.9 / 3174.9`，105：**`531.1` / 2260.8 / 579.0**。方向 vs 0.65 = `3/6`（100/101/103 正，104/105 负，102 平），vs plain 0.15 = `3/6`。聚合 `2700.0`（0.65 `2330.8`，plain 0.15 `2420.8`）。分块显示两个阵营：100/105 的早期 adaptive 是 bootstrap（plain 首 20 局 `639/311`，W20 只有 `264/189`），warmup 会饿死；101/103 的保守起步更好（W20 首 20 局 `2433/344` vs plain `2135/193`）。固定 K 不是通用解；per-seed oracle（在 plain 与 W20 间选优）均值 `3059.1`，比 0.65 高 `728/seed`。下一步转向条件化 warmup（用早期保守段趋势/审计证据决定是否延迟），而不是再调固定 K。

周期保守探针（`--adaptive-probe-every 10` + `meta_lcb=0.15`，6 seeds）：100 `2165.4`（plain `4127.8`），101 `3384.8`（`3099.5`），102 `1366.2`（`1242.8`），103 `529.4`（`619.2`），104 `3174.9`，105 `2177.4`（`2260.8`）；方向 vs 0.65 = `1/6`，聚合 `2133.0`。诊断：100 的 `stage_fail=62`、`audit_block=0`——探针局仍被喂给 regime/stage updater，把 stage LCB 压低，反而阻塞 adaptive；103 的 `active=85`、`audit_block=0`——所有保守局的全历史中位数太慢，探针没能把基线抬到足以判 adaptive 为 loss。**朴素周期探针不可行**；下一步需要 (a) 探针局不更新 stage gate（只刷新 audit 基线），(b) audit 基线改为最近 K 个保守/探针局的窗口。

探针修正版（`observe_stage=False` + `--adaptive-audit-window 5/10`，seeds 100/103/105）：100 `3640.1`（plain `4127.8`；`stage_fail` 从 62 降到 18），103 `865.1`（plain `619.2`），105 `2135.3`（plain `2260.8`）；window 5 与 10 的逐局帧数完全相同，只改变了若干 `base_median`（如 ep31 `232 vs 192`），没有翻转 win/loss。原因：**单局保守探针不是“持续保守”的反事实**——它是从 adaptive 条件状态切一局，生存只有 `72–1015`，不是 W20 里连续保守 20 局后的 `344→1174→2093`；所以 `base_median` 仍在 `232`，audit 不会刹车。阶段隔离本身有效（100 从 2165 回到 3640），但单局探针不足以估计保守潜力。下一步：**块级 A/B**（前 10–20 局保守 vs 10–20 局 adaptive，比较后 commit），或 shadow conservative agent。

K 策略组合最小版（`--chain-portfolio`，池 stable 3/4、t1 4/6、t2 5/6；首步 plan cost 影子评分 + UCB + 每局强反馈；seeds 100/101/103/105）：均值 `367.6 / 3375.5 / 1841.7 / 532.0`，vs 0.65 = `0/4`。选择分布：100 stable 96、101 stable 50/t1 48、103 t2 84、105 stable 39/t2 57。诊断：(a) 首步 plan cost 与整局生存不对齐，100 被锁在 stable；(b) 固定深度臂不等价于 adaptive 策略——`adaptive_chained_result` 在深 tier 用 `risk_weight=0.0`，组合里的 `chained_shallow_result` 仍用 `risk_weight=1.0`，105 的 t2 只有 507；(c) 每局反馈以全局近期均值为基线，会强化平庸，stable 只被单局尝试，无法形成 103 的保守+refit 长段。下一步：用 rollout 生存作为影子值、把臂定义为真实策略变体（含 risk_weight/逐步 gating）、用稳定基线做强反馈，或做块级 regime 选择。

组合 v2（rollout 生存 + 真实 `risk_weight` 臂，seeds 100/101/103/105）：100 `4083.5`、101 `3893.3`、103 `1025.0`、105 `2254.5`；vs 0.65 = **3/4 正向**（100 +1465、101 +489、105 +1676；103 −1695）。选择几乎全是 t1（97/100），stable 只 1–3 局，t2 0–4 局；各臂 survival：100 t1 4204、101 t1 3996、103 t1 1054 / stable 112、105 t1 2365。结论：rollout + `risk_weight=0.0` 修正有效（105 从 532 回到 2254，100/101 也超过 0.65），但逐局 UCB 会锁在局部最优 t1；103 的 stable 只试了 2 局，无法展示“持续保守 + refit → 2719”的潜力。下一步必须做**块级 regime 选择**（每臂连续 10–20 局），而不是逐局选择。

块级组合（`--portfolio-block 10`，seeds 100/101/103/105）：100 `4083.5`、101 `3737.8`、103 `658.6`、105 `2254.5`；vs 0.65 = `3/4`。块序列：100/101/105 从第 1 块起锁 t1（100: 218→617→5000…；101: 336→4362…；105: 137→490→1200→2904…）；103 的 block 4 试了 stable（`400.6`, W），但 block 5 的 t1 拿到 `1040.5` 又赢回，之后 t1。结论：10 局的 stable 块仍看不到 refit 后的 `1174/2093`；且该 stable 块是在 20 局 t1 之后插入的，状态/需求与 W20“从第 1 局就保守”不同，不能直接复现保守潜力。t1 是 100/101/105 的强默认；103 需要更长的保守段（20–40 局）或状态依赖的反事实估计。

补上 `0.15 + W20` 对照（此前组合表遗漏，用户指出）：4-seed 子集（100/101/103/105）均值：0.65 `2330.4`、plain 0.15 `2526.8`、`0.15+W20` **`2926.1`**、组合 v2 `2814.1`、块级 `2683.6`；per-config oracle `3526.0`。**W20 仍是这 4 个种子上最好的单一配方**：它拿到 103 的 `3822`，代价是 105 的 `531`；组合 v2 拿到 105 的 `2254`，代价是 103 的 `1025`。105 在 W20 下崩掉不是“少 20 局”，而是早期 adaptive 是 bootstrap：W20 分块 `189/261/552/476/1177`，plain `311/2367/2761/2693/3173`；保守前 20 局改变了 demand/regime/refit 的在线状态，21 局后 adaptive 也回不到 2367。

路径依赖复核（2026-11-30）：103 的 W20 在第 31–40 局是 `5000,5000,5000,4552,5000,4878,5000,5000,5000,5000`（~`4943`），plain 是 ~`551`，块级 stable 在第 31–40 局才切保守只有 `400.6`；三者 refit 都是第 10 局、gain≈1.0。105 的 plain/W20 refit 都是第 15 局、gain≈1.0（clean `717/681`），前 10 局几乎相同，分歧从第 19–27 局爆发：plain 第 27 局 `5000`，W20 仍 `72–393`。结论：**arms 是 path-dependent policies，不是可中途切换的稳定策略**；`stable` 的 `4943/2719` 只属于“从第 1 局 conservative”，`t1` 的 `4083/2254` 只属于“从第 1 局 adaptive”，中途切换只能得到 `400/733` 的混合状态。这解释了 per-config oracle `3526` 为什么无法通过中途 bandit/block 达到；regime 选择必须在第 1 局或跨并行实例完成。

下一步（meta-regime）：不再在单条 episode 流上中途切换，而是二选一：

1. **开局早期信号 + commit**：用前 5–10 局的保守/自适应生存趋势、refit 是否接受及 gain、stage LCB 轨迹、demand/regime 更新速率，预测这个种子属于“保守+refit”还是“早期 adaptive”regime，然后整段 commit；关键是这些信号必须在**不执行另一条轨迹**的情况下可用，否则仍会落入路径依赖。
2. **并行实例比较**：在多个世界/种子上同时运行 conservative 和 adaptive 两条轨迹，用跨实例的结果选 regime（现有 6-seed benchmark 本质上就是这件事）；单条流上的 bandit/block 不能替代。

验收：任何早期 commit 规则都必须仅依赖切换前可观测信号，并在独立世界/种子确认集上稳定优于固定策略；跨实例选择也必须用独立确认集验证。per-config oracle **`3526`** 只作事后上限参考，不视为在线可达目标。若两条路线都未通过确认，则保留默认配置，不继续按同一批种子调参。

Route A 首轮同前缀分叉筛查（2026-11-30）：新增 `probes/meta_regime_commit.py`。每个种子先用同一个保守策略跑 5 或 10 局，记录前缀生存趋势、stage LCB、refit gain/干净样本数与在线更新量；随后完整复制同一在线状态，分别以 `meta_lcb=0.65/0.15` 续跑相同的 40 个评估世界。使用当前统计门 `min_clean_rows=500, z=1.64`，不以 seed ID 或另一分支结果参与前缀判断。报告为 `results/flappy_replay_check/meta_regime_commit_40ep.json`。这是筛查实验，40 局不作最终性能验收。

| 种子 | 前缀局数 | 前缀均值 | stage LCB | 干净行 / refit gain | 续跑 `0.15 − 0.65` 均值 | 自适应局数（0.65 / 0.15） |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 5 | 472.6 | 0.184 | 645 / −1.891 | −112 | 2 / 37 |
| 100 | 10 | 496.3 | 0.421 | 1352 / −3.929 | −628 | 0 / 27 |
| 101 | 5 | 233.4 | 0.804 | 0 / 尚未估计 | −27 | 38 / 40 |
| 101 | 10 | 273.3 | 0.695 | 743 / −0.182 | −2130 | 4 / 40 |
| 103 | 5 | 472.2 | 0.205 | 642 / −0.029 | +53 | 0 / 8 |
| 103 | 10 | 688.3 | 0.223 | 1874 / −0.529 | −471 | 0 / 25 |
| 105 | 5 | 168.2 | 0.804 | 0 / 尚未估计 | 0 | 40 / 40 |
| 105 | 10 | 120.6 | 0.867 | 0 / 尚未估计 | 0 | 40 / 40 |

初步判断：stage LCB 在 5/10 局能分开 103 与 105（约 `0.20` 对 `0.80+`），但它只说明当前门是否会放行，未证明“放行后更有利”。103 的低门槛在第 10 局分叉后续跑反而落后；105 两种门槛最终都放行且表现相同。100/101 在第 10 局的低门槛分支明显更差。当前统计 refit 门下，100/101 的两分支都在续跑中接受 refit，103/105 的分支都未接受；旧版 `0.15+W20` 和 oracle 数据不能直接作为本轮分叉的质量标签。**本轮不选新门槛、不改默认参数**。成对 refit 门消融已完成，见下段；上一次漏开真实转移记录的中止批次作废，正式结果使用 `record=True` 的分叉报告。

`103/105` refit 门消融已完成（同一前缀、同一分支预算，统计门 `min_clean_rows=500,z=1.64` 对历史门 `0,0`，40 局/分支）。两个种子第 10 局前缀都未 refit；103 的估计 gain 为 `−0.529`，105 当时未达到可估计样本数。之后 105 的历史门在 491 行时估计 gain 为 `−4.243`，统计门因未达到 500 行而不做估计；两边都未接受 refit。门切换没有改变任何一条续跑的帧序列：103 的 `0.15−0.65` 均值差均为 `−471.5`，105 均为 `0`，四条轨迹都未 refit。**这排除了“统计置信门单独阻断 105 bootstrap”的解释**，当前前缀下没有通过 `0.30` 相对增益门槛的重拟合证据。报告：`results/flappy_replay_check/meta_regime_refit_ablation_40ep.json`。因此 Route A 暂未形成可用的 commit 规则；stage LCB 能描述门状态，却没有在本轮预测自适应的实际收益。随后执行了 Route B 首轮独立实例评估，见下段。

Route B 校准集独立世界评估（2026-11-30）：新增 `probes/meta_regime_parallel.py`，六个已有训练检查点各自复制出 `meta_lcb=0.65` 与 `0.15` 两个独立在线实例，从头依次跑前轮未使用的相同世界 `300–399`，每个策略 100 局，当前统计 refit 门。全局均值为 `1450.7 → 1499.1`，自适应阈值的平均配对变化 `+48.4` 帧；按训练种子聚类重采样 95% 区间约 `[-828,+1070]`，包含零。种子方向仅 `2/6` 为正、`1/6` 平、`3/6` 负，种子差值中位数 `−79.7`。逐种子均值（保守阈值 / 低阈值）为：100 `429/2676`，101 `2931/1327`，102 `124/138`，103 `1613/1454`，104 `3490/3283`，105 `117/117`。增益主要由 seed100 驱动，seed101 的反向损失也很大，不能据总均值把全局默认改为 `0.15`。


refit 时点（`0.65 / 0.15`）分别为 seed100 `45/30`、101 `45/45`、102 `15/15`、103 未触发、104 `5/5`、105 未触发。seed100 与101在相同 refit 时点下结果方向相反；seed105 两边全程逐局同分。低阈值让更多种子更早/更多启用 adaptive（例如 seed100 `26→57` 局，101 `32→95`，103 `0→29`），收益仍高度依赖种子。校准集只用于固定候选 `0.15`，确认集不再调参。`@260M` 文本评测封存规则不受此控制任务实验影响。

Route B 独立确认（世界 `400–459`，每策略每种子 60 局）：按 `300–399` 的总体均值预先选定低阈值 `0.15`，并在新实例状态上重新配对比较。保守 / 自适应全局均值为 `1433.7 / 1410.8`，低阈值变化 `−22.9` 帧；种子聚类区间约 `[-918,+660]`。方向为 `3/6` 正、`2/6` 平、`1/6` 负。逐种子差值 `0.15−0.65`：100 `+1136`、101 `−2043`、102 `0`、103 `+206`、104 `+563`、105 `0`。seed104 在确认集相对校准集翻转，确认集没有复现低阈值的总体优势。报告：`results/flappy_replay_check/meta_regime_confirmation_400_459.json`。**Route A 未得到可用早期 commit 规则，Route B 的单一全局阈值也未通过确认；保留默认 `0.65`，不做参数改动。** 当前结果说明需先提升跨实例的策略识别/收益估计可靠度，之后再扩大策略池；继续搜索单一固定 LCB 阈值缺少依据。

跨任务复核（2026-12-01，`--env` 同一套 CLI，零任务分支；详见 [cross-task-generalization.md](docs/cross-task-generalization.md)）：

- **CartPole（语义对齐：frames=平衡时长）**：3 seeds × 50 局（`eval 200–249`, `cap=500`, `steps=5000/epochs=5/nodes=5000`）均值 0.65 `54.7`、W20 `53.5`、plain 0.15 `50.8`、块级组合 `46.2`、强制 `meta_lcb=0.0` `45.6`；随机 `19.6`。**0.65 最好**，与 Flappy 上 0.15/W20 局部占优相反；块级组合和强制 early-adaptive 都变差。归档的 CartPole `369.3`（6×50, cap=500, `phase12_full_online`）未被当前栈复现（最好 `54.7`，`0.0` 也只有 `45.6`），需要配置审计，先不称为回归。
- **CartPole 变物理基准（2026-12-01，长在线口径）**：归档的 CartPole 数字来自**长在线**运行，不是一次拟合后打几个 world。`probes/cartpole_online_screen.py` 重建了该协议：chained adaptive（chunk 2、hops 3、beam 4、max hops 5、wide 6、`meta_lcb=0.65`）+ 每 2 局更新的 regime continuation（8 regimes、dwell 3、6 stages、`abstain_lcb=0.45`）+ 在线 controllable demand（权重 0.10、每 2 局、EMA 0.30）+ warm-up。**seed 100、50 局、cap=500：mean `397.6`、median `500`、`33/50` 打满、warm-up 后 `458.9`**，对应归档 `369.3`（median `477.5`、`140/300` 打满）；cap=2000、60 局同 seed 继续爬升到 mean `902.9`、最后 10 局 `1194.0`、max `2000`。**归档的 `1996.0 / 2512.3` 是延迟控制（Flappy）基准，不是 CartPole。** 变物理通过 `physics` / `eval_physics`（`--cartpole-gravity/--cartpole-masspole` 与 `--eval-cartpole-*`）只换适配器。**6-seed、50 局（50 worlds）、cap=500、逐局配对**：gravity×1.25 `-12.7`（se 63.8，4/6 seed 更差）、gravity×0.75 `+54.9`（se 60.4，2/6）、masspole×1.5 `+29.6`（se 57.8，3/6）——**没有任何偏移通过 5/6 同向规则；seed 间差异（-196.6 到 +199.8）远大于偏移均值**。逐 seed 看，接近 cap 的 seed（383/442/433）只能下降，nominal 本来失败的 seed（128/127）在几乎任何变化下都上升（masspole 下 +299.2），cap=2000 的 3 seed 仍是 `-612.9 / +253.4 / +544.1`。**结论：长在线下 stage/regime/demand 的在线更新把变物理吸收到 seed 方差以内。** 早先的**短屏**（`probes/cartpole_physics_screen.py`，一次拟合、10 worlds、`search`、无在线更新）曾给出 regime 0.65 在 gravity×1.25 上 5/6 变差，但那是另一套协议，结论不迁移。机制层面仍成立：**裸 `--decision chained`（不接 phase-12 在线栈）在 CartPole 上退化为恒 action 0（10.1 帧，action rate 0.0–0.22）**，长在线屏必须用完整栈；**`--world-variables` 在长在线下不再增益**（nominal `+2.8`、gravity×1.25 `-19.9`、gravity×0.75 `-20.5`，仅 1–2/6 seed 为正），短屏的增益来自缺少在线 regime/demand 更新，故保持 opt-in。在线世界重拟合在短屏中验证为“预测增益≠控制增益”（7.6%/31.1% 预测改善，控制 `58.6→53.3`、`70.0→70.8`）。
- **通用学习曲线（2026-12-01）**：同一 trainer/evaluator/planner、无任务分支，三个结构不同的适配器随预算提升（`probes/cross_task_learning_curve.py`，3 seeds × 10 worlds，epochs 5、nodes 5000、coverage 0.1）。**CartPole**（frames，随机 `15.4`）：1500 `106.4`、5000 `126.5`、10000 `112.6`；**seq64**（matches，随机 `1.5`）：`6.3 → 8.7 → 8.9`；**text**（matches，随机 `16.2`）：`136.6 → 211.7 → 226.6`。所有任务在最小预算就远高于随机；seq/text 单调并在 20000 饱和，CartPole 1500→5000 有增益、10000 在 seed 噪声内持平（`146.2/101.6/89.9`）。决策模式属于任务适配器：CartPole 用 frame MPC `search`，64/256 动作的 seq/text 用 `chained` beam（低预算下 unpruned search 病态慢）。顺带修复 `_transition_table` 的 action 计数器：由已观察动作推断的 `action_space` 会在后续遇到更大动作时越界（seq64 200 步，action `63` vs 宽度 `62`），现按观测最大值扩容，并有回归测试 `test_action_beyond_inferred_space_grows_the_counter`。
- **记忆任务：cue → delay → response（2026-12-01）**：新增 `--env memory` / `memory_visible`（`core/env/memory_env.py`，4 个 cue、隐藏 3 帧、120 帧 = 20 trials；观测 = cue one-hot + 上一步动作 one-hot + phase/result/correct/alive）。**任务本身正确**：脚本 oracle `20/20`、随机 `5.8/20`、固定答案 `5/20`。同一栈 5000 步、chained、3 seeds × 5 worlds：`memory_visible` **4.93**、`memory` **4.80**，**均处于随机水平**；回放显示策略对任何 cue 都答 action 0。诊断：在 response 状态，学到的 value 对正确动作略高（dopamine `2.31` vs `2.08`），但 planner 的第一目标是 risk（`pain 0.29` vs `0.36`），字典序上 action 0 胜出；`risk_weight=0` + 单步穷举能到 `8.2/20`，两步 `5.7`；关闭 value/curiosity/action-edge 或把 `action_edge_weight` 提到 1.0 都不改变结果。**结论：暴露两个缺口——(1) 没有“活”的工作记忆（隐藏 cue 期间状态完全相同，按构造不可解）；(2) 缺少动作-结果读出（planner 评的是下一状态价值，而答案的奖励在转移里）。** 对压缩树做了核查：`stage_memory=True` + `stage_tree_value_weight=0.5/1.0` 结果完全不变；在 memory 任务上拟合出的 `PredictiveStageTree` 只有 **1 个 root / 1 个 node**，`make_stage_tree_value` 对所有端点返回常数 `0.5`，因此无法区分候选。**压缩树本身是对的方向**（多帧蒸馏成父节点、保留 entry/mean/delta 和 role slots，语言路径里有自顶向下的置信门控 attention），但控制路径里它 (a) 离线拟合，(b) 描述子是 32 帧的 mean/recent，单帧 cue 被平均到约 `0.04`、被单调时钟淹没，(c) 只作为端点阶段值使用，不是每次决策都读的在线记忆。**下一步：让压缩树在线按 episode 构建，并把 attention 后的父节点摘要/slots 作为帧级决策的状态通道，同时用 salience/slot 描述子保留单帧关键事件。** 已实现 `core/memory/live_stage_memory.py`（open stage entry/mean/length + 最近 closed 节点，边界由“观测变化 / 长期每维尺度”触发，`--live-memory-nodes/--live-memory-threshold`）；真实 episode 回放确认 cue 在延迟期间已可从节点 entry 读到。**但结果没有变化**：`memory_visible` 为 `4.8/5.2/5.0`、`memory` 为 `5.4/4.8/4.6`（seeds 100/101/103，各 5 worlds），随机 `5.8`、oracle `20`。**因此瓶颈已定位到决策层：planner 的 step 分数以 risk 为主，没有即时奖励项**，无法把“状态里有 cue”转成动作选择。下一步应加显式动作-结果（outcome）项。
- **显式动作-结果项已实现（`--outcome-weight`，默认 0，2026-12-01）**：在 plan 的每一步加入“落地状态的学得 valence”（`cost += -w·dopamine(next_state)`），`search` 与 `chained` 都支持；并修正 chained 的中间剪枝——原先只按 `cum_risk` 排序，会把“奖励高但风险略高”的分支提前剪掉，现在把 `cum_outcome` 一并纳入排序。**默认栈回归（outcome=0）逐位一致**：CartPole seed 100 `[81,43,104,109,106,92,107,101,75,117]` mean `93.5`，pendulum seed 100 `[209,400,400]`。**开启后行为确实改变**（seed 100，3 worlds）：`memory_visible` chained 3000 步/beam4 从 `5/3/5` 到 `8/9/6`，`memory` 从 `5/4/6` 到 `6/9/3`；`search` 单步从 `2/4/3` 到 `6/8/7`。但**不稳定**：5000 步/beam8 回落到 `memory_visible 6/3/7`、`memory 6/3/8`（约随机 `5.8`）；10000 步 beam8 仍在跑。**当前结论：outcome 项能改变策略，但不足以稳定解决该任务；需要检查 value 读出的支持/校准，而不是继续调搜索参数。** 提交 `fbe47b7`（实现与回归）。
- **统一跨任务基准（2026-12-02）**：`probes/cross_task_benchmark.py`，一条命令跑 6 个任务、对齐随机基线、写 JSON 基线，`--check` 做回归门（按任务容差）。3 seeds（100/101/103）：CartPole `126.5`（随机 15.4）、seq64 `8.7`（1.5）、text `211.7`（17.1）、pendulum `371.2`（58.0）、memory `4.9`（4.4，仍随机水平）、MountainCar goal rate `1.00`（0.00）。memory 行使用在线记忆 + outcome 项，MountainCar 行使用演示势能；除 memory 外均远高于基线。基线存于 `results/cross_task_benchmark.json`。**新增 `cartpole_pomdp`（隐藏速度）**：随机 `15.4`、无记忆 `12.6`、记忆 2 节点 `11.5`、记忆 4 节点 `11.5`（两者帧序列逐位相同）——**在线记忆没有恢复部分可观控制**，与 memory 任务同一结论：记忆能把信息放进状态，但 value/决策层不会用。3 条单测（观测维度、动力学不变、带记忆冒烟）。
- **在线记忆为什么在 POMDP 上失效（2026-12-02，诊断）**：`probes/live_memory_diagnosis.py` + `probes/live_memory_causal.py`。三个独立测量：**(1) 边界检测**：稳定 500 帧 CartPole 流（`[x, theta, clock]`）只触发 **2 次**边界且都在启动瞬态（step 0/1，clock 步进遇到 `ref_var=0`），p90 surprise `0.12`（阈值 2.0）——向量退化为「开局 entry + 全程均值 + 两个启动 closed 节点 + 零填充」，没有最近帧；memory 任务每局约 92 次（cue 是离散翻转），所以它是事件检测器，不是连续状态记忆。**(2) 信息量**：ridge 从观测预测隐藏 `(x_dot, theta_dot)`，base `R²=-0.25/-0.10`，base+memory `-184/-75`，base+delta `0.74/0.67`；memory 的最大单维相关与 base 相同（`0.666`，clock 趋势）。**(3) 因果**：同一模型 eval 时清零 memory 块 `11.5` vs 原始 `11.3`，写入真实速度 `10.0`（3 seeds × 10 worlds）；训练时直接追加真实速度得到 `100.2`（`103.5/129.2/68.0`，随机 15.4）。memory 任务上清零 `6.13` vs 原始 `5.07`。**结论**：记忆块既没有当前帧信息，决策层也不读它；追加当前速度可解，但历史差分永远晚一帧（50Hz 下 `obs_t-obs_{t-1}` 是 t-1 的速度），训练在滞后速度上只有 `18.5`，而用当前速度训练、eval 时换成滞后速度仍有 `86.5`。**完整预算对照（3 seeds × 10 worlds）**：live `11.3`、delta `14.9`、scaled `13.6`、extrap `15.3`、aligned `15.9`、滞后真速度 `20.2`、当前真速度 `100.2`；真速度加 `σ=0.2` 噪声 → `19`（500 步）、两遍线性 observer → `16.4`、lookahead 平滑训练 → `14–26`（终局 transition 的速度不可观测，混入旧值会污染世界模型）。**决策层要求近似精确的当前帧潜状态，任何因果估计都晚一帧或有噪声。** 下一步不是再加 append 适配器，而是**显式信念/状态估计器**（前向模型 + 观测校正 + 不确定性），并提升决策层对状态误差的鲁棒性。
- **时序记忆组件（`--temporal-memory`，默认关，2026-12-02）**：`core/memory/temporal_memory.py`——部署时追加因果差分 `obs_t-obs_{t-1}`，离线采集后把训练行重写为 `obs_{t+1}-obs_t`（lookahead 平滑），策略仍因果运行；世界模型用 `world_drop_terminal` 跳过终局行。结果（cartpole_pomdp，3 seeds × 10 worlds，5000 步）：coverage 0.1 → `34.1`（46.7/23.1/32.6）、coverage 0.02 → `28.1`（28.6/28.1/27.7）；特权当前速度训练 + 因果部署 → `63.3`；平滑训练 + 真值终局目标（仅诊断，500 步）→ `91.7`。**终局 transition 的出射速度不可观测**，这是剩余差距的主因；组件保留为 opt-in，默认栈不变（CartPole 冒烟仍为 `76.0`）。4 条单测（`tests/test_temporal_memory.py`）。**时序上的关键约束（2026-12-02 补充）**：动作延迟 1 帧（当前状态）仍有 `86.5`，而“对齐到上一帧观测”的表示只有 `15.9`（3 seeds 全预算）——**观测延迟致命、动作延迟可容忍**，所以不能用“等下一帧再决策”消费 lookahead，记忆必须**预测**当前潜状态。终局诊断在 coverage 0.1 因两条采集流不对齐而无效；coverage 0 的有效对照里平滑+真终局 `38.9` ≈ 特权教师 `40.1`，说明终局不是主因，主因是因果估计精度。
- **soft-kNN value 与 lag=0 空通道（2026-12-02）**：value cell 的 key 是 `(feature, pending[0])`。`lag=0` 没有 pending 动作，**所有真实状态和原型的 support 都是 0**（20/20 行、原型均值 0.0），value 项恒为 0——之前所有 lag=0 的 value 实验（valence/soft/weight）都是 no-op。`lag=2` 下 cell 有数据（原型 support 均值 3.3），通道是活的。实现并测试了 `value_readout="soft"`（对 return cell 做 soft-kNN）：lag=2、seed 100 只有 `51.5`，同权重 cells `115.9`——邻域混合反而误导。把 `feature_value_weight` 从 0.02 提到 0.5：3 seeds `132.7`（115.9/82.1/200.1）vs 默认 `126.5`（93.5/123.0/162.9），小幅且不一致，不算确认收益。**结论**：lag=0 下 value 通道是空的，回中问题只能换一种不依赖 pending 动作的价值读出；lag=2 下 value 是活的但 soft 插值有害、权重提升不显著。
- **horizon / beam 测试（2026-12-02）**：穷举搜索对 horizon 指数增长：20 步一次决策要 `2^19 × 892` 矩阵，直接 `ArrayMemoryError`。`horizon=12` 穷举 `109.2`（基线 110.3）；`horizon=40, beam=8` 崩到 `14.0`，`horizon=80, beam=4` `13.5`——beam 中间剪枝把能平衡的计划剪掉了。把 value 项打开（soft dopamine、support 150、`fvw=0.5`）`105.4`。**结论**：本地读出/horizon 都不是杠杆；基座已经能立杆，回中信号必须来自预测态上的 return value（soft-kNN over return cells 或 Dyna 式预测态标签），不是即时 valence。
- **读出形状实验（负结果，2026-12-02）**：完整观测 lag=0、seed 100、10 worlds：base（cells+calibrated）`110.3`；value 换成 soft-neighbour dopamine `110.3`（无变化——搜索的 value 信任是 `support/(support+150)`、权重 `0.02`，预测态 cell support=0，soft 版 support=1 → trust `0.007`）；hazard 换成 valence pain `59.6`（valence 全程偏高，丢掉边缘信号）；hazard=raw `113.7`；precursor labels（horizon 5/10）`48.7/110.3`。**结论**：渐变读出本身存在，但搜索的 value 项在预测态被 trust 门关掉，hazard 阶跃对 seed-100 的立杆已经够用；真正没被定价的是小车漂移（在 10 步 horizon 之外）。新增 opt-in `value_readout="valence"`、`hazard_readout="valence"`（默认不变，CartPole 冒烟 `76.0`）。`probes/graded_readout_probe.py`。
- **预测时的疼痛链（2026-12-02）**：`probes/cartpole_prediction_probe.py`。从 `theta=0.02` 用固定动作滚世界模型，9–10 步内 `theta` 预测与真实几乎重合（RMSE `1e-4`–`2e-4`）：0.020 → 0.190，随后真实在 0.240 死亡。在**预测态**上 valence pain 单调上升（`0.870 → 1.008`），所以“越偏越痛”在预测里是成立的；但 hazard 在前 8 步一直是 `0.000`，最后一步才跳到 `1.000`，而且**所有预测态的 value cell support 都是 0**。**结论**：预测和渐变 valence 都没问题，问题在读出——预测态落在 value cell 之外、hazard 是阶跃，规划器无法为“正在接近边界”定价。修复方向：给预测态支持（soft kNN/原型平滑）并把 hazard 做成距离边界的渐变。
- **杆的动力学/疼痛读出诊断（2026-12-02）**：`probes/cartpole_dynamics_probe.py`（完整观测、lag=0）。世界模型：`dtheta_dot` 对 `theta` 的斜率 **+0.297/rad**，16/16 点方向正确、`corr(theta, dtheta_dot)=1.000`——**自然单向偏转学到了**；每动作的常数偏移 ±0.29 是动作力矩。疼痛：`hazard` 是**阶跃**（`|theta|<0.15` 为 0，0.15–0.19 为 1，阈值 0.209），valence pain 是**渐变**（0.90→0.99，corr 0.82）但没有 cell support、未校准。**结论**：系统能预测杆的方向、也会在边界前报 pain，但 hazard 不是“越偏越差”，规划器只在接近边界时收到近似二值的危险信号；渐变只存在于 valence 读出里。
- **预算加倍对照（10k，2026-12-02）**：同一组 3 seeds × 10 worlds，步数 5000 → 10000：无记忆 `12.6 → 13.1`、阶段记忆 `11.3 → 10.8`、时序记忆 `34.1 → 20.6`、teacher natural `100.2 → 91.2`、teacher 因果部署 `63.3 → 58.7`。**全部持平或略降**，排除“适应时间不够”；时序的下降更像过拟合/不稳定，而不是欠训练。
- **基座无延迟对照（2026-12-02）**：完整观测、3 seeds × 10 worlds、5000 步：lag=0 `56.1`（110.3/26.5/31.4）、lag=1 `66.7`、lag=2 `126.5`。行为重放显示**双峰**：seed 100 立杆 111 帧后撞小车边界（mean|x|=0.70、mean|θ|=0.124），seed 101 在 27 帧杆倒（mean|x|=0.05）。10k 步仍是双峰（107.7/30.7/24.3，mean 54.2）。**结论**：基座只在部分 seed 学会立杆，且从不回中；延迟不是主要限制（lag=2 的 126.5 是好 seed 组合），部分可观在 lag=0 也只有 `26.7`——隐藏速度是第二层独立限制。`probes/cartpole_delay_sweep.py`、`probes/cartpole_full_behavior.py`。
- **行为表象诊断（2026-12-02）**：`probes/pomdp_behavior_probe.py` 重放执行动作（seed 100、5 worlds）。**无记忆**：左推 `73%`、平均 run `2.1`、`P(右推|θ>0)=0.25`，≈ 恒定推力，杆倒而亡（`12.6` 帧）；**阶段记忆**更极端（左推 `88%`、run `3.6`、`P=0.13`，`10.2` 帧）——记忆块加强了偏置而不是控制。**时序记忆**把偏置翻到右侧（左推 `28%`），存活 `41` 帧但仍非反馈律，同样杆倒。**teacher（当前速度）**：左推 `42%`、run `1.4`、`P(右推|θ>0)=0.59`，杆保持 `104` 帧后**撞小车边界**（death_x=1.0）——学会了平衡杆，但不会回中。结论：分数差异主要是“偏置能撑多久”，teacher 的 `104` 是**小车漂移上限**，不是平衡失败。
- **基建架构层 `core/arch/`（2026-12-03）**：新增独立的契约层与闭环骨架，与旧栈解耦。  - **数据契约**：`Signal(dopamine,pain,done)`、`Transition`、`State(φ)`、`StateTransition`、`Plan`。
  - **组件接口**：`Environment`、`Encoder`、`Memory`、`WorldModel`、`ValueModel`、`Objective`、`Planner`、`BehaviorPolicy`。
  - **闭环**：`System.run()` = collect（epsilon-greedy）→ 按 episode 回放 encoder/memory 编码 `StateTransition` → fit world + value → greedy evaluate；epsilon 按轮退火。
  - **参考实现**：`IdentityEncoder`、`NullMemory`、`RidgeWorldModel`、`MonteCarloValue`（φ 上的 pain/value 场）、`ScalarObjective`、`RolloutPlanner`。
  - **不变量**：所有组件共享同一个 φ；只有 encoder 看 raw obs；value 是 φ 上的场（想象态必须有限，不能退回 support 查表）；objective 是显式标量；episode 边界显式；planner roll-out 与 value 训练/读取在同一空间。
  - **验证**：`LineWalk`（one-hot 走廊 + goal/cliff + 解析价值），`tests/test_architecture.py` 4 条通过；`probes/architecture_smoke.py` 输出 round 表与 value/analytic 对照（learned `0.970/0.964/0.989` vs analytic `0.970/0.980/0.990`）。
  - **文档**：`docs/architecture.md`（契约、数据流、不变量、旧栈映射、缺失层：belief、节点强度场、Dyna、不确定性、可学习 objective）。
  - **默认栈不变**：新包未接入 `run_seed`；旧实验/基准不受影响。
- **架构层 belief filter（2026-12-03）**：`BeliefFilter`（alpha-beta：世界模型预测 latent + 有限差分校正，`gain=1/dt`、`alpha` 混合）；`System` 支持 predict-correct memory，`Transition/StateTransition` 带 `prediction_error`。PointMass（位置可见、速度隐藏）：belief 速度误差 ~`0.01–0.02`，prediction error `6.5e-4`；7 条架构单测通过；`probes/architecture_belief_smoke.py`。**但控制仍未改善**（Q 在 belief 状态下 return 0/pain 1.0），下一步是 belief 状态上的 value/特征尺度，而不是 filter 本身。
- **架构层 belief 控制 P0.5（2026-12-03）**：把闭环从“记忆”接到“特征/反馈/预知”。`FittedQ` 新增 `risk_weight`（target `dopamine - risk*pain`）、`error_weighting`（Bellman 行按 `1/(1+prediction_error)` 加权）、`normalize`、`feature_map`；`SystemConfig.replay_size` 跨轮 replay，episode id 全局唯一、按整局裁剪；新增 `features.py::RBFFeatureMap`（k-means centers + median width + bias）和 `RiskAwareQPlanner`（Q prior + 一步 world lookahead + predicted pain veto，默认关）。**PointMass 6-seed 配对（4 轮 × 300 步、20 worlds、同预算）**：quadratic return `4.77` / pain `0.33`；RBF `11.27` / `0.00`；RBF+lookahead `12.98` / `0.00`；return 对 quadratic `6/6` 同向，pain 从 `2/6` 降到 `0/6`。高速态 `p=+0.09,v=-1.3` 的 Q 从二次基的“继续左冲”变为 RBF 的 `[0.84,1.25,1.75]`（选刹车），lookahead 再修正一步 Q 排序错误的态。**限制**：`success_rate` 仍 `0–0.17`——PointMass 的 dense reward 让“悬停收租”优于精确进目标，下一步是 termination/outcome 显式值项（P1），不是 filter/brake 失败。**负结果**：`error_weighting=True` 在 3-seed 上把 seed 0 的 return 从 ~12 拉到 0，暂不默认开启，保留为 opt-in 反馈钩子。12 条架构单测通过；`probes/architecture_belief_control.py`。提交 `d944ba8`。
- **架构层 P1 outcome/Tk（2026-12-03）**：把“转移 → 规则/预知”接到终止结果上。**T1**：`RidgeWorldModel(outcomes=True)` 用 state×action 交互特征拟合 `dopamine/pain/done`，正终止样本加权，暴露 `predict_signal(state, action)`；**Tk**：新增 `TerminationModel(horizons=(1,2,4,8))`，预测行为策略下 k 步内是否 `done/pain/goal`；**策略**：`RiskAwareQPlanner` 读取 predicted signal（predicted pain veto、predicted positive done 加 `goal_bonus`），`FittedQ` 增加 opt-in `goal_bonus`。**LineWalk**（one-hot，3 轮 × 300 步）：T1 终止类匹配 `6/6`（cliff pain/done=1、goal dopamine/done=1、neutral=0）；Tk 在 cliff 动作上 done/pain≈1、goal 动作上 goal≈1，距 cliff 3 步的中性动作只在 `k=4` 预测到 pain/done（一步模型看不到）。**PointMass 限制是 objective 而不是 outcome head**：用真实 dense reward 的 oracle MPC 在 `p=-0.10,v=0.00` 的第 30 步停住，刚好在 `|p|<0.1,|v|<0.2` 外——进入 goal 会结束 episode、丢掉剩余 dense reward；learner-side `goal_bonus` 能把正终止定价，但 3-seed success 仍 `0–0.17`。下一步是 goal-dominant toy 或 goal-directed exploration/competence gating。15 条架构单测通过；`probes/architecture_outcome_smoke.py`。默认全关。提交 `bcc5f49`。
- **架构层下一任务（2026-12-03，P1.5 候选）**：P1 已证明 T1/Tk 能预测终止，但 PointMass 的 success 受 dense reward 的 objective 限制。二选一：
  - **A（建议先做）goal-dominant toy**：新增 `PointMassGoal`（稀疏 goal，或 goal bonus 压过 dense reward；保留原 `PointMass` 默认行为），用同一 3-seed screen / 6-seed confirmation 验收 termination → control；目标 success 稳定 `>0.5`，pain 不升。
  - **B goal-directed exploration / competence gating**：保留原 toy，用 outcome 稀有正样本 + 不确定性/计数 bonus 驱动探索；属于 P3，范围更大。
  - **约束**：learner 仍 task-agnostic；新 toy 只放 `core/arch/toy.py`；新机制 opt-in、默认关；旧栈 `run_seed` 不受影响。
- **架构层节点 P2.0/P2.1（2026-12-04）**：节点改为**单值状态因子**，`NodeRegion` 只做节点值空间的局部统计，不再把 prototype 当成节点；`State` 带 `node_ids`/`observed_mask`，`BeliefFilter` 按 mask 校正，`StateTransition` 带 `node_error`。`NodeRegions` 用 node_error + 距离分数做有界 birth/prune，`max_per_node`/`max_terminal` 硬上限，terminal region 保护；`EdgeBank` 增加 association/transition/action/derivation/membership typed edges，每条边带 support/weight/uncertainty，`System` 可选记录 edge。PointMass probe：每节点 6 regions、terminal 4、region births/prunes `35/23`，per-node error `0.077/0.056 → 0.001/0.005`，edges `action=6/transition=2/association=1`，return/pain 与 P2.0 一致（final `12.39/0.00`）；probe 约 1.0–1.6s。28 条架构单测通过；`probes/architecture_node_regions.py`；提交 `c6c0c05` / `f436a48`。**清理**：删除未同步的 `Node.value/pain/uncertainty/count` 与占位 `intensities()`，强制 `kind`/`observed` 一致；EdgeBank 只记录 changed node、带 `mean_delta`、`max_edges` 硬上限、记录开关可关。**约束**：regions/edges 仍 opt-in，默认关；P2.2 才把它们接入特征/value，P2.3 才做真正 slot 节点增长。
- **架构层 P2.2 节点特征实验（2026-12-04，负结果）**：新增 `NodeFeatureMap`（raw node coords + region activations + edge support/weight/uncertainty/outcome/delta + 可选 RBF）和 `FittedQ(state_map=...)`；`feature_map="node"` 为 opt-in，需 node_bank。3-seed screen：RBF `12.75` vs node+RBF-no-norm `13.02`（略正）；6-seed confirmation 失败：RBF `12.98` vs node `7.50`，return wins `2/6`，seeds 3–5 出现 pain/collapse。**结论**：当前直接拼接 raw/静态 edge 特征会引入噪声，默认仍用 RBF，`feature_map="node"` 不接入默认决策；下一步先做 feature utility / validation gate（只有 held-out prediction/control gain 的节点/区域/边特征才进入 Q），而不是继续加特征。`probes/architecture_node_features.py`；提交 `7ad8607`。后续 `FeatureGate`（fast/slow support/coverage/prediction/delta/outcome，验证集 split，RBF/bias 保护）能压掉随机/常数特征，但 gated node 特征 3-seed mean `13.39`（1/3 胜）、6-seed mean `11.25` vs RBF `12.98`（2/6 胜，seed 3 pain）；仍不接入默认路径。提交 `7e12889`。**group ablation**（node-values / regions / edges / all）：3-seed 里 regions/edges 各 `2/3`，6-seed 都只有 `3/6`，无 group 通过；静态 edge 统计在 episode 内无方差，FeatureGate 会关掉它，说明需要真正的 action-conditioned edge 特征。提交 `c5b8ea2`。**action-conditioned edge**：Edge 加 `region`，action edge 以 `(node, region, action)` 记录 `mean_delta/outcome`；`EdgeAwareQPlanner` 用 delta 预测 next state 再 blended Q/pain。3-seed `13.40` vs world-lookahead `12.75`（`2/3` 胜）；6-seed `12.59` vs `12.98`（`3/6` 胜），无 pain；未采纳。提交 `519cb88`。下一步仍是 held-out **control gain** 选择。
- **架构层收敛回路（2026-12-03）**：新增 `FittedQ`（per-action least-squares Bellman backup `r + γ max Q(φ')`、soft target network `tau`、ridge）和 `QPlanner`；`build_reference_q_system`。LineWalk scalar（7 状态、二次特征、100 步/轮、8 轮）：`||V−V*||` `0.728 → 0.558 → 0.322 → 0.164 → 0.076 → 0.032 → 0.013 → 0.006`，success `0.95 → 1.00`；one-hot 一轮到 0；**去掉 target network + 弱 ridge 同一回路发散**（`0.219 → 75.7`，success 振荡）。**结论**：契约层能支撑收敛，但需要 Bellman 算子 + 稳定的 target/正则；MC 回归不是不动点。6 条架构单测通过；`probes/architecture_convergence.py`。
- **架构层记忆验证（2026-12-03）**：`core/arch/reference.py::WindowMemory` + `toy.py::CueWalk`（cue→delay→side choice，cue 在选择帧隐藏）。`NullMemory` 成功率 `0.4–0.6`（随机水平）；`WindowMemory(3)` **`1.00` 成功、`0.00` pain**（3 轮 × 400 步，quadratic value 学 cue×side 交互）。5 条架构单测通过；`probes/architecture_memory_smoke.py` 可复现。意义：Memory 契约能承载“当前观测没有、必须记住”的信息，且 value 场在 window 上可学——这是基建层第一次改变**可学习性**而不只是精度。下一步：把 window 换成 predictive belief（filter），让速度/方向由预测-校正得到，而不是滞后差分。`PointMass` 连续 POMDP toy 已加入（观测位置、隐藏速度），参考栈尚未调稳。
- **架构级诊断：转移是抽象的，价值仍是查表（2026-12-02）**：把这一轮所有现象串起来，问题不在单个组件，而在**状态/价值节点没有进入转移抽象**。
  - **转移侧是公式**：世界模型 `next_obs = W·[obs, history, 1]` 学到了 `dθ_dot/dθ = +0.297/rad`（真实重力项约 0.30）、`dθ_dot/da = ±0.29`；θ 扫描 16/16 方向正确，rollout RMSE `1e-4`。它确实能对没见过的状态算下一步——这是“加法逻辑”的那一半。
  - **价值/痛觉侧是表**：`pain_signal_batch` / `feature_value_batch` 都是“经历态 / 特征 cell”的查表；节点强度是节点上的常数，不是状态坐标。预测态 support=0（lag=0：20/20 行、原型均值 0；lag=2：原型均值 3.3），hazard 是边界阶跃；soft-kNN 插值 `51.5` vs cells `115.9`（lag=2、seed 100、fvw=0.5）——邻域混合反而误导。**系统能想象未来的 obs，却不能在想象态上评价痛觉/价值。**
  - **四个接线断点**：(A) 感知↔记忆：记忆给坐标不是信念，观测差分晚一帧，POMDP lag=0 也只有 `26.7`；(B) 预测↔读出：预测态不在 cell support 上；(C) 读出↔动作：value cell 的 key 是 `(feature, pending[0])`，lag=0 无 pending → value 通道结构性为空，所有 lag=0 value 实验都是 no-op；(D) pain↔hazard：点事件学成阶跃，不是势函数；(E) 规划↔长时程：穷举 `2^h`（h=20 OOM），10 步看不到 ~100 帧外的小车墙，beam 长 horizon 崩（40/8=`14.0`、80/4=`13.5`）。
  - **按设计的最小改法**：把节点强度从“节点上的常数”改成“状态空间里的场” `V(s) = Σ_i w_i(s)·v_i`（复用 `_soft_weights_batch`），把 `[obs, V_pain, V_value]` 作为世界模型的输入/输出，让痛觉/价值强度随状态转移被预测、被规划；边界 pain 只是场的边界条件。这样痛觉/价值才真正是“内联参数 + 节点强度”，而不是端点查表。
  - **一句话**：现在是“转移抽象 + 价值查表”的混合体；缺的是**让节点强度成为转移状态的一部分**。
- **价值读出诊断（2026-12-02）**：`probes/value_readout_diagnosis.py` 在 memory 任务上发现 **predicted next state 的 value support 为 0/80**（`cells` 与 `association`、带/不带在线记忆都一样），`trust=0` 使价值项结构性失效；CartPole 有 support（`12/38` 非零、均值 `44`）但**单步** value spread 为 `0.0000`（它靠 10 步端点）。`action_edge_q_table` 有覆盖（565 节点 × 4 动作、`2029/2260` 非零、`q_pain 0..2.59`），但原读取接口从 pending 列取动作，`lag=0` 时返回全 0；新增显式动作读取 `action_edge_q_states` 并在 outcome 中优先使用后，结果反而更差（`6/4/7` vs `8/9/6`）：cue=2 的 response 状态上 Q 行为 `[2.06,1.68,1.25,0.76]`，偏向了错误动作 3。**结论：当前 value 证据在预测态上缺失、在 Q 表上过粗；下一步需要更细的 state-action 结果读出。** 又试了用 `_soft_weights_batch` 的 k 近邻软权重替代“最近原型”读取 Q：`memory_visible 3/4/8`、`memory 3/4/7`，仍差于 valence 版本（`8/9/6`）——近邻把不同 cue 的证据混在一起，平均后的动作价值仍不可分。**交互特征实验（pairwise × action-edge 2×2，3000 步、beam 8、3 worlds）**：可见 `5/9/8`（pairwise+valence）vs `8/9/6`（nopair+valence），隐藏两者都是 `9/6/6`；Q 结果 `3/4/5`、`3/4/8`、`2/5/7`、`3/5/7`，**一致差于 valence**。原因：`pairwise_features` 的坐标差展开只用于 value cell 读出（`node_readout`），没有进入 `_nearest` 的原型空间，所以 Q 的节点分辨率不变。**分辨率问题仍未解决**；默认栈不变（`outcome_weight=0`、`action_edge_weight=0`、`pairwise_features=False`）。 顺带修复：`run_seed` 之前完全没有转发 `value_readout`/`hazard_readout`，CLI 的 `--value-readout association` 一直被静默忽略；现在已转发并写入报告（测试 `test_run_seed_forwards_the_readout_flags`）。默认栈不变（`outcome_weight=0`、`action_edge_weight=0`）。
- **第四个任务：直接力矩摆（2026-12-01）**：新增 `--env pendulum`（`core/env/pendulum_env.py`，3 档力矩 `-3/0/+3`、直立角、3D obs `[theta, theta_dot, alive_clock]`、`dt=0.02`、`0.6` rad 死区、`cap=400`、可配 `lag`），写完后没有针对学习器调过。参考水平（10 worlds）：随机 `58.0`、零力矩 `63.8`、手写 bang-bang `400/400` 全通。**修复基座动作历史 bug 后（见下一条），5000 步、`lag=1`、`horizon=8`、6 seeds × 10 worlds：均值 `347.6`**（`342.7/400.0/400.0/370.8/295.2/277.0`），**6/6 seed 远高于随机，2 个 seed 打满 400**；修复前 6-step 表只有 5/6，且 seed 100 在 8000 步后会崩到 24–37，这些失效模式随修复消失。
- **基座 BUG：`collect` 的动作历史对 ≥3 动作任务在 `lag>=1` 时恒零（2026-12-01）**：`core/runner/substrate_generic.py::collect` 用 `lp.hist` 填世界模型的动作历史，而 `lp.observe` 只在 `n_actions == 2` 时调用。于是 3 动作以上（pendulum 3、MountainCar 3、seq64 64、text 256）在 `lag>=1` 时延迟槽恒为 0，世界模型看不到真正生效的动作：pendulum 上 `history[lag]` 与 `Δtheta_dot` 相关 `-0.015`、动作权重 `~0.0002`（CartPole 为 `0.39`）。planner 用真实前缀，所以表现为“恒定动作 tie-break”，看起来像 value readout 问题。修复：`collect` 显式维护每 episode 的已发出动作队列；**2 动作路径不变**（CartPole 动作权重 `-0.5827` vs `-0.58252`），`lag=0` 任务不受影响。修复后相关 `0.768`、动作权重 `0.06`。回归测试 `test_collect_keeps_the_acting_action_for_three_actions`。受影响的既有基准正在并行重跑：MountainCar demo potential `lag=2`/`lag=1`（cap 400）、seq64/text `lag 1/2/3`（5000 步，chained）。**重跑结果**：MountainCar `lag=1` **15/15**、`lag=2` **30/30**（原 26/30）；seq64 `lag 1/2/3` 为 `1.77/2.23/2.47` matches，text 为 `9.7/5.2/9.0` matches（`lag=0` 分别为 `8.7` 和 `226.6`，随机 `1.5`/`16.2`）。**结论：修复加强了 MountainCar 的延迟结论，但不改变“token 预测必须 `lag=0`”**——lag>0 的瓶颈是帧对齐，不是动作历史。
- **MountainCar（语义反对齐：goal 终止，frames 反而奖励超时）**：seed 100 × 10 局（`lag=3`, `horizon=10`），当前栈 `frames=200`、`passes=0`，随机也是 `200/0`；改成 `lag=2, horizon=20` 后仍是 `200/0`。可达性诊断：能量泵策略（顺速度方向推）**200/200 到达 goal**，均值 `121.6` 帧、最快 `88`；`lag 0/1/2/3/5` 分别为 `100/99/100/100/100`（每 100 局）。训练流 `collect(5000 steps)` 在 `coverage 0.0/0.1/0.3` 下 **goal transition 都是 0**。结论：goal 可达且 lag 容忍，但当前行为流从未进入 goal 区域，世界/价值/planner 没收到正 goal 标签；这是**探索/覆盖问题**，不是帧轴或 utility 接线问题；`frames` 只是在超时上打分。
- **行为诊断：没有学会左右摇摆，只学成“一直向左推”的 limit cycle**（`probes/mountaincar_swing_diagnosis.py`，eval world 200、`cap=200`）：learned `0` goal、pos range `0.53`、peak |v| `0.021`、action 反转 `0`、动作 `0/1/2 = 199/1/0`；pump 参考 `1` goal、range `1.43`、反转 `1`、动作 `42/0/47`；random `74/64/62`。learned 轨迹 `-0.41→-0.60→-0.89→-0.91→-0.63→-0.41`，全程 action=0，只在左谷振荡，从未向右推。demo 2000（17 goal）仍 `197/2/1`；progress 0.5 仍 `197/3/0`；`risk_weight=0` 仍 `200/0/0`；**demo 2000×10（170 goal）+ normal 5000 仍 `200/0/0`；纯 demo 5000（41 goal）+ normal 500 仍 `200/0/0`；强制前 3 步右推得到 `197/0/3`，之后立刻回到左推**。**演示被观察到了，但没有被用作行为先验**；planner 的候选排序在每个状态仍把 action 0 放第一。下一步应把 demo 变成 state-conditioned action prior / guided candidate（或 stage-level 右向 option），而不是继续加 demo 行或 value 权重。
- **反向推动诊断：世界模型预测正确，但 value 不定价**（`probes/mountaincar_reverse_push.py`，lag=0 counterfactual）：`v>0` 时 action 0 → 预测 `dx +0.009/dv +0.001`、action 2 → `+0.011/+0.003`，与真实一步完全一致；`v<0` 时 action 0 → `-0.007/-0.001`、action 2 → `-0.005/+0.001`，也一致。**世界模型确实知道反向推会改变动量。** 但 value/risk 是平的：`cells` 的 support `0`、所有状态/动作 value 都是 baseline `4.202`；`association` 的 support 非零（11–224）但 value 恒 `1.000`；pain 恒 `0.000`。所有候选同分，planner 落到 action 0 的 tie-break。
- **相位 demo：away/return 两个转移都在，demo return-to-go 能定价它们**（`probes/mountaincar_phase_demo.py`）：pump 轨迹 start `t=0 x=-0.410` → left extreme `t=40 x=-0.945` → first right `t=41` → goal `t=86`。start action 0 预测 `-0.001/-0.001`（真实 `-0.002/-0.002`），left action 2 预测 `+0.003/+0.003`（真实一致）；world rollout pump 到 `x=+0.32`，left 停 `-0.41`。demo return-to-go：start `+3.635`、left **`+5.928`**、first right `+5.998`；当前 value 仍恒 `4.202`、support 0。**用 demo RTG 做 kNN potential**（`probes/mountaincar_demo_potential.py`，5 个 eval world）：weight `0` → `0/5` goal、1000/0/0；weight `0.2` → **`3/5` goal、动作 429/165/339、pos `[-1.20,+0.49]`**；weight `0.5` → `2/5`、动作 478/166/309。说明**系统能从演示学会 away→return**，缺的确实是“远离 goal 蓄能 → 更高 return-to-go”的定价。
- **demo return-to-go potential 已接入**：`core/planning/demo_potential.py` + `--demo-potential-weight`（依赖 `seed_transitions`；`k=5`、`gamma=0.99`）；丢弃跨 episode 单调的 clock 维、标准化其余维、kNN 读 return-to-go，模块内无任务名/几何。**potential 只消费 `obs/signals/episode`：去掉动作和 `next_obs` 后逐位一致（`max_abs_diff=0`，测试 `test_actions_are_not_needed`）**；所以它相当于离线“观看帧 + valence”，而世界模型才需要动作通道。**消融：potential 用完整 demo、world model 不用 demo 动作（只用 normal 5k）→ seed 100 `5/5`、101 `4/5`，vs 完整 demo `5/5`+`5/5`**；说明 demo 动作与普通交互高度冗余，真正不可替代的是 valence/return-to-go；world model 仍需动作条件数据，但可以来自普通交互。**已正式化为两阶段教学：`--demo-potential-only` 只用 demo 学 potential（看屏幕+分数），world model 从 normal 动作流学（自己练键鼠）；不加该 flag 则 demo 也预学动力学。** **6-seed potential-only lag=0：24/30 goal**（5/5、4/5、5/5、3/5、3/5、4/5），6/6 seed 正向；完整 demo 是 30/30。**看屏幕+分数已经拿到大部分行为，演示者键鼠只加 6 个 goal；不可替代的是 valence。** 剩余通用性缺口是：如何在没有手写 pump 的情况下获得带 valence 的成功轨迹。3-seed screen（100/101/103，各 5 个 eval world，lag 0，5k 训练）：weight 0 → 每 seed `0/5`、989–1000 次左推；weight 0.2 → **15/15 goal**。**6-seed lag=0 确认：weight 0 → 0/30，weight 0.2 → 30/30 goal**，frames `112–141`，动作 215–289 左 / 280–320 右，位置 `-1.20..+0.50`。**lag=2**：cap=200 只有 2/15（摆动被截断）；**cap=400 为 13/15**（4/5、5/5、4/5），动作 397–715 左 / 530–571 右；**6-seed lag=2 cap=400 为 26/30**（4/5、5/5、5/5、4/5、5/5、3/5），6/6 seed 都有成功。结论：延迟不是失败，评估窗口太短；demo RTG potential 在 lag=0/2 都能驱动完整 away→return。剩余通用性缺口是 **demo 获取**，不是 potential 或世界模型。
- **SymbolicSeq（语义正交：每局固定 cap 帧，目标是 match 数）**：`seq64` seed 100 × 10 局，`frames=120` 恒定。默认 `--lag 3` 时 `passes=1.9`（随机 `1.93`）；**`--lag 0` 时 `passes=3–15，均值 8.9`（7.4% vs 随机 1.6%）**。此前“64 动作不可覆盖”的判断被推翻，主因是帧轴错位（预测 3 个 token 之后），不是动作数。`frames` 仍然无法区分臂。
- **Text（把“一个字 = 一帧”接入同一循环）**：新增 `--env text:<path>`（`make_text_corpus_factory`，每个字符一步，`lag/horizon/stage window` 全部按字符计）。seed 100 × 3 局、400 字符、23 字表：`--lag 3` 只有 `0–1` 次匹配；**`--lag 0` 为 `168–172`（42–43%），随机 `16.8`（4.2%）**。这直接验证了输入适配：同一套 planner/评估器不需要任务分支，只要把模态映射成帧并把 `lag` 设对。
- **通用效用已接线（默认不变）**：`evaluate()` 累计 `sum(dopamine-pain)` 写入 `episode_return`；新增 `--portfolio-reward {frames,return}`（默认 `frames`）；块事件分开记录 `mean_frames` 和 `mean_reward`，避免把 utility 当 survival。`--portfolio-reward return` 冒烟（seed 100 × 20 局）：MountainCar return `-2.99`、goal `0`；Seq (`lag 3`) return `-28.25`、matches `2.0`；Seq (`lag 0`) return `-19.48`、matches `8.9`；Text (`lag 0`) return `+112.8`、matches `170.7`。**效用是必要但不充分的**：selector 已能拿到非恒定任务信号，CartPole/Seq/Text 能学，MountainCar 仍缺长时程探索。
- **task-agnostic 扫描扩展到 `core/planning/policy_portfolio.py`**（通过）；更宽的 `core/planning` 扫描发现 `substrate_value.py` 仍含 `pipe_dx/gap_dy/near_pipe`，作为跨任务债务单独记录，未混入本次声明。

结论：结构（同一套 trainer/evaluator/portfolio、无任务分支）是通用的；**帧轴输入适配是第一优先级**（文字/序列在 `lag 0` 下即可学习），**语义仍需 utility 适配**（MountainCar 的 `frames` 反向），**学习能力还没到通用**（MountainCar 的 goal 从未被采样）。下一步：把 `episode_return` 用于 adaptive 审计基线（配对实验），并把 `FrameAdapter` 接口固化为 `text:<path>` / 未来 `video:<path>` / `gym:<id>` 的统一入口；跨任务验收为 CartPole 保持、Seq > `1.93`（已 `8.9`）、Text > `16.8`（已 `170.7`）、MountainCar 至少 1 次 goal。

下一验证方向：**MountainCar 的探索/覆盖**（已确认 goal 可达，训练流 0 个 goal transition）：

1. **Stage 1（机制验证，受控输入）首轮结果（2026-12-01）**：无 demo `0/20` goal；demo `1000` 步（`9` 个 goal transition）+ normal `5000` → `0/20`；demo `5000` 步（`41` 个 goal）+ normal `500` → `0/20`；demo `2000` + `feature_value_weight=0.5` + `value_trust_samples=20` → `0/20`。world 对 goal 邻域的预测很准（goal 步 `0.501` vs 实际 `0.504`），feature value 在 pre-goal 为 `8.06–8.30`、start 为 `7.14`，有梯度但不够深。**“少量 goal 数据”不是充分条件。**
2. **反馈形态（用户提出）**：当前是稀疏终点反馈（goal `+10`、timeout `-1`、中间 `-0.01`），没有“越靠近 goal 越好”的梯度。加诊断用 `--mountaincar-progress 0.5`（按归一化位置给每步 dopamine，**任务相关，仅用于假设验证**）后：无 demo return `-2.99 → +33.79`、demo `+35.86`，但默认 10 帧深度仍 `0/10` goal。说明 **learner 能消费稠密反馈，反馈与深度是两个独立阻塞**。通用版本应为 potential-based shaping `r' = r + γΦ(s') − Φ(s)`，`Φ` 从终端成功/学到的 goal-distance 得到，不硬编码位置。
3. **Stage 1b（planner 深度）**：`--decision chained` 不读 `--horizon`，实际深度 = `chain_hops`（`chunk_size` 是分支因子，不是视野；`chunk 20 × 6` 会 `3^20` 组合爆炸，12.8 GiB OOM）。默认 `chunk 2 × hops 5 = 10` 帧，而能量泵轨迹需要 `~122` 帧。下一步用 `chunk=2, hops=30/60`（60/120 帧）+ progress shaping 验证；若到达 goal，则第一阻塞是 planner 深度。
4. **Stage 2（去掉手工演示与手工 shaping）**：用任务无关探索和学到的 potential 替换演示/位置 bonus，重复 Stage 1。候选：count novelty + goal 方向内在奖励、world-model disagreement、reverse curriculum（只用 `passed`/valence）、hindsight relabeling、用 `V(s)` 或 goal-distance 作为 potential。手写“顺速度推”和 `position` bonus 都不能进入最终机制，只能作为可达性/反馈形态对照。
5. **Stage 3（确认）**：3-seed screen → 6-seed confirmation；MountainCar 单独报 goal rate/time-to-goal，不混入 `frames`；默认 Flappy 栈保持逐位不变。

记忆压缩树 / 长程转移审计（2026-12-01，`probes/stage_memory_audit.py`，MountainCar、`cap=200`、`stage_memory=True`）：

- **压缩树：默认没有生效，且需要数据阈值才分层**。MountainCar 的运行没有开 `--stage-memory`，所以 `stage_tree/stage_memory/stage_resolver` 报告都是空。开启后：5k 行只有 `5` 个 stage type、`5` 个 roots、**`max_level=0`、`merges=0`**；**20k 行变成 `6` 个 type、`8` 个 nodes、`2` 个 merges、`4` 个 roots、`max_level=1`、support `346`**。也就是说树能压缩，但需要 ~100 episodes；目前仍然没有被 planner 读取。
- **长程转移模型：训练了但没被消费，20k 仍只有 1 步，root 抽象也不成立**。`MultiViewTransitionModel` 每次 `fit` 都会建（5k → `199` 边；20k → `386` 边、radius `0.76`），但 `trainer.py` 明确注释“planner does not consume it by default”；查询 window 1 有 support，window **4/8/16 在 5k 和 20k 下都还是 `unknown=1.0`**。把 kernel 改装到 tree roots（20k 的 `max_level=1`，4 roots）：只覆盖 `6602/20000` 行（33%）、只有 **4 条边**；window 1 有 4 个 target，但 window **4/8/16 仍然 `unknown=0.975`**（只有 2.5% 质量有 support）。结论：**prototype/root 的经验 kernel 都不是可行的长程底座**。
- **但 tree 自己的 stage successor 链有 support**：1k 行时，从 keyed observation-change stage 出发，horizon 1/4/8/16 的 `unknown` 为 `0 / 0.292 / 0.331 / 0.333`，`terminal` 为 `0.333 / 0.625 / 0.664 / 0.667`；**20k 行时 `unknown` 全为 `0`，`terminal` 为 `0.068 / 0.326 / 0.558 / 0.808`，support 为 `118 / 356 / 562 / 786`，paths `4/5/5/5`**。即 8–16 个 stage 后仍有 **100% 已知质量**，而 prototype kernel 是 0%。树 profile 还带 `feedback_sum`（dopamine/pain），可区分 goal/timeout。**下一步接 stage tree，而不是 kernel。**
- **第一次接线（静态 root feedback）无效，stage-chain 修正后有梯度但帧级仍 inert**：`--stage-tree-value-weight` 先把 final plan state 映射到 tree root，用 `1 - dopamine/(dopamine+pain)` 作为 penalty；20k 下 `0.5` vs `0` 都是 `0/10` goal、`-2.99` return。静态 root 只带一阶、粗粒度信号，不携带长程成功概率。改为 stage-chain 后，发现 **`profile.outcomes` 存的是计数不是概率**，第一版直接当概率用导致 frontier 质量爆炸（采样值到 `1e13`）；按 `sum(outcomes.values())` 归一化并加 per-stage discount `γ=0.8` 后，采样状态的值为 `0.55 / 1.08 / 9.79`（min/mean/max，3 个不同档位），有真实梯度。**但 20k 配对 `weight 0.5 vs 0` 仍然逐位相同**（`0/10`、`200`、`-2.99`）。回调审计：200 帧 episode 里 stage value 被调用 `1000` 次，只有 `90` 次看到多于一个值，大多数候选集合解析到同一个 stage（常数 `2.53`）。**压缩树是 stage 级对象，planner 是 frame 级排序，粒度不对齐**；继续调权重无效。下一步必须做 stage 级决策点（选择 next stage/root 作为 macro-action/option，或在 plan 端点跨 stage 边界时才应用 stage value），而不是在帧级 candidate 上重加权。
- **唯一进入决策的 stage 信号**：`regime_continuation`（`survival_tree`，14 regimes，80/80 decisions active）通过 `stage_value` 进入 planner；但它预测的是 survival，不是 goal progress 或长程转移。这解释了为什么过去的 hierarchical / long-range 改动没有改变 MountainCar。
- **下一步**：用 20k 的 `max_level=1` 树做第一个真正的压缩对象，把 root-level value/macro-transition 接进 planner；长程转移改用 tree 的 **stage-level successor 统计**（325 条 transition、7 个 type）或学到的 latent model，先验证 4/8/16 support；有 support 后再加显式 `UNKNOWN` 门，在 MountainCar + Flappy 上配对测量。

##### 实验脉络与验收口径

- **阶段压缩与各层转移**：从真实序列提取能表示当前内容和状态变化的叶阶段。父节点保留子阶段的摘要，同一父节点内的子阶段须在留出数据上具有可共享的后继预测。分别估计各层的有向转移和持续时间。文本的 16、32、64 字跨度和 Flappy 的远处柱子用于诊断决策视野，共享机制以预测有效性和转移证据选择尺度。
- **从高层方向到低层预测**：先预测高层可达目标，再在其子阶段中细化。保持目标直到到达、跨过阶段边界或新证据推翻目标。候选动作按其对目标可达性的增量估值，并在低层剪枝前使用。用真实后续观测或原生反馈回传信用，模拟路径只用于估值。
- **早期剪枝评分原型**：160M 三个提示的 300 个固定前缀中，35 步改变了前瞻候选集合，实际选中的父目标均为单子节点。在两段开发数据上，单字、符号类和类内回退的远期父阶段预测均落后于只用当前阶段的基线。详见 [生成对照](results/ssm_training_check/hierarchical_stage_guidance/comparison.json) 和 [动作表示对照](results/ssm_training_check/hierarchical_stage_guidance/action_abstraction_probe.json)。
- **验收**：用离线留出数据对比各层后继预测、多子节点目标覆盖率，以及已知候选动作带来的预测增益。通过后用同一机制做固定预算的有无高层引导对照，在语言生成和延迟连续控制上分别记录早期候选保留、后续目标到达和各任务的原生质量指标。
- **16M 顺序验证**：共享描述器用因果窗口的均值与近期变化构建 24 个叶阶段，在留出数据同时检验 16、32、64 步的后继预测后形成 22 个父类，其中两个有多个子节点。文本两段留出集的 32 步共同细目标 NLL 从近期状态的 `2.0765 / 2.0766` 降至 `2.0159 / 2.0266`，父层汇总仅增加 `0.0007 / 0.0011`。目标保持与即时重选在这批序列中结果相同，多子目标占约 `65% / 65%`。按候选动作条件化后父阶段 NLL `1.7593 / 1.7560 → 1.7167 / 1.7175`。16 组配对续写的 1,536 个固定前缀中，167 步改变前瞻候选集合，72 步改变采样；自由生成的目标到达率 `38.7% → 29.0%`、三字片段重复率 `41.8% → 43.5%`，按提示配对的两个区间均跨 0。延迟 Flappy 使用同一描述器和合并规则，按原生回报改善采样覆盖后通过一次合并，但两个留出集的长窗口预测仍未优于短窗口，停在阶段验证。两项证据支持继续诊断阶段到达值，不将候选条件下的离线似然提升当作闭环收益。[阶段指标](results/ssm_training_check/multiscale_stage_16m/stage_report.json) · [目标保持](results/ssm_training_check/multiscale_stage_16m/goal_report.json) · [动作预测](results/ssm_training_check/multiscale_stage_16m/action_report.json) · [续写对照](results/ssm_training_check/multiscale_stage_16m/rollout_summary.json) · [延迟控制](results/ssm_training_check/multiscale_stage_16m/delayed_control_adapted.json)。

- **16M 分支终点续策值**：用真实阶段边与区间反馈拟合续策值，父类为低支持叶节点提供回退。短搜索推进到分支终点后可独立配置剪枝价值与最终价值，剪枝分不累加到路径分。文本以冻结的局部预测误差作为反馈代理，32 字续策 MSE `0.7283 / 0.7847`，未优于单区间估值的 `0.7218 / 0.7746`，按真实后续反馈比较的排序准确率 `46.9% / 46.4%`，未过价值门。512 个同前缀位置中，仅剪枝改变 5 步保留路径、0 步采样，剪枝加终点评分改变 14 步终点路径、3 步采样。96 个诊断位置里有 54 个在第 2 步的所有分支取得同一续策值。用历史阶段训练轨迹和同预算串联搜索验证共享估计器，延迟 Flappy 8 个配对回合平均存活 `25.0 → 79.8` 帧，过柱 `0 → 0`，历史 LCB 对照为 `200.5` 帧和 13 次过柱。文本保持实验接入。详见 [文本续策诊断](results/ssm_training_check/multiscale_stage_16m/continuation_value/report.json) 与 [历史控制对照](results/ssm_training_check/multiscale_stage_16m/continuation_value/historical_control.json)。

- **16M 首次出口影子接线**：用 131.25 万个真实起点分别拟合叶层和父层的首次出口，按动作顺序查询，支持数按不同 256 字数据块统计。两段开发集上，三步真实前缀支持率为叶层 `10.6%–10.8%`、父层 `12.2%`。在相同支持样本上，32 字首次出口 NLL 经状态先验收缩后，叶层 `1.3600 / 1.3116 → 1.1488 / 1.0973`，父层 `1.4258 / 1.4105 → 1.2216 / 1.2169`。直接频数估计四组均劣于状态基线。两组配对续写共 96 步，候选 ID、概率与采样逐步完全一致；剪枝前三步候选的叶层和父层支持率分别为 `24.1% / 35.9%`。覆盖未达到本轮设定的 50% 启用门槛，维持只记录。未使用 `@260M` 验收集。详见 [留出报告](results/ssm_training_check/multiscale_stage_16m/stage_exit_shadow/report.json) 与 [逐分支轨迹](results/ssm_training_check/multiscale_stage_16m/stage_exit_shadow/trace.json.gz)。

- **16M 状态摘要消融**：固定已有叶簇、父类和预测目标，使用 812,500 个训练起点，在两段开发集各比较 13,312 个相同起点。只保留主要叶标签时，32 步父层首次出口 NLL 为 `1.4695 / 1.4684`，补充同一窗口的第二近叶标签后降至 `1.3932 / 1.3904`，补充上一不同叶阶段与已停留步数后降至 `1.4100 / 1.4122`。当前窗口之前的 64 字摘要对 64 步定点叶状态预测改善最大，NLL 为 `2.0996 / 2.0974 → 2.0460 / 2.0374`。仅用父标签对 32 步父层首次出口 NLL 增加 `0.0033 / 0.0037`，预测叶层首次出口时增加 `0.1507 / 0.1620`。本实验使用开发片段并保持影子诊断。[留出报告](results/ssm_training_check/multiscale_stage_16m/stage_summary_audit.json) · [诊断脚本](results/ssm_training_check/scratch/audit_stage_summary.py)。

- **16M 可更新摘要接线**：同一因果摘要用于训练和影子前瞻，读取最接近的两个叶阶段、可见入口、已停留步数及较早 64 字的摘要。各生成步只准备一次，候选分支只读。从单独校准段联合选择 16、32、64 步的同一组摘要权重，叶层与父层均选中近邻与入口/停留，较早摘要未进入本轮首次出口读出。两段开发集的 32 步叶层首次出口 NLL 为 `1.4561 / 1.4286 → 1.3515 / 1.3282`，父层为 `1.4695 / 1.4684 → 1.3738 / 1.3748`。三步动作有支持的同批样本上，组合估计 NLL 叶层 `1.1478 / 1.1050 → 1.0804 / 1.0478`，父层 `1.2039 / 1.2185 → 1.1401 / 1.1656`。4,800 条真实前瞻候选的三步支持计数保持 `1157 / 1723`，其中缺证据的候选仍保留未知。两个配对续写共 96 步，候选 ID、概率及采样完全一致。未使用封存集。详见 [报告](results/ssm_training_check/multiscale_stage_16m/stage_summary_shadow/report.json) 与 [分支轨迹](results/ssm_training_check/multiscale_stage_16m/stage_summary_shadow/trace.json.gz)。

- **16M 兄弟终点价值（当前状态）**：长程只通过终点特征上的价值增量影响短程第一步。同一起点下，留出结果分开的去向才保留方向；短程仍用一步决策。每个候选滚到 32 字终点后评分，起点固定为提示结束时的阶段。价值在候选内归一化，且只在改变第一步排序时生效。阶段去向上后续回报仍更高：`@258.5M` 6/10，`@259.1M` 9/10，平均约 `+0.40 / +0.66`。24 字续写里生效步数只有 `3/24` 和 `7/24`。`@258.5M` 从「有一家公司在保险」改为「有人寿保险的」；`@259.1M` 从「一所学校的人」被带到「游戏」。两条续写的三字重复都是 0，样本太短，不能说明循环被压住。用后续平均对数概率时阶段排序更整齐（`10/11` 与 `10/10`），但 3 步前瞻会被好预测的套话吸住；改成「之后最差的一截」后离线优势变弱，续写也不更稳。差的不是没有长程价值，而是 32 字价值很少能在第一步上赢过局部概率，赢的时候也会指向高频区域。未使用 `@260M`。详见 [诊断](results/ssm_training_check/multiscale_stage_16m/sibling_value/report.json) 与 [续写](results/ssm_training_check/multiscale_stage_16m/sibling_value/rollout.json)。命令：`& $PY scripts/lm/diagnose_sibling_value.py`，`& $PY scripts/lm/eval_sibling_continuation.py`。

- **终点回报窗口与首步估值对照**。16M 固定阶段划分，回报改为终点之后连续 32 字的观测。匹配采样规则下，两段开发集的阶段重排分别有 `7/10` 和 `9/10` 获得正收益，平均 `+0.267 / +0.449`。真实候选回放每段取 96 个起点，旧终点评分与严格后缀终点评分的首字 NLL 均高于局部基线。基于状态摘要的首步出口估值只改了 `3 / 0` 个首选。真实前缀的一、二、三步出口证据覆盖约 `97% / 48% / 12%`，在三步有证据的共同样本上，两步与三步 NLL 接近。对同一个真实后缀，冻结 SSM 使用完整可见历史的 NLL 为 `3.969 / 4.034`，用最近 32 字重置状态时为 `4.098 / 4.163`。详见 [回报窗口对照](results/ssm_training_check/multiscale_stage_16m/sibling_value/post_endpoint_report.json) 和 [候选回放](results/ssm_training_check/multiscale_stage_16m/sibling_value/first_action_report.json)。
- **延迟控制的配对首步试验**。从同一个模拟器状态和待执行动作队列出发，两个候选共享之后的动作与环境随机数。按动作生效时点对齐，估值学习首次出口后观察到的原生回报。以两条分支前 8 帧回报为短程基线，常规重力 352 对的 64 帧平均回报为 `25.33 → 26.56`，重力提高 12% 的 323 对为 `23.37 → 25.74`。配对差值 95% 区间分别为 `[0.03, 2.42]` 与 `[1.20, 3.51]`。范围是单次首步决策与固定后续动作。[配对控制报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/paired_control.json)。
- **文本配对续写**。两段各 8 条提示，固定候选上限与采样随机数，每条续写 24 字。严格终点评分改写了 `14/16` 条，重复三字片段共 `37 → 33`，真实参考后缀 NLL 为 `4.2463 / 4.2556 → 4.2495 / 4.2765`。首步出口估值仅在一步触发重排，16 条采样结果均与局部基线一致。保留实验接入，下一轮可用实际候选的两步前缀检验动作可达性。封存集未使用。[配对文本报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/paired_text_report.json) · [续写记录](results/ssm_training_check/multiscale_stage_16m/sibling_value/paired_text_trace.json)。

- **候选证据影子诊断**。两个开发窗口各 32 个控制器起点，记录 1–3 步候选的支持、缺口原因和真实后缀回报。无证据保持未知，不改排序。一步覆盖 `253/256` 与 `251/256`，三步 `363/1600` 与 `282/1600`。缺口几乎都是动作前缀太稀（三步 `1209` 与 `1287` 条）；叶子键过细只有 `28` 与 `31` 条；阶段上完全没有证据为 `0`。当时的出口核没有反馈，有支持的候选仍无价值区间。详见 [候选证据](results/ssm_training_check/multiscale_stage_16m/sibling_value/candidate_evidence.json)。命令：`& $PY scripts/lm/diagnose_candidate_evidence.py`。
- **有支持前缀的观测回报**。用训练里真实后缀的平均对数概率给有支持的叶子前缀写上均值和 95% 区间，无支持仍为未知，未打开在线重排。一步有值 `253/256` 与 `251/256`，均值 `-5.24 / -5.29`，区间平均宽度 `0.20 / 0.23`。三步有值 `363/1600` 与 `282/1600`，宽度扩到 `0.73 / 0.77`。若按有值候选重排第一步，32 个决策里分别有 `29` 和 `26` 个会离开局部首选。详见 [支持价值](results/ssm_training_check/multiscale_stage_16m/sibling_value/supported_value.json)。命令：`& $PY scripts/lm/diagnose_supported_value.py`。
- **64M 拟合与续写对照**。同一出口回报改在 `[0,64M)` 上拟合，开发集评估，未用 `@260M`。一步覆盖 `255/256` 与 `253/256`，两步 `84% / 80%`，三步 `40% / 33%`；一步区间宽度收到 `0.11 / 0.12`，三步仍有 `0.58 / 0.64`。缺口仍是动作前缀太稀。两个窗口各 4 条、每条 24 字：重复三字 `5 → 32`，参考后缀 NLL `4.47 → 4.51`。变差集中在两次只改一步后的空格连写。64M 提高的是支持率和区间，不是直接改第一步的续写质量。详见 [64M 对照](results/ssm_training_check/multiscale_stage_16m/sibling_value/supported_value_64m.json)。命令：`& $PY scripts/lm/eval_supported_value_64m.py`。
- **续写中的价值差距**。同一批 64M 价值在续写时约 `-5.1 … -5.3`，实际写下的路径用同一对数概率量约 `-2.5 … -3.8`，预测减实际的平均差距为 `-1.0 … -2.9`。改不改第一步，差距几乎相同。还停在原文上的步很少；能对上的例子里原文后续比训练均值更难，并落在窄区间外（预测 `-5.28`、区间宽约 `0.04`、原文 `-6.81`）。这个数描述真实文本里该类首字之后通常有多难，不描述已经变容易的自写路径。详见 [价值差距](results/ssm_training_check/multiscale_stage_16m/sibling_value/value_gap_64m.json)。命令：`& $PY scripts/lm/diagnose_value_gap.py`。

- **相对差值与预测区间（未启用）**。差值定义为同一叶子上「首字条件回报减去该阶段无动作的预期回报」，在 `[0,48M)` 拟合，`[48M,64M)` 的 1991 个后缀检查区间。把区间从均值的标准误改成下一次后缀的预测区间后，名义覆盖 `0.951`，不必再放大。预测区间宽于 `1` 纳特的前缀不参与排序。两个开发窗口各 4 条、每条 24 字，8 条的改写步数都是 `0`，文本、重复三字和参考后缀 NLL 与局部基线逐条相同。单次后缀的波动大于允许改写的宽度，点估计不能过启用门槛。详见 [相对差值](results/ssm_training_check/multiscale_stage_16m/sibling_value/residual_value.json)。命令：`& $PY scripts/lm/eval_residual_value.py`。

- **16M 同起点同候选影子对照**。在 `@258.5M` 和 `@259.1M` 各取 32 个起点。回报从首个候选字之后开始，取固定 32 字的二元平均对数概率。冻结 SSM 在同一真实后缀上使用完整历史，相比保留最近 32 字，平均对数概率提高 `0.113 / 0.121` 纳特。单叶加首字的候选支持率为 `97.7% / 96.5%`，通过当前均值差门控后改排 `18/32 / 16/32` 个首选。推进一字后的叶子支持率均为 `100%`，改排 `2/32 / 3/32` 个首选。两种读出的首选分别在 `17/32` 和 `18/32` 个起点不一致。
- **单条后缀误差与覆盖口径**。参考首字进入候选池的起点为 `20/32` 和 `21/32`。单叶加首字在可评分起点上的平均偏差为 `+0.07 / +0.02` 纳特，平均绝对误差为 `0.59 / 0.81`，推进后叶子为 `0.64 / 0.82`。每组参与误差统计约 18–19 条。报告的约 `6%` 缺失指窗口足长但回报无效的训练记录，其中后缀含未知字会判为无效。窗口不足的起点在计数前已筛掉。推进后的叶查表会合并到达同一叶子的候选，支持率只表示该叶有可查询的样本。现有排序差异仍待配对验证，本轮只做影子对照，未采样续写。[影子对照报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/readout_interface.json) · [诊断脚本](scripts/lm/diagnose_readout_interface.py)。

- **16M 摘要推进对照**。沿用两段各 32 个起点及同一候选池，冻结首次出口读出。摘要包含第二近叶、入口、停留时间和较早历史，已校准的出口读出实际使用近邻叶与入口、停留字段。起点摘要相对单叶的首次出口类别 NLL 在 16 步为 `1.629 / 1.557 → 1.490 / 1.397`，32 步为 `1.412 / 1.547 → 1.319 / 1.386`，64 步为 `1.361 / 1.600 → 1.266 / 1.432`。真实首字在池内的 20 和 21 个起点上，推进后摘要的 16、32、64 步 NLL 分别为 `3.060 / 4.477`、`2.981 / 4.457`、`2.847 / 4.507`。候选预测的最高概率出口类别一致，在第一段各尺度均有 `26/32`，第二段为 `21/20/21` 个。父层比叶层少预测类别的起点为 `1–3` 个。保留起点摘要作为共享先验，推进后摘要暂不参与排序，配对续写继续暂缓。[推进对照报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/summary_advance.json) · [诊断脚本](scripts/lm/diagnose_summary_advance.py)。
- **推进对照的解释边界**。当前报告对候选统计出口类别的 argmax，完整概率分布仍可能有差异。推进一个字符会重对齐摘要所用的 8 字网格，首出口标签仍沿原网格计算。起点 NLL 覆盖全部起点，推进后 NLL 只覆盖真实首字在池内的起点。后续若复核推进实验，需将目标时间对齐，并在同一批起点同时比较起点/推进后的损失和完整分布距离。

- **16M 固定起点摘要的动作增量**。三个窗口各 32 个起点，复用同一出口核。摘要先验在起点计算，缺少动作证据时回退先验。按 16、32、64 步报告首次出口的 NLL 改善量（正数代表 NLL 下降）：`@258.5M` 为 `−0.044 / −0.036 / −0.038`，`@259.1M` 为 `+0.059 / +0.051 / +0.035`，未参与先前选参的 `@259.6M` 为 `+0.153 / +0.155 / +0.155`。三段上摘要加动作均优于单叶加动作，动作增益的符号仍随窗口变化。本轮只记录影子结果，配对续写和延迟控制均暂缓。[动作增量报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/action_increment.json) · [诊断脚本](scripts/lm/diagnose_action_increment.py)。
- **打乱对照与候选覆盖口径**。打乱后的增益约为 `−2.4` 至 `−4.5`，打乱的是跨起点的整张融合分布，起点先验和动作信息一起错配。因此这组数据衡量整张分布与对应真实后续的匹配程度，动作独有的增益需要固定先验再打乱动作证据。报告的 `12 / 11 / 15` 个 `identical_or_unsupported` 起点，恰等于三个窗口真实首字不在候选池的数量。候选分布仅在真实首字入池时计算，这三个计数因此来自未计算的位置；已计算的 `20 / 21 / 17` 个起点均至少得到两种不同分布，差异大小仍待量化。当前分块上下界是四块均值的最小值和最大值，后续按起点计算配对差并给出区间。
- **16M 动作增量配对续写**。三个窗口各 4 条提示、每条 24 字。两组复用采样随机数，分歧后各自更新历史和候选。引导分数取 32 步摘要先验最高概率出口类别在加入动作证据前后的原始对数概率差，无候选内标准化，无支持动作的增量为零。按 `@258.5M / @259.1M / @259.6M` 排列，相同文本为 `1/4 / 0/4 / 0/4`，同一引导前缀上局部与引导首选不同的步数为 `6 / 6 / 20`，重复三字片段为 `4 → 0 / 1 → 26 / 9 → 8`，参考后缀 NLL 为 `4.201 → 4.249 / 4.736 → 4.718 / 4.384 → 4.454`。第二段两条续写在出现第一个空格后延续成长空格串，第三段有日期后连续连接号。该配置未取得稳定质量收益。第一段有一条在首选全程未变时于第 14 字首次分歧，也有一条首选变动一次但全文相同。首选变化与实际采样变化分开记。[配对续写报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/action_increment_rollout.json) · [脚本](scripts/lm/eval_action_increment_rollout.py)。

- **16M 同叶动作修正复核**。在固定摘要先验的对数概率上，加上按有效支持收缩的同叶有动作与无动作的平滑对数概率差。两分布一致时修正归零。与原混合相比，修正在 `@258.5M` 的 NLL 改善量由负转正，在 `@259.6M` 收益较原混合小。此前未用于本组动作读出对照的 `@258.0M` 上，16、32、64 步 NLL（先验 → 原混合 → 修正）为 `1.761 → 1.935 → 1.819`、`1.641 → 1.851 → 1.772`、`1.651 → 1.871 → 1.784`。相对先验的配对增益区间分别为 `[−0.185, +0.080]`、`[−0.280, +0.013]`、`[−0.279, +0.012]`，按 32 个起点重采样。四个窗口中，仅 `@259.1M` 的 16 和 32 步区间完全在零以上。相关的 S3 实验曾使用 `@258.0M`，该窗口只作为本组动作修正的复核。[动作修正报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/action_correction.json) · [脚本](scripts/lm/diagnose_action_correction.py)。
- **动作读出和候选覆盖**。`@258.0M` 的同叶无动作与有动作 NLL 为 `1.905 → 2.027`、`1.778 → 1.982`、`1.806 → 2.015`。在 `@258.5M` 的 32 和 64 步同叶动作读出也退化，`@259.1M` 则改善。定点阶段预测的增益未跨窗口复现。四个窗口都已计算完整候选池，全部 32 个起点均出现至少两种不同修正分布。候选支持为 `251–255/256`，有支持候选相对摘要先验的平均 L1 距离为 `0.22–0.31`，同叶动作与无动作分布间为 `0.24–0.34`。真实首字入池依次为 `20/21/17/23`，与候选证据覆盖分开统计。同叶和相近支持量的置换对照每窗仅能覆盖 `6–13` 个起点，`@258.0M` 的 10 个可置换起点上，原始配对的增益低于置换均值。现有分布差未给复核窗口带来预测收益，未运行本配置的配对续写。
- **首次采样分歧的单步回放**。复用原配对续写的 12 条提示、随机数和 32 步出口增量配置。局部分支的文本逐条复现。11 条在同前缀下首次采到不同符号，首选均相同，先验最高概率类别均非停留。随后两支只用局部策略。`@259.1M` 两条塌缩在第 2 步「也 → 甚」和第 9 步「而 → 空格」后分别形成 14、17 个连续空格，单步回放与持续加分的文本完全一致。前例采到的「甚」增量约为零，后例空格已是局部首选，加分使其归一化概率由约 `0.30 → 0.35`。采样经温度变换，单个候选的加分符号不能直接判定同一随机数会采到哪个符号。
- **持续加分对后续循环的作用**。`@259.6M` 的日期样本在第 8 步「6 → /」处分歧，单步改动后局部续写没有连接号串，持续加分的轨迹才出现。另一条样本的「刊登」循环出现在单步改动后，持续加分的轨迹反而打断了它。这些是同一组提示与随机数下的分叉证据，用于定位具体触发过程。该回放使用原出口增量配置，新同叶动作修正仍只做影子评估。[单步回放报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/increment_fork.json) · [脚本](scripts/lm/diagnose_increment_fork.py)。

- **16M 动作转移分块重估**。四段互不重叠的 4M 语料各自拟合出口核，复用冻结摘要。对 `@258.0M` 的 32 个原对照起点，在每段至少 8 块支持且实际出口的对数概率差绝对值达到 `0.02` 的比较中，16、32、64 步的块间平均符号一致率为 `75.3% / 77.2% / 76.3%`，平均绝对差为 `1.24 / 0.99 / 1.01` 纳特。四段训练块在同一复核窗口的配对 NLL 改善量依次为 `−0.040 / −0.044 / −0.075`、`+0.008 / +0.001 / +0.006`、`−0.056 / −0.062 / −0.048`、`−0.042 / −0.131 / −0.076`。合并估计的收缩常数乘四后，增益由 `−0.058 / −0.131 / −0.134` 收到 `−0.037 / −0.097 / −0.099`，区间仍跨零。
- **支持量与状态字段对照**。`@258.0M` 共 1,024 个起点，合并出口核支持至少 128 个不同的 256 字训练块的 677 个起点，平均 NLL 改善量为 `+0.063 / +0.060 / +0.060`。其余有支持桶的增益更弱，32 步在 `32–127` 桶略为负。入口组的平均增益在 16 步约跨 `−0.12` 至 `+0.20`；将字段直接加入动作计数后，叶层增益 `+0.049 / +0.039 / +0.042` 高于入口的 `+0.015 / +0.012 / +0.014` 和较早历史的 `+0.011 / +0.003 / +0.007`，停留时间也未超过叶层。支持分组用于提出门槛，仍需在新窗口验证固定门控。修正保持影子模式，未做续写。[稳定性报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/transition_stability.json) · [脚本](scripts/lm/diagnose_transition_stability.py)。

- **循环逐层轨迹**。`@259.1M` 两条单步分叉的空格循环中，块语法从重复起点即把空格排首位。直接采到空格的当步，块语法与基础分布的归一化份额为 `0.73 / 0.36`，SSM 首选为「而」，融合后空格份额下降约 `0.09`。写回后块语法的空格份额维持在 `0.69–0.94`，随后 SSM 的空格份额由约 `0.42` 升至 `0.96`。另一条进入空格时块语法约为 `0.51`，SSM 融合抬高约 `0.14`。下一步起块语法升到 `0.68` 以上，而 SSM 的融合增量转负。上下文和电路变化均小于 `0.02`。短语「刊登」循环中，工作记忆的首选在两字间交替，块语法与 SSM 多指向其他后继。专家份额和融合前后变化来自同轨迹记录，单专家的作用仍需关闭该专家做配对复核。
- **连接号轨迹的增量消融**。持续增量生成七个连接号。按报告从 0 开始的步号，单独关闭索引 `9` 后连接号消失，关闭索引 `13` 后仅剩两个。单独关闭 `[16,20)` 或 `[20,24)` 的增量时，七个连接号仍出现。这两处前期增量分别影响该轨迹的进入和延续。具体字符仅用于解释回放。[循环逐层报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/loop_layers.json) · [脚本](scripts/lm/diagnose_loop_layers.py)。
- **冻结支持门控复核**。在 `@258.5M` 和 `@259.1M` 以较弱窗口的平均增益排序，六个门槛与收缩组合中 `64 × 4` 最优。预设的 `128 × 1` 只低约 `0.002` 纳特，按预设近似并列规则冻结为 `128 × 1`。低支持回退先验，增益按零计入全体。开发窗口 16、32、64 步的全体 NLL 改善量为 `+0.028 / +0.027 / +0.021` 和 `+0.050 / +0.044 / +0.043`。在本组门控复核窗口 `@257.0M` 的 1,024 个起点中，三个尺度均触发 `58.4%`。触发子集增益为 `+0.031 / +0.017 / +0.017`，全体为 `+0.018 / +0.010 / +0.010`，全体重采样区间为 `[−0.011, +0.048]`、`[−0.024, +0.041]`、`[−0.023, +0.040]`。门控没有复现开发窗口的稳定增益，仍处于影子模式，未做续写。
- **门控排除起点的贡献**。同一复核窗口上，无额外门槛的同叶修正全体增益为 `+0.040 / +0.028 / +0.031`，各自相对先验的区间高于零。两规则的收缩相同，按总体均值差除以 `41.6%` 未触发比例，被门控排除的起点在无额外门槛时平均改善约 `+0.052 / +0.043 / +0.051`。这是一组描述性配对差，未计算两规则之间的差值区间。32 个实际决策里，候选过门槛为 `172/256`，真实动作在池内且过门槛为 `13/32`，整个候选池（含回退先验）有不同分布的决策是 `31/32`。过门槛候选相对先验的平均 L1 约 `0.29`。无额外门槛的结果仅作对照，冻结规则未更改。[支持门控报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/support_gate.json) · [脚本](scripts/lm/diagnose_support_gate.py)。

##### 局部专家的循环贡献

- **固定写回的单专家消融**。固定分歧前缀、实际写回符号和后续随机数，关闭块语法、工作记忆或 SSM 的评分贡献。「甚」后的 14 个空格在三组消融下分别缩为 7 个、10 个和消失。直接写回空格后，四组仍形成相同的 17 个空格，前三个后续位置的空格概率约为 `0.61–0.89`。该结果说明任意一次单独移除在此回放中都不足以打断循环，尚未做只保留单个专家的对照。「刊登」的重复三字片段原为 9，去掉块语法、工作记忆、SSM 后分别为 0、4、0，均改变写回后的第一次采样。
- **同批提示的普通续写对照**。12 条提示按原局部策略起写，不强制分歧字。局部的重复三字片段为 14，关闭块语法、工作记忆、SSM 后分别为 19、39、25。参考后缀 NLL 为 `4.440 → 4.417 / 4.421 / 4.483`。单专家消融的收益随前缀变化，当前保留完整局部策略。随后用联合消融复核直接写回空格的案例。采用通用评分规则，具体符号仅用于解读。[专家消融报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/expert_ablation.json) · [脚本](scripts/lm/diagnose_expert_ablation.py)。
- **固定写回的联合专家消融**。`@259.1M` 直接写回空格后，完整策略、只保留三者中任意一者的评分，以及关闭块语法、工作记忆、SSM 三者的配置，全部复现同一段 17 个空格。写回后的前三步空格概率在完整策略下为 `0.64 / 0.73 / 0.84`，三者关闭后为 `0.53 / 0.66 / 0.92`。同批 12 条普通续写中，完整策略的重复三字为 14，仅保留三者中的块语法、工作记忆、SSM，或三者均关闭时，分别为 43、26、21、52。这里的“仅保留”指对三组指定评分做开关。关闭三者的控制器仍保留基础类策略、虚拟 DAG 以及其余共享评分层，未单独隔离基础预测表。[联合消融报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/joint_ablation.json) · [脚本](scripts/lm/diagnose_joint_ablation.py)。
- **剩余评分链定位到类级策略**。固定已写回的前缀，关闭块语法、工作记忆和 SSM 的评分。随后的三步中，空格在类级策略的候选内份额约为 `0.71 / 0.72 / 0.86`，每步均排首位。虚拟 DAG 只额外抬高约 `0.01`，框架层首选是其他符号。融合、近期、上下文和电路处理后，空格仍排首位。这里的类级策略输出已混合类转移、类内发射和局部符号转移，并经候选截断归一化。[剩余评分链报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/remaining_layers.json) · [脚本](scripts/lm/diagnose_remaining_layers.py)。
- **类级策略分量对照**。在每个已写回前缀上固定 16 个候选。空格在局部符号转移和「类转移 × 类内发射」中均为唯一首选，前三步份额分别为 `0.74 / 0.71 / 0.71` 和 `0.63 / 0.73 / 0.94`。所属类的转移概率由 `0.32` 升至第三步的 `0.73`，空格在该类候选中的发射排名保持首位。去掉慢状态后两条路径仍把空格排首位；在调制发射的单项对照中空格排第 4 到第 5。诊断脚本对调制后发射在候选组内统一归一，生产策略先按类归一再与局部转移混合，因此定量比较慢状态的作用需按生产口径复核。[类级分量报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/class_parts.json) · [脚本](scripts/lm/diagnose_class_parts.py)。
- **重复轨迹的支持量和回退**。写回后三步均命中同一局部二阶键，空格计数为 `59,395 / 156,418`，原始延续率 `0.380`，传给一阶的权重约 `0.0057`。类四阶命中的历史随轨迹变化，三步的计数为 `10 / 33`、`3,686 / 11,014`、`25,423 / 34,683`，原始延续率为 `0.303 / 0.335 / 0.733`，回退权重为 `0.121 / 0.0088 / 0.0032`。空格所在类只有一个成员，按正式类内归一化口径，慢状态对其发射概率改变量为零。
- **训练语料的重复延续率**。前 100 万字中，重复长度为 2、3、至少 4 时，空格延续率约为 `0.315 / 0.347 / 0.692`，其余编码符号合计约为 `0.126 / 0.352 / 0.921`。原扫描脚本把已计入的倒数第二字再数了一次，报告长度字段 `3 / 4 / 5` 分别对应实际 `2 / 3 / 至少 4`，文件起始边界另计。这些是训练语料的汇总，供解释四阶类历史为什么能区分较长重复。生成轨迹上的预测校准仍需用独立真实前缀衡量。[转移支持量报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/repeat_support.json) · [脚本](scripts/lm/diagnose_repeat_support.py)。
- **真实前缀上的重复校准**。`@258.5M` 取 262,144 字，进入统计的真实前缀为 260,459 个。已写至少两个相同符号的 3,902 个前缀中，1,534 个延续、2,368 个结束。二阶、四阶、类级融合提案的全体真实符号覆盖率分别为 `73.3% / 40.6% / 49.7%`，重复结束时为 `85.9% / 61.7% / 51.6%`。在 2,368 个结束位置中，二阶给出正概率的为 2,035 个，融合提案包含真实符号的为 1,221 个，即至少 814 个位置二阶给出正概率而融合漏召回。现有 NLL 每路按各自有正概率的位置统计，全体数值为 `2.952 / 3.951 / 1.692`，结束子集为 `3.998 / 4.447 / 2.374`，报告时与覆盖率并读。融合指类级策略自身的 16 项提案，后续控制器专家未叠加。
- **重复延续的概率分箱**。已重复的前缀中，二阶预测约 `0.06 / 0.37 / 0.95` 的分箱实际为 `0.05 / 0.34 / 0.94`，预测 `0.71` 的一箱实际约 `0.55`。四阶在预测 `0.51` 时实际约 `0.85`，预测 `0.91` 时实际约 `0.77`。融合提案在 `0.6–0.8` 档有 544 个位置，预测均值 `0.705`，实际延续率 `0.327`；最高一档为 `0.917 / 0.824`。融合分箱基于提案包含上一符号的位置，候选外的样本需单独报告。当前保留原融合比例。[留出校准报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/repeat_calibration.json) · [脚本](scripts/lm/diagnose_repeat_calibration.py)。
- **类级候选逐层漏召回复核**。`@258.5M` 的 2,368 个重复结束位置中，真实后继进入类 Top-16、通过每类最多 16 个成员、进入融合打分和留在最终 Top-16 的数量依次为 `1,815 / 1,466 / 1,466 / 1,221`。总共漏掉的 1,147 个位置中，902 个在融合打分前已被筛掉，约占 `79%`。二阶有正概率而最终融合未召回的实际交集为 835 个。二阶有正概率和限额 16 项的局部提案分开统计。
- **固定 16 项输出预算的提案对照**。局部、类级、现有融合的全体召回分别为 `61.8% / 39.1% / 49.7%`，重复延续为 `100.0% / 96.3% / 97.8%`，重复结束为 `58.0% / 43.5% / 51.6%`。在全体前缀中分别取与局部、与类级共同覆盖的样本，融合的配对 NLL 差为 `−0.344`（`[−0.356,−0.333]`）和 `−0.724`（`[−0.732,−0.715]`），两项使用各自的共同覆盖集合。重复前缀中，延续概率约 `0.71` 的分箱，融合与局部的实际延续率约为 `0.33` 和 `0.55`，两路分箱样本各自统计。融合权重沿用现值。[逐层漏召回报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/candidate_drop.json) · [脚本](scripts/lm/diagnose_candidate_drop.py)。
- **局部与类级双路候选对照**。`@259.3M` 共 260,740 个前缀。现有类级候选及融合权重保持原设定，只从局部 Top-16 补入尚未进入类级打分池的候选，用当前最小类分数回退，最终仍取 16 项。全体召回 `48.97% → 51.93%`，2,299 个重复结束位置的召回 `55.20% → 56.81%`（`1,269 → 1,306`）。平均打分约 165 项，每个前缀约补入 7.2 项，补入项最终存活约 `3.5%`。真实后继属于补入候选的 36,309 个位置中，7,846 个存活；重复结束子集是 `38/168`。两版共同覆盖的配对 NLL 增加 `0.000919`，区间 `[0.000896,0.000945]`。延续概率约 `0.70` 的分箱实际延续率仍为 `0.36`。[候选合并报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/merged_candidates.json) · [脚本](scripts/lm/diagnose_merged_candidates.py)。
- **完整控制器补回对照**。从同一窗口顺序取前 96 个「重复结束、真实后继在局部 Top-16 但不在原融合 Top-16」的位置。用最近 48 字重建提示状态后，完整控制器的 16 个候选包含其中 80 个真实后继。这个子集的补回结果衡量完整控制器入口及评分机制的合力，尚未对齐前缀状态和逐层分数，不能外推为全体召回。
- **对齐前缀后的完整控制器补回**。`@259.3M` 的前 65,536 字逐字回放，573 个重复结束位置上，类级融合、局部 Top-16 和完整控制器 Top-16 分别召回 `314 / 343 / 387`，控制器名单的前 8 项召回 338。局部 Top-16 有而类级融合 Top-16 缺失的 49 个真实后继中，完整控制器已覆盖 42 个。其余 7 个对应这组局部补回方式最多约 `1.2` 个百分点的毛召回空间，实际替换还需计入被挤出的候选。此结果和最近 48 字回放的 `80/96` 同向。[对齐回放报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/controller_addition.json)。
- **64M 与 160M 固定候选对照**。`@258.5M` 取 32 个相同的 128 字真实前缀，固定词表和「64M 控制器 Top-8 加真实字」的候选池，分别用两套冻结 SSM 读出。全词表下一字 NLL 从 `4.230 → 4.163`，真实字在共享候选池的平均名次从 `4.94 → 4.56`。教师强制读出在最初 8、16、32 字的平均 NLL 从 `4.090 → 4.037`、`4.084 → 4.029`、`4.136 → 4.084`。扣除首字后，第二至第 8 字和第二至第 32 字仍各下降约 `0.051 / 0.052`。报告的 `ahead_nll` 字段实际保存平均对数概率，以上按正 NLL 表示。这些结果验证了训练规模对真实路径预测和首字候选名次的作用，尚未比较替代候选的未来结果。[固定候选规模报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/scale_64_160.json)。
- **64M 与 160M 动作条件的定点读出**。冻结两套 SSM，在 `@256.2M` 的 512 个真实起点拟合等宽线性头，在 `@258.5M` 的 128 个起点评估。相同 64 字前缀分别读推进前和推进真实首字后的状态，预测首字后第 8、16、32 个字，期间不注入其他真实符号。以仅状态 NLL 减去动作后 NLL，64M 的增量为 `+0.057 / −0.147 / +0.023`，160M 为 `+0.138 / −0.185 / −0.008`。两者的配对增量差为 `+0.081 / −0.038 / −0.031`，重采样区间分别为 `[+0.020,+0.149]`、`[−0.090,+0.014]`、`[−0.068,+0.008]`。8 步上两个模型各自的动作增量区间都跨零。此尺度的绝对 NLL 为 64M `8.262 → 8.206`、160M `8.354 → 8.216`，160M 的相对增量较大，但动作后绝对分数仍接近。此次只读出实际走过的动作后状态，未评估候选间排序或延迟控制。[定点动作条件报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/action_horizon.json)。
- **64M 与 160M 的定点阶段和首次出口读出**。两套冻结 SSM 共用 24 个叶阶段，首次出口另含停留类别。拟合用 `@256.2M` 的 64 个语料块共 1,600 个起点，复核用 `@258.5M` 的 32 个块共 800 个起点。两种读出见到动作前或推进真实首字后的状态，目标都锚在同一个起点阶段网格，跨度为 8、16、32。动作后定点阶段 NLL 为 64M `3.45 / 3.78 / 4.60`、160M `3.44 / 3.81 / 4.63`，首次出口为 64M `4.00 / 3.69 / 3.58`、160M `4.01 / 3.74 / 3.65`，均高于对应均匀基线 `3.178 / 3.219`。
- **阶段读出的动作增量**。16 步定点阶段是唯一两套模型的动作增益区间均高于零的组合，64M 为 `+0.414`（`[+0.177,+0.641]`），160M 为 `+0.371`（`[+0.121,+0.601]`），模型配对差 `−0.043` 的区间跨零。32 步首次出口的配对差 `−0.143`，区间 `[−0.265,−0.037]`。区间按单个起点重采样，相邻预测窗在同一语料块内会重叠，后续改按语料块重采样。阶段探针暂未证明对真实后续有有效读出，候选后果排序和延迟控制尚未运行。[阶段读出报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/stage_horizon.json)。
- **同批起点的计数基线**。沿用 1,600 个拟合起点和 800 个复核起点。8、16、32 步的定点阶段 NLL，从训练频率 `2.129 / 2.125 / 2.131` 变为当前叶转移表的 `1.707 / 2.001 / 2.154`；首次出口从 `2.184 / 2.202 / 2.126` 变为 `1.709 / 1.622 / 1.555`。16 步定点阶段的叶层相对频率改善 `0.124`（`[+0.055,+0.188]`），32 步定点阶段无改善。小型叶加动作表的 `62.6%` 起点回退叶层，六个组合均劣于叶层表。按 32 个复核语料块重采样后，32 步首次出口的 160M 相对 64M 动作增量差仍为 `−0.143`（`[−0.258,−0.014]`）。
- **保存的摘要基线及 SSM 修正**。既有冻结摘要使用原有拟合统计，在同批复核起点比较其自身的频率、叶层和多尺度摘要：16 步首次出口 NLL 为 `2.154 / 1.550 / 1.468`，32 步为 `2.080 / 1.481 / 1.404`。摘要相对同源叶表的改善分别为 `0.082`（`[+0.056,+0.109]`）和 `0.076`（`[+0.051,+0.105]`）。冻结摘要后线性加入 768 维 SSM 状态，16 步拟合 NLL 由约 `1.43` 降至 `0.14 / 0.16`，复核反升至 `2.52 / 2.54`，32 步复核为 `2.41 / 2.38`。仅拟合偏置时复核为 `1.48 / 1.42`。完整线性状态修正显著劣于摘要先验，两种 SSM 的修正收益之差仍跨零。阶段标签有可用的计数预测，现有线性修正出现明显过拟合。[同批基线报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/stage_baselines.json)。
- **低维正则化首次出口读出**。冻结摘要及两套 SSM，比较原摘要、仅拟合偏置、PCA 降维后的零初始化线性修正。PCA 只用拟合数据，维数在 `8 / 16 / 32` 中选择，L2 和停止步数也只在选参窗口比较。拟合 `@256.2M`、选参 `@252.0M`、复核 `@252.5M` 各 64 个语料块、1,600 个起点。每个跨度共享一套超参给两个检查点和动作前后读出。配对区间按语料块重采样。
- **16 步通过摘要基线**。选中 8 维、L2 `0.01`、16 次优化步。选参窗口中四组读出平均 NLL 为 `1.336`，摘要为 `1.355`。独立复核中摘要、仅偏置为 `1.399 / 1.406`；64M 与 160M 的动作前 NLL 分别为 `1.363 / 1.364`，动作后为 `1.352 / 1.349`。两个动作后读出相对摘要的增益为 `+0.048`（`[+0.030,+0.067]`）与 `+0.050`（`[+0.032,+0.070]`）。动作相对动作前状态的增量分别为 `+0.012`（`[+0.0005,+0.023]`）与 `+0.015`（`[+0.003,+0.026]`），两模型的动作增量之差 `+0.003`，区间 `[−0.001,+0.007]`。
- **32 步结果随窗口变化**。选中 16 维、L2 `0.1`、16 次优化步。选参窗口中四组平均 NLL 为 `1.348`，高于摘要的 `1.335`。独立复核中摘要、仅偏置为 `1.369 / 1.378`，两套模型的动作前读出均约 `1.350`，动作后为 `1.340 / 1.341`。动作增量之差 `−0.001`，区间 `[−0.005,+0.002]`。32 步保留为探索结果，后续以 16 步配置为固定读出，对照独立窗口的候选区分度，再在延迟控制做同起点分叉。当前验证范围是观测路径上的出口预测，动作引导维持影子模式，`@260M` 未使用。[低维读出报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/stage_residual.json)。
- **16 步文本候选的影子分叉复核**。拟合移至 `@251.0M`，用 `@253.0M` 的 64 块、255 个起点复核；提交和分叉使用同一 chunk 匹配，255 次真实提交的 SSM 状态逐项一致，87 次命中非零 chunk。64M / 160M 的动作后读出相对动作前状态的 NLL 改善为 `−0.004 / −0.004`，区间均跨零；相对冻结摘要仍改善 `+0.067 / +0.078`。1,785 个替代分支对局部首选的平均 L1 为 `0.159 / 0.158`。在 165 个真实字入池的起点，匹配真实出口的 NLL 差为 `+0.007 / +0.012`，区间均跨零。旧的无 chunk 分叉结果仅作历史参考。[文本分叉复核](results/ssm_training_check/multiscale_stage_16m/sibling_value/stage_candidate_fork.json)
- **16 步延迟控制的配对方法**。同一起点共享待执行队列、后续动作和环境随机数。控制端用独立配对样本拟合线性观测模型，预测候选生效后的第一条观测，再用 8 维状态修正和冻结摘要读出出口。分叉用于离线单次选择。常规和重力提高 12% 时，分别评估 352 和 323 对。初版的动作后读出相对动作前状态降低 NLL `0.075 / 0.064`，两种读出给出的实际后段回报排序仍与动作计数表接近。
- **候选排序阶段结论**。控制复核显式保存动作，并用两半配对分别拟合基础读出和残差。动作后读出的出口 NLL 仍降低 `0.065 / 0.058`，但常规和变重力下相对动作计数表的全体 64 帧回报差为 `−0.060 / −0.257`，区间均低于零。两个窗口各有 13 对改选，均从动作 0 改为动作 1。预测状态差和真实状态差同向。价值表只统计第 16 帧之后的回报，分歧样本的损失主要落在前 16 帧。冻结 16 步低维修正，回到真实下一字监督。[复核报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/stage_residual_paired_control.json) · [分歧诊断](results/ssm_training_check/multiscale_stage_16m/sibling_value/control_disagreement.json)

##### 动作证据的连续收缩

- **一致性收缩冻结复核**。在 `@256.2M` 比较两个连续形式，冻结的是先按支持量收缩同叶修正，再用块间平滑对数比的平均余弦一致性决定修正分布和摘要先验的权重。`@256.8M` 的 1,024 个起点上，16、32、64 步的全体 NLL 改善量为：无额外门槛 `+0.033 / +0.029 / +0.029`，冻结 `128 × 1` 对照 `+0.034 / +0.032 / +0.031`，一致性收缩 `+0.034 / +0.029 / +0.029`。各规则相对先验的区间均高于零，规则间点估计差约 `0.000–0.003`。该报告保存了无额外门槛减去冻结门槛的配对区间，后续另报与一致性收缩的两两配对。
- **冻结门槛的配对差与候选诊断**。`@257.0M` 上无额外门槛减去 `128 × 1` 的配对差为 `+0.022 / +0.018 / +0.021`，区间为 `[−0.007,+0.052]`、`[−0.007,+0.045]`、`[−0.004,+0.048]`。一致性收缩在 `@256.8M` 的 32 个实际决策上有 `252/256` 个候选改变所检查的出口类别概率，`32/32` 个决策的候选包含不同完整分布。后续核对了实际衰减和两两配对差。`128 × 1` 只作为冻结对照，动作修正维持影子模式，`@260M` 继续封存。[收缩复核报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/reliability_shrink.json) · [脚本](scripts/lm/diagnose_reliability_shrink.py)。
- **一致性收缩的配对差和实际作用**。`@256.8M` 上一致性修正减去无额外门槛的同叶修正，16、32、64 步的全体配对增益为 `+0.0009 / +0.0008 / +0.0007`，语料块区间均高于零。减去冻结 `128 × 1` 为 `+0.0005 / −0.0023 / −0.0018`，区间均跨零。1,024 个真实动作中，低于 `0.5` 的 15 个点已无修正，修正距离均为零；另外 1,009 个点在 16 步的平均权重为 `0.986`，相对先验的 L1 从 `0.293` 降至 `0.289`。32 个决策的 256 个候选均无低一致性样本，平均权重约 `0.981`，L1 为 `0.286 → 0.281`。当前余弦一致性量对有证据的候选几乎没有区分力。[配对与衰减报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/agreement_pairs.json) · [脚本](scripts/lm/diagnose_agreement_pairs.py)。
- **留块预测误差筛选**。用其余 4M 训练块的有动作分布和无动作叶边际分别预测留出块的实际出口分布。只在平均留块 NLL 改善为正时应用修正。复核 `@256.8M` 的 1,024 个起点，16、32、64 步筛中 `425 / 407 / 399` 个起点。筛中组原无门槛修正的平均 NLL 改善量为 `+0.102 / +0.095 / +0.095`，其余组（含缺少可比较训练块的情况）为 `−0.016 / −0.015 / −0.014`，其余组区间均跨零。未通过判据的起点回退摘要先验并计入全体。
- **全体配对验收**。筛选后的全体增益为 `+0.042 / +0.038 / +0.037`，相对无额外门槛修正多 `+0.009 / +0.009 / +0.008`，区间均跨零。相对冻结的 `128 × 1` 为 `+0.009 / +0.006 / +0.006`，仅 16 步的配对区间高于零（`[+0.002,+0.015]`）。该诊断只评分观测到的真实动作，尚未比较控制器其他候选的决策收益。[留块误差报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/block_error.json) · [脚本](scripts/lm/diagnose_block_error.py)。
- **留块判据在 `@255.0M` 的复核**。沿用冻结判据，在 1,024 个起点上的 16、32、64 步全体 NLL 改善量为 `+0.058 / +0.052 / +0.051`。相对冻结 `128 × 1` 的配对差为 `+0.012 / +0.016 / +0.014`，仅 16 步区间完全高于零（`[+0.002,+0.023]`）。相对无额外门槛的修正，三个尺度分别少 `0.044 / 0.035 / 0.037` 纳特，配对区间均低于零。16 步未通过筛选的 574 个起点占 `56.1%`，应用无额外门槛修正仍改善 `+0.078`（`[+0.056,+0.099]`）；通过的 450 个起点改善 `+0.133`。当前判据在这一窗口区分了收益大小，但直接回退摘要会丢掉可测的正收益。该窗口用于这套 16M 出口模型和 64M 检查点的复核，若扩训至包含该片段的 256M 区间，应重新划分开发窗口。[255M 复核报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/block_error_255m.json)。
- **留块误差的连续幅度复核**。在 `@254.5M` 的 1,024 个起点上，用 sigmoid 把 16 步留块 NLL 差映成修正权重，缺少留块对照时权重为 1。无额外门槛修正和连续缩放相对摘要先验的全体增益分别为 `+0.061 / +0.056`，缩放减去无门槛为 `−0.006`（`[−0.015,+0.004]`）。缩放减去冻结 `128 × 1` 为 `+0.018`（`[+0.005,+0.034]`）。留块得分为正、非正和缺少对照的三组平均权重为 `0.53 / 0.43 / 1.00`。该幅度映射未证明优于无额外门槛的同叶修正。[缩放复核报告](results/ssm_training_check/multiscale_stage_16m/sibling_value/error_scale.json) · [脚本](scripts/lm/diagnose_error_scale.py)。
- **动作证据后续口径**。摘要先验与无额外门槛的同叶修正作为主要影子对照，`128 × 1` 只作冻结对照。留块误差用于诊断分组。若继续校准，训练留块直接预测将用于决策的融合分布，比较「摘要加修正」与「仅摘要」对实际出口的 NLL，并独立验证相关性和幅度。主指标为全体起点的配对 NLL，另记录实际候选池覆盖。动作修正保持影子模式，`@260M` 继续封存。

---
## 历史归档索引

2026-11-27 及更早的非近期记录已原样迁出至以下只读归档文档：

| 日期 / 范围 | 归档文件 | 主要内容 |
|---|---|---|
| 2026-11-24 ~ 2026-11-27 | [TODO-2026-11-27.md](docs/archive/TODO-2026-11-27.md) | Phase 1–17 阶段总结/方差树/串联主动剪枝/在线 LCB/点事件失败记忆/变物理节点变量/关系差特征/残差门控世界重拟合，及早期多视窗转移与阶段记忆基座记录 |
| 2026-11-23 | [TODO-2026-11-23.md](docs/archive/TODO-2026-11-23.md) | 方向校正、晚间更新、里程碑/阶段总结、Batch 6（图重写/规则库）、P0 time-in-state、Batch 7（B0–B1-plan）、Batch 8（6 步 executor / span / 事件线） |
| 2026-11-21 | [TODO-2026-11-21.md](docs/archive/TODO-2026-11-21.md) | 历史状态快照、Batch 4 尾项、记忆树/阶段图/多尺度历史设计稿、第二层诊断、质量门与 A/B 协议、旧 README 归档索引 |
| 2026-11-20 及更早 | [TODO-appendix-2026-11-20.md](docs/archive/TODO-appendix-2026-11-20.md) | 四子代理解剖附录（信息流/收敛/常数/文献）、死机制清单、三子代理审计整合、早期质量/泛化瓶颈与节点中心改造记录 |
