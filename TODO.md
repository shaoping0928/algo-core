# TODO（核心架构演进与质量看板）

> **当前详细流水看板**：[docs/current-tasks.md](docs/current-tasks.md)
> **技术细节与默认配置**：[docs/current-status-and-config.md](docs/current-status-and-config.md)
> **设计原则**：[docs/hierarchical-state-design.md](docs/hierarchical-state-design.md)
>
> 注：2026-12-10 及更早的阶段性诊断与实验流水已精简并归档至文末索引。

---

## 一、近期改造方向与进度（2026-12-11 ~ 2026-12-12）

### 1. 统一读出与节点电路架构收敛（已完成）
- **核心架构**：`ReadoutBank` 作为唯一 value/risk 读出头，`LocalForestValue` 退居慢速 field；`NodeFeatureMap`（含节点电路 `NodeCircuitField` + OpenCL GPU 加速）与 `StaticStateFeatures` / `TargetBuilder` / `ScorePolicy` 完成职责剥离与统一闭环。
- **默认主线**：`feature_readout="node"`，开启 `node_include_edges`、`node_include_input_edges`、`node_include_circuit`、`node_circuit_gpu`、`node_select_features`。

### 2. 链式多跳搜索与双向虚拟节点迁移（已完成，`e3b47d0` / `ffb89bd`）
- **链式多跳搜索（`SequenceSearchPlanner.hop_steps`）**：从旧版 `chained_search` 迁入，`hop_steps > 1` 时在 hop 内全量展开、仅在 hop 边界按 `beam_width` 剪枝（默认 `0` 保持逐帧束搜索向后兼容）。
- **双向转换像虚拟节点 DAG（`core/arch/virtual_nodes.py`）**：
  - 迁入 `VirtualNode` 与 `BidirectionalVirtualNodeDAG`，支持前向 `Post(x)` / 后向 `Pre(y)` 概念节点、包含边、交集/差集派生、2-step 双模拟分裂细化及双向桥接 `Post(start) ∩ Pre(goal)`；
  - 新增 `VirtualBridgeAdvisor`（opt-in，默认关闭），将连续状态离散化为虚拟节点 DAG 并在 `SequenceSearchPlanner` 推演时提供长程桥接加分。
- **稀疏回报期转移特征保留（`StaticStateFeatures.min_next_corr`）**：opt-in（默认 `0.0`），在即时 `dopamine`/`pain` 相关性之外，保护对核心状态转移残差 `next_core - core` 有解释力的派生/电路特征。

### 3. 阶段记忆、需求与反馈复核（2026-12-12）

- `StageBridge` 从完整阶段段落的中位数摘要建图，按同一套边界规则推进。评测会切换阶段、重新规划，但冻结信用和电路 R/C。训练只为真实执行的预测保留证据，每段最多结算一次。
- 修复了运行时修改 `stage_bonus_weight` 未同步给 `ScorePolicy` 的问题。旧脚本中途切换权重做的消融需要复核。`evaluate(details=True)` 的 `stage_events` 记录边界、需求、局部首选和实际动作。
- 保持 `stage_search`、`stage_prefer_validated_factor`、`stage_guard_return` 默认关闭。后两项分别用于复核已验证特征在当前转移上是否仍有效、目标到达时的折扣回报是否低于同局均值。

在同一训练种子、5 个 Flappy 世界、上限 2,000 帧的诊断中，先训练 4 × 500 帧，再关掉阶段加分采集 500 帧反馈，不重拟合阶段图。每行复用同一模型，仅切换评测打分。

| 采集前四轮时启用回报检查 | 关闭阶段加分 | 加分 0.05 | 加分 0.05 并检查回报 | 轨迹上的改选 |
|---|---:|---:|---:|---|
| 否 | 1774.4 | 152.0 | 152.0 | 20 次，均为追求 `regime_enter` 的特征 8 |
| 是 | 1515.4 | 1709.0 | 1709.0 | 194 次，均为追求 `regime_enter` 的特征 3 |

第二行的净提升全部来自一个世界。两行的训练轨迹不同，特征编号随模型而变。回报检查在评测时没有改变任何一组结果。复现用 `python probes/architecture_stage_audit.py --paired-calibration 500`，第二行加 `--guard-training`。

表中改选次数仅比较剪枝后仍在束内的候选。另在第一行的世界 200、201 上，从相同起点分别跑两次完整搜索，首次分歧出现在 `step=106 / 31`（从 0 计），均由动作 0 改为 1。只采纳这一次后恢复局部策略，两局都达到 2,000 帧；持续开启后分别为 152、72 帧。轨迹见 `results/stage_first_divergence.json`。

**下一步** 逐步冻结首次分歧后的前缀，分别核对剪枝前后的分支、同一需求的重复加分和再次改选。按来源阶段、目标阶段和特征方向统计后续回报差。到达率和整局相对回报都不足以证明改选有益。

---

## 二、最新测试与评测结果

- **全量回归测试**：`unittest discover -s tests -t .` → **`1262 tests OK`**（`164.80s`，含 [test_arch_chained_and_virtual_nodes.py](tests/test_arch_chained_and_virtual_nodes.py) 新增 7 条单测）。
- **标准连续控制基准**（默认栈，4 轮 × 500 步，3 个随机种子 × 10 个评测世界）：
  - **Flappy** (`lag=3, cap=2000`)：均值 **`1644.9`**，中位数 `1732.8`（`1451.7 / 1732.8 / 1750.2`）
  - **Pendulum** (`lag=0, cap=400`)：**`400.0 / 400.0 / 400.0`**（零死亡）
  - **Pendulum** (`lag=1, cap=400`)：**`400.0 / 400.0 / 400.0`**（零死亡）
  - **CartPole** (`lag=2, cap=500`)：均值 **`345.0`**，中位数 `319.0`（`251.3 / 319.0 / 464.7`）
- **稀疏目标与记忆任务诊断**：
  - **Memory (`DelayedCueMatchEnv`, `cap=120`)**：`visible=4.93`、`hidden(circuit_memory)=5.67`，接近 4 选 1 随机期望（默认 `value_weight=0.01, risk_weight=100.0` 偏重生存避险而非即时匹配回报）。
  - **MountainCar (`DelayedMountainCar`, `lag=0, cap=200`)**：
    - 世界模型物理预测极准（1000 步后 1 步 RMSE `pos=0.00156, vel=0.00159`，10 步开环误差 `pos=0.00072, vel=0.00002`）；
    - 无预演下自发探索为 `0.00`（未触发登顶）；
    - 给予首轮 300 步摆荡预演 + 平衡权重（`value_weight=1.0, risk_weight=1.0`）后：`hop_steps=0` 成功率 `0.00`（`td` 为 `0.10`），开启 **`hop_steps=3` 成功率跃升至 `0.50`**（`mean_steps=163.9, mean_return=5.00`）。
- **特征保留与虚拟桥接小规模 A/B**（2 种子，`node_min_next_corr=0.05 + virtual_bridge=True, vb_w=0.5`）：
  - 机制闭环跑通：CartPole 保留列 `4 → 59`，双向虚拟节点长出 `92–194` 个；
  - 效果尚待调优：MountainCar `s0` 成功率 `0.50 → 0.40`（`s1` 持平 `0.10`），CartPole 均值 `457.1 → 437.4`；当前保持 opt-in 默认关闭以维护基线稳定。

---

## 三、当前瓶颈与不足之处

1. **稀疏无回报期的特征保留与冗余矛盾**：
   `StaticStateFeatures` 默认仅按即时 `dopamine`/`pain` 相关性筛选，在无正回报早期会剪掉高阶/电路特征（如 MountainCar 从 58 维裁到 4 维，失去“势能-动能转换”表达）；但若粗放放开 `min_next_corr`，又会保留大量共线/冗余特征影响森林泛化。
2. **好奇心探索受时间/计数伪影稀释**：
   `InputNovelty` 对包含递增计时通道（如 `_alive`）的全观测向量做离散计数，导致小车在谷底随时间推进也会不断踩到“新奇桶”，无法迫使策略扩大摆荡振幅。
3. **`hop_steps` 仍属扁平分段而非真正分层规划**：
   链式多跳只是固定步长的机械分段展开，段间没有语义阶段边界或上层子目标条件价值；在纯稀疏长视界任务上仍依赖预演跨越冷启动。
4. **虚拟桥接与节点区域/阶段系统尚未打通**：
   `VirtualBridgeAdvisor` 目前采用固定等距网格分箱且直接线性叠加到 `cand_cost`，未与 `NodeRegions` 自适应划分或 `StageBridge` 阶段信号融合。
5. **价值/风险尺度未按任务分布自适应**：
   同一套 `value_weight=0.01, risk_weight=100.0` 在避险生存任务上表现良好，但在需要积极追逐即时 `dopamine`（如 `Memory`）或存在微弱固定 step pain 的任务（如 `MountainCar` 每步 `pain=0.01`）上会压制价值梯度。

---

## 四、后续发展方向

1. **特征自主生长与非监督筛选**：
   结合节点电路的积分/差分轨迹特征与多步转移预测残差，设计带正则/去冗余约束的特征准入机制，使“速度、势能与状态变化方向”等中间物理概念在无外在回报期也能留存并服务于价值拟合。
2. **将时间先后顺序压缩到单时刻可解析**：
   把状态节点变化轨迹、近期决策历史与长程转移方向统一编码进单时刻状态表征与虚拟节点索引，使单步推演能直接读取“从何而来、去往何处”的时序因果。
3. **虚拟节点与阶段分层规划融合**：
   用 `NodeRegions` / 概念聚类替代 `VirtualBridgeAdvisor` 的静态分箱，把 `BidirectionalVirtualNodeDAG` 的 `Post(start) ∩ Pre(goal)` 桥接接入 `StageBridge` 作为可学习的阶段子目标，实现“上层定阶段目标、下层局部展开”。
4. **去时间伪影的内在探索**：
   在 `InputNovelty` 中屏蔽单调时钟/存活步数维（利用已有的 `_detect_monotone_drift` 信息），并结合状态轨迹振幅与预测不确定性驱动探索。
5. **价值/风险尺度自适应**：
   按回放池内 `dopamine` 与 `pain` 的实际量级与方差动态平衡规划器打分权重，使同一默认配置能同时覆盖生存避险、记忆匹配与稀疏登顶任务。

---

## 五、历史归档索引

过时记录已原样迁出至以下只读归档文档：

| 日期 / 范围 | 归档文件 | 主要内容 |
|---|---|---|
| 2026-12-08（设计文档 2.8–2.22） | [design-diagnostic-log-2026-12-08.md](docs/archive/design-diagnostic-log-2026-12-08.md) | sum-value 时代的风险/价值诊断弧线（多被 2.23/2.24 修复推翻或吸收） |
| 2026-12-07 及更早（架构） | [TODO-continuous-control-log-2026-12-07.md](docs/archive/TODO-continuous-control-log-2026-12-07.md) | stage bridge、taxonomy P0–P2、预测状态/价值头等组件的早期实验记录 |
| LM / SSM 多 Agent 线 | [TODO-lm-ssm-board-2026-12-07.md](docs/archive/TODO-lm-ssm-board-2026-12-07.md) | 项目背景、可复用资产、LM 任务看板、S1–S5 强化计划 |
| 2026-11-24 ~ 2026-11-27 | [TODO-2026-11-27.md](docs/archive/TODO-2026-11-27.md) | Phase 1–17 阶段总结/方差树/串联主动剪枝/在线 LCB/点事件失败记忆等早期记录 |
| 2026-11-23 | [TODO-2026-11-23.md](docs/archive/TODO-2026-11-23.md) | 方向校正、Batch 6–8（图重写/规则库/time-in-state/executor） |
| 2026-11-21 | [TODO-2026-11-21.md](docs/archive/TODO-2026-11-21.md) | 历史状态快照、记忆树/阶段图/多尺度历史设计稿、质量门与 A/B 协议 |
| 2026-11-20 及更早 | [TODO-appendix-2026-11-20.md](docs/archive/TODO-appendix-2026-11-20.md) | 四子代理解剖附录、死机制清单、早期质量/泛化瓶颈与节点中心改造记录 |
