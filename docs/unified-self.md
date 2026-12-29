# 统一自身状态与动作接口（首版尝试）

本轮尝试把“系统自身”直接放进与任务状态相同的节点状态图、输入输出端和转移模型中，而不是维护一个严格隔离的内部控制器。

## 1. 当前实现

实现已迁入统一自身接口包 [core/self_interface/unified.py](../core/self_interface/unified.py)；旧 `core/arch/unified_self.py` 保留兼容重导出。

- `UnifiedNodeGraph`
  - 把 `NodeBank` 的普通状态坐标与 **全部** input node 拼成一个有限向量；
  - 默认 input node（`pain` / `value` / `risk`）和后来注册的 `internal.rule.*` 都走同一个编码/解码接口；
  - 不再要求“内部节点只能作为不可见的旁路”。
- `LayeredTransitionPredictor`
  - 一个确定性的小型多层 tanh MLP，使用 mini-batch Adam 训练；
  - 输入输出标准化，线性输出层；`UnifiedSelfModel` 另加一条 ridge 线性跳过路径，学习状态增量。
- `UnifiedSelfModel`
  - 统一输入：当前统一状态 + 外部动作 one-hot + 内部动作 one-hot；
  - 统一输出：下一时刻任务状态坐标 + 全部 input node 值的增量；
  - 所有任务状态节点和系统自身节点由同一个模型预测；
  - `choose_internal_action` 用同一个模型对候选内部操作做反事实预测，按调用者给出的 `utility` 与成本选择操作；可为不同候选提供各自的动作前状态，避免把 `defer/swap` 的提案读数混在一起；
  - 支持检查点（普通 pickle）和 `evaluate()` 的 MAE 诊断。
  - `control_mode` 默认 `off`；`shadow` 只预测并记录 `unified_control`，不改变真实动作；`live` 在模型达到 `control_warmup` 后允许覆盖规则池的保留/换位/等待选择。可随时切回 `off`。

## 2. 接入宿主的方式

- `InternalTransitions(..., shared=True)`（通过 `pool_transitions(..., shared=True)`）把内部输入节点注册到主节点图，`internal_only=False`，因此它们也进入主 `NodeFeatureMap` / `EdgeBank` 可见范围。
- `build_search_system(..., unified_self=UnifiedSelfConfig(...))` 是显式 opt-in；不传时默认路径完全不变。
- 宿主 `collect_round` 在内部决定结算后记录一条真实联合转移：
  `(s_t, external_action_t, internal_action_t) -> s_{t+1}`；
  使用结算前后的真实状态，不把模拟分支或当前决策前的未来值写入。
- `System.fit` 在真实回放上重新拟合统一模型；`evaluate` 只读预测，不追加训练样本；`reset_run_state` 清空统一模型。
- 内部动作选择由 `PointerRetention` 在 `control_mode` 开启时把候选 `InternalAction` 交给统一模型：先按动作构造带候选提案读数的动作前状态，预测下一统一状态，再用调用方内部效用比较 `keep/swap/defer`。`off` 保持原策略；`shadow` 只记录 `unified_control`；`live` 在模型达到 `control_warmup` 后修改实际选择。
- 训练样本的决策输入会清空上一决定遗留的 `executed/prediction/after/error` 等前缀字段并发布本轮 `before/context/proposal/expected` 读数，避免把陈旧结果当作当前候选特征。

## 3. 真实宿主预测探针结果

[unified_self_probe.py](../probes/unified_self_probe.py) 在原有规则池宿主（`Stream` + `StageRecall` + `Retention`）上运行：

```powershell
.\.venv\Scripts\python.exe -B -m probes.unified_self_probe
```

默认配置：600 步、隐藏层 `(48, 24)`、80 epochs；按时间顺序前 60% 训练、后 40% 留出评分。

| 指标 | 统一模型 | 持久化基线（下一状态=当前状态） |
| --- | ---: | ---: |
| 任务状态 MAE | 0.00013 | 1.0000 |
| 全部 input node MAE | 0.00845 | 0.04198 |
| 全统一向量 MAE | 0.00833 | 0.05607 |

留出集共 250 条样本；统一图包含 1 个任务状态坐标与 67 个 input node（其中 64 个规则池内部输入节点已共享进主图）。本轮补充了决策前上下文清零/候选读数注入后，内部输入预测 MAE 从上一版的 0.0299 降到 0.00845。

## 4. 配对内部操作控制探针

[unified_self_control_probe.py](../probes/unified_self_control_probe.py) 先在同一宿主上收集 warmup，再冻结同一快照，分别运行 `off` / `shadow` / `live` 三条配对臂：

```powershell
.\.venv\Scripts\python.exe -B -m probes.unified_self_control_probe
```

本次单任务流（warmup 300 步、测试 600 步、规则池 `Retention` 为 live、统一模型 `control_mode` 分别切换）：

| 臂 | 外部 StageRecall 正确率 | 内部决定数 | 统一覆盖数 | 已验证规则数 |
| --- | ---: | ---: | ---: | ---: |
| `off` | 0.5000 | 53 | 0 | 0 |
| `shadow` | 0.5000 | 53 | 36（仅记录） | 0 |
| `live` | 0.9575 | 3 | 2（实际选择 `keep`） | 1 |

`shadow` 与 `off` 的外部结果和内部动作完全一致，只多出预测量；`live` 在统一模型预测下多次选择 `keep`，没有再换入未验证路径，外部正确率上升，同时内部决策数下降。将同一 `live` 宿主随后切回 `off`，后续阶段的 `unified_control` 计数为 0，说明权限可以回退；检查点也能恢复到切换前状态。

注意：这是单个确定性 `Stream` 宿主、单份 warmup 快照上的配对接线验证；它说明模型能影响真实内部操作并产生可观测结果，不证明跨任务稳定收益。`live` 目前仍以调用方提供的内部效用（规则池当前成员准确率）为目标，未做自动安全门或长程探索约束。

## 5. 多样性任务族检查

[unified_self_diverse_probe.py](../probes/unified_self_diverse_probe.py) 使用同一宿主、同一 warm-start 决策策略、同一统一模型配置，只替换任务观察流的时序结构；三个臂从同一 warmup 快照出发：

```powershell
.\.venv\Scripts\python.exe -B -m probes.unified_self_diverse_probe
```

配置：warmup 140 步、测试 900 步、规则容量 4、`min_confirmations=180`、`control_warmup=80`、隐藏层 `(32, 16)`、60 epochs。`StageRecall` 使用同一个固定阶段需求以隔离规则结构差异。

| 任务 | 观察结构 | `off` 正确率 | `live` 正确率 | 内部决定 off→live | `live` 控制 | 已验证规则 off→live |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| `alternating` | 1 维周期 2 | 0.600 | 0.917 | 98→17 | keep 13 | 0→4 |
| `period3` | 1 维周期 3 | 0.400 | 0.619 | 90→73 | keep 16 / defer 25 | 0→4 |
| `period4` | 1 维周期 4 | 0.200 | 0.484 | 129→43 | keep 34 / defer 2 | 0→4 |
| `two_channel` | 2 维 `[t%3, (t-1)%3]` | 0.400 | 0.659 | 84→47 | keep 40 | 0→3 |
| `delayed_bit` | 两帧方波、需多跳指针 | 0.400 | 0.495 | 104→44 | keep 38 | 0→4 |
| `random_bits` | 独立随机位 | 0.513 | 0.513 | 142→114 | keep 34 / defer 35 | 0→0 |
| `ramp` | 单调斜坡 | 0.000 | 0.000 | 0→0 | 无 | 0→0 |

所有 7 个任务中 `shadow` 的事实动作序列与 `off` 完全一致（`shadow_matches_off=True`），只有 `live` 改变了内部动作。典型规则：

- `alternating` live 得到 4 条已验证指针路径：`query_offset=-1, offsets=(1,)`、`(-2,(2))`、`(-3,(3))`、`(-2,(2))` 带守卫 `(0,-3,-1)`；命中 657/649/625/617，失误均为 0。`off` 因反复换位，只有 59/51/27/19 次命中且 0 条验证。
- `delayed_bit` live 发现多跳路径 `offsets=(1,-2,2)`、`(1,-3,3)`、`(3,-3,3)` 并全部验证；对应规则命中约 310–322、失误 0。
- `random_bits` live 规则只有 34/26、16/12 等命中/失误，未误验证；外部正确率保持 0.513，没有靠规则表过度拟合。
- `ramp` 只有一条 `offset=(1)` 候选，命中 172、失误 173，未验证；没有触发内部操作。

机制判断：

- **有效部分**：统一模型看到候选动作前状态后，确实在真实选择点抑制了过早换位，使已有规则积累到验证条件；在可预测的 5 个任务上外部正确率提升约 10–37 个百分点，同时内部决定数下降。负例（随机、斜坡）没有被错误改写，`shadow` 零副作用，检查点/回退路径有效。
- **暴露的问题**：`live` 在上述所有任务中一次都没有选择 `swap`，只选 `keep` / `defer`。当前内部效用偏重“预测当前池成员准确率”，会自然偏好保留已占位规则，具有探索坍缩风险。若规则初始质量较差，过度保留可能延迟发现更好路径。
- **下一步护栏**：保留基线策略的探索配额或加入预测不确定性/信息增益项；在规则验证收益上做多窗口配对；使用最终外部结果和规则多样性共同决定是否授予 `live` 权限。当前结果仍来自人工固定阶段需求的合成任务族，真实端到端任务需求尚未纳入结论。

## 6. 边界与下一步

- 不引入任务 ID、任务专用特征或任务分支；模型只知道统一节点值、外部动作和内部操作名。
- 输入节点数量必须有限，节点图宽度固定；模型默认关闭，不影响旧路径。
- `control_mode="off"` / `"shadow"` 是默认安全路径；`live` 必须显式配置，并应在配对验证通过后才启用。
- 下一步要加入动作多样性/探索护栏、真实任务阶段需求和多快照验证，再决定是否改默认内部决策权限。
