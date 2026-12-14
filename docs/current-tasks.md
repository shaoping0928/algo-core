# 当前任务看板

> 更新于 2026-12-15。
> 技术细节与默认配置：[docs/current-status-and-config.md](current-status-and-config.md)。
> bug 审计：[docs/logic-bug-audit.md](logic-bug-audit.md)。
> 设计原则：[docs/hierarchical-state-design.md](hierarchical-state-design.md)。
> 实验进展流水：[TODO.md](../TODO.md)。

---

<a id="register-next"></a>
## 2026-12-15　内部决策的下一轮验收

[两槽轨迹审计](self-monitoring-design-2026-12-14.md#read-audit) 已完成。下一轮限定在直接 FittedQ 的可选寄存器路径。每条训练经历只结算一次实际动作和真实反馈，重建结果不增加外界帧、标签或信用。

| 优先级 | 待验证的改动 | 验收方式 |
| --- | --- | --- |
| P0 | 给当时的内部操作和绑定保留策略版本，另建冻结策略对同一历史的只读解释 | 先用同一批前缀比较原始分组与重新分组的反馈冲突率、各动作支持量和预测残差，再到新世界检验真实决策。回放能逐步复原原记录 |
| P0 | 用到期反馈校验选读、停止和保留估值 | 分开记录读后改对、改错、未改选及放弃写入的后果。对未执行操作只做离线分析，不能记为真实回报 |
| P1 | 学习已读内容给定时另一条记录的增量信息 | 保持两槽、每步两次操作，与单读、固定双读、写入优先对照。检查列置换、跨种子和随机延迟单线索表现 |

验收同时报告全体成功率、操作数与失败轨迹。离线读出能区分样本，仍需在新世界验证实际策略。禁止用任务字段、答案、槽号或固定改选顺序决定读写。

## 2026-12-11 本轮改进方案与状态

> 详细结论：[perf-vs-logic-evaluation-2026-12-10.md](perf-vs-logic-evaluation-2026-12-10.md)。
> 设计：[prediction-failure-memory-design.md](prediction-failure-memory-design.md)、[association-recall-design.md](association-recall-design.md)。

| 方向 | 本轮结论 / 状态 |
|---|---|
| 评估方法论 | ✅ 性能优化与逻辑优化已分开；性能路径固定为逐位一致构建器 + Numba OFF；先只读审计，再短轮次接入 |
| 逐位一致构建器 | ✅ 3/3 seed 逐轮复现 y50；单次 fit 2.5×，端到端 1.1–1.8× |
| Numba | ✅ 同构建器/同 venv 三 seed：mean 与 cap 3/3 下降；确认默认关闭 |
| 旧向量化构建器 | ✅ 6 seed 配对 4 正 2 负，95% CI 含 0，符号检验 p=0.34；判定偶发结构漂移，不采用 |
| 逻辑优化（gate-off boost） | ✅ 四任务 20R / Flappy 10R 均完成；s0/s1 有增益、s2 退化，未通过三项验收；50R 结论保留为历史基线 |
| 代码审查与修复 | ✅ streak/quality_gate 解耦、未激活规则 addition gain、probe 准入否决、旧 pickle getattr；全量 1197 tests OK |
| 预测失败记忆 V1 | ✅ `PredictionFailureMemory` + 只读审计探针 + 10R 接入完成；s0/s1 有信号，s2 退化；hybrid 无额外收益 |
| 连续流 + 每步反馈 | ✅ 5000 步连续 world + online TD 残差，3 seed 完成；r5–r10 均值 1928.8 / min 均值 1754.1 / cap 0.72（10R failure 为 1344.8 / 712.6 / 0.33） |
| 共现 / 联想方向 | ✅ 设计文档完成：Jaccard、多跳扩散、association value、propose/judge、stage 级联想；尚未实现 |
| 并行与评测 | ⚠️ 当前连续流按 run 并行，但每个 run 的 checkpoint 评测串行；下一轮需 eval pool / 流水线 |
| readout 架构收敛 | ✅ Phase A/B 完成：`ReadoutBank` 成为唯一 value/risk 读出头；forest 只是其慢速 field；fast value head 由 bank 内部管理，factory 不再产生 wrapper |
| 节点特征批量路径 | ✅ `NodeFeatureMap.transform_batch` + edge cache：full node/region/edge/RBF 1000 步 801s→101s，r2 不变；`node-normalize=off` 5000 步 late 1592.8（normalize on 为 1049.6） |

### readout 架构收敛（2026-12-11）

- `System.value` 统一为 `ReadoutBank`：`value_head` / `risk_head` 是同一特征空间上的 sibling heads，`LocalForestValue` 只作为慢速 field 实现。
- fast value head 通过 `ReadoutBank.enable_fast(...)` 内置，承担 per-step TD 残差、trust-region cap 和可选 gate；`OnlineResidualValue` 仅保留为旧调用兼容，不再出现在 factory 路径。
- `feature_readout="node"` 时，慢/快头共用 `NodeFeatureMap` 特征；factory 负责构造 head 和 transform，probe 不再外挂 wrapper。
- 性能：batch transform + edge cache 后 full feature 1000 步约 101s；Flappy 5000 步 node/region raw late 1592.8、min 1403.2，normalize on 为 1049.6 / 312.0。
- 验证：全量 `1243 tests OK`（1 skipped）；state / node fast smoke r2 90.0 / 125.4 与折叠前一致；旧 pickle 字段自动补齐。
- **内置输入节点（Phase C 第一刀）**：`NodeBank.input_nodes` 固定为 `pain(world)`、`value(internal)`、`risk(internal)`；值写入 `State.node_values`，planner 通过 `ReadoutBank.decision_batch()` 直接消费 risk/value 节点，plan 的 root 输入进入 `components`，chosen state 自动回填节点值。
- 输入节点 smoke：state 路径 r2 `89.6`（与改造前一致）、node+fast 路径 r2 `125.4`（与改造前一致）；旧 pickle/NodeBank summary 均已覆盖。
- **输入节点接入图与生长**：`EdgeBank` 为 pain/value/risk 记录显著变化时的 self action/transition 边，并在 pain/risk 高时与变化的/observed 节点记录 association；`NodeRegions` 维护每个输入节点的 count/mean/std/terminal_hits，并用 `max(pain, risk)` 作为 birth pressure 参与 region 生长判断。
- 为避免 replay 重新预测，`collect_round` 把 `input_values` / `next_input_values` 存入 `Transition.info`，`encode_transitions` 直接恢复；legacy transition 缺失时回退到读出头补算。
- **Phase A 静态特征提取剥离**：新增 `StaticStateFeatures`，把 drift/clock 选择、abs 和 quadratic 展开从 forest 内部移到独立模块；factory 创建一个 extractor，由 forest 与 `ReadoutBank` 共享。`build_search_system` 默认不再启用 forest 内部 boundary/doom 规则，规则学习保留为显式 opt-in。
- Phase A 验证：`172` 条相关测试通过；Flappy 1000 步 state smoke r2 `89.6`，耗时 28s。
- **Phase B 读出所有权与目标/打分剥离（本次提交）**：
  - 新增 `core/arch/targets.py`（`TargetBuilder` / `TransitionTargets`），将按 episode 构造 `returns / precursor / discounted / doom / ignore / has_next` 从 `LocalForestValue` 剥离；`ReadoutBank.fit()` 统一完成 `feature_extractor.fit` 与 `target_builder.build`，`LocalForestValue` 只做回归拟合。
  - 新增 `core/arch/score_policy.py`（`ScorePolicy`），将 `risk_stat`、`value_aggregation`、`stage_bonus` 与 `curiosity` 打分策略从 `SequenceSearchPlanner.plan()` 拆出（均对旧 pickle 自动回填兼容）。
  - 验证：全量测试 `python -m unittest discover -s tests -t .` → **`1246 tests OK`**（`160.43s`）。
- **Phase C 剩余特征/读出迁移完成（本次提交）**：
  - `StaticStateFeatures.interaction_design` 接管线性/二次交互特征展开，`LocalForestValue._risk_design` 统一委托给共享特征层，并新增 `LocalForestValue.predict_ensemble_std` 暴露跨快照集成不确定性。
  - `NodeFeatureMap` 新增 `include_input_edges: bool = False`（默认 opt-in，兼容旧维度），支持将 `NodeBank.input_nodes`（`pain` / `value` / `risk`）的边统计并入节点特征，`build_search_system` 透传 `node_include_input_edges`。
- **链式多跳搜索与双向虚拟节点 DAG 迁移（2026-12-12）**：
  - `SequenceSearchPlanner` 新增 `hop_steps: int = 0`（默认 `0` 保持单步逐层剪枝向后兼容；`hop_steps > 1` 时在每个 hop 内部全量展开，仅在 hop 边界按 `beam_width` 剪枝），`build_search_system` 透传 `hop_steps`。
  - 新增 `core/arch/virtual_nodes.py`（`VirtualNode`、`BidirectionalVirtualNodeDAG`）并在 `core/arch/__init__.py` 导出，支持前向 `Post(x)` / 后向 `Pre(y)` 转换像概念节点、包含边、交集/差集派生、2-step 双模拟分裂细化以及双向桥接 `Post(start) ∩ Pre(goal)`。
  - 验证：新增 4 条单元测试（`tests/test_arch_chained_and_virtual_nodes.py`），全量 `1259 tests OK`（`163.24s`）；Flappy 2 轮快速检查 `hop_steps=0/2` 均正常完成。
- **稀疏期转移特征保留与双向虚拟节点闭环桥接（2026-12-12）**：
  - `StaticStateFeatures` 新增 `min_next_corr: float = 0.0`（`build_search_system` 透传 `node_min_next_corr`），在保留核心列外，额外保护对下一状态转移残差 `next_core - core` 有解释力的派生/电路列不被稀疏无回报期裁剪。
  - 新增 `VirtualBridgeAdvisor`（`core/arch/virtual_nodes.py`）并在 `System.fit`、`SequenceSearchPlanner` 与 `build_search_system` 接入（默认 `virtual_bridge=False, virtual_bridge_weight=0.0` 向后兼容），通过 `Post(start) ∩ Pre(goal)` 与 `Pre(goal)` 为单步推演提供长程时序桥接打分。
  - 验证：全量 **`1262 tests OK`**（`164.80s`）；2 种子 A/B 评测显示 CartPole `kept_cols` 4→59（`s0/s1`: 500.0/414.2 vs 374.8/500.0）、MountainCar `vb_nodes` 达 92–101（`s0/s1`: `succ=0.50/0.10` vs `0.40/0.10`），默认关闭以保持基线稳定。
  - `ReadoutBank` 新增对称 `fast_risk` 在线残差头（`enable_fast_risk`、`observe_transition` TD 更新、bounded residual、`reset_head`、`stats` 与旧 pickle 自动回填）以及 `risk_ensemble_uncertainty_weight`（联合 `predict_ensemble_std` 注入 risk 不确定性），并在 `build_search_system` 暴露对应参数。
  - 验证：针对性测试 `32` 条（`test_static_features` / `test_input_nodes` / `test_readout`）全部通过；全量测试 `python -m unittest discover -s tests -t .` → **`1249 tests OK`**（`194.69s`）。
- **Phase D 节点图电路、统一筛选与全栈 GPU 默认化（`4916bf9`..`b96d327`）**：
  - 新增 `core/arch/node_circuit.py`（`NodeCircuitField`）：把旧版 RC 积分-差分电路作为节点图派生节点挂在 `NodeBank.circuit_field` 上，保留 `State` / `RidgeWorldModel` 为纯粹 `obs` 维度；每步记录 `State.info["circuit"]` 与 `Transition.info["circuit_values" / "next_circuit_values"]` 对齐历史回放，并通过 `StaticStateFeatures(core_cols=..., min_extra_corr=0.10)` 与 `ReadoutBank._mask_fast_features` 做正交增量准入筛选。
  - 接入 `OpenCLAccelerator`（`gfx1201` 共享进程单例，`gpu_min_batch=1024`）加速 `NodeCircuitField`、`LocalForestValue`（新增 `forest_traverse_kernel`）与 `RidgeWorldModel`（`launch_sgemm`），并已在 `build_search_system` 切换为默认栈（`feature_readout="node"` + 边 + 输入边 + 电路 + GPU + 筛选）。
  - 接入每步预测误差驱动的 `adapt_rc(lr=0.005)` 慢速巩固、训练期 `InputNovelty(auto_scale=True)` + `curiosity_decay=0.65` 退火探索（评测期 `evaluate()` 自动归零）。
  - 实测（5000 步 3 种子连续流，当前默认栈 `b96d327` / `f34bb40`）：`pendulum = 400.0`、`pendulum_lag2 = 400.0`、`cartpole = 491.9`、`cartpole_lag2 = 433.1`、`flappy = 1818.0`（`s0/s2` 全满 `2000.0`，`s1` 末轮 `2000.0`）；`mountaincar_lag0`（`goals=0`, `max_pos=-0.014`）与 `cue_match_visible`（`5.78`）仍受限于冷启动零正样本及线性世界模型双线性匹配。
  - 验证：全量单元测试 `python -m unittest discover -s tests -t .` → **`1255 tests OK`**（`176.72s`）。
- 下一步：接回 `virtual_node_dag` / `graph_memory` 共现联想与 `chained_search`（攻克 `MountainCar` / `CueMatch` 等长程稀疏/非线性任务），并推进 `PredictionFailureMemory` 正式接入与 `25,000` 步长程验证。

### 本轮待继续

- [ ] **长程验证**：Flappy 连续流 25,000 步（50 fits），r10–r50，确认 s2 的 cap 能否继续上升。
- [ ] **多任务连续流**：4 tasks × 3 seeds × 5000 步，continuous on/off，检查 CartPole s2 异常与 lag2 回退。
- [ ] **online 头消融**：scale 0.25/0.5/1.0、lr 1e-3/3e-3；必要时接 risk 头或只用于 proposal/judgment。
- [ ] **prediction failure memory 正式接入**：per-head 分层配额、replay 顺序、旧 pickle 兼容；不再用简单 top-score 截断。
- [ ] **association 落地**：active set/region/stage 共现、Jaccard/PMI、`associate/propose/judge`、只读审计后再接 planner。
- [ ] **条件门控**：只在 forest 不稳定/低置信区域启用规则修正；避免全局 boost 损伤健康 seed。
- [ ] **评测并行化**：checkpoint 级 ProcessPool + 训练/评测流水线，避免 6 个 run 只占约 6 核。
- [ ] **提交整理**：`online_value`、`online_stream`、memory/association 设计、测试与结果按 `HX370:` 前缀提交。

---

## 当前状态速览

| 任务 | 当前默认（mc+blend, r4） | 最优已知配方 | 状态 |
|---|---:|---:|---|
| CartPole | 456.3 | **496.0**（td+bootstrap+adaptive） | ✅ 稳定 |
| Flappy | 1550.4 | **2000×4**（td+bootstrap, r8） | ✅ 稳定 |
| Pendulum | **400/400/400** | 400（td+bootstrap 回归 299） | ⚠️ adaptive 配方回归 |
| DelayedCartPole lag2 | 394.6 | **476.7**（td+bootstrap+adaptive） | ✅ 稳定 |

**默认栈**：`value_target=mc + blend .25 + alternate cold start + gated risk .8 + 固定 r4`；全量测试 **`1243 tests OK`**（2026-12-11，1 skipped，正确命令 `discover -s tests -t .`）。

---

## 进行中

1. [x] **训练期探索机制验证**（完成，opt-in 保留）
   - 四任务（默认栈 + 探索）：CartPole `426.8`（-29.5）、Flappy `1575.5`（+25.1）、Pendulum `400×3`（0）、**lag2 `497.5`（+102.9）**；
   - 2×2 消融归因：**curiosity 管覆盖型（Flappy +101 / lag2 +105），noise 管决策型（CartPole +25）**，互相伤害对方地盘；
   - 叠加验证：CartPole `adaptive terminal + noise .3` → **500.0**（新最优，全满零疼痛）；Flappy/lag2 上 curiosity 叠到 adaptive 配方反噬（1372.8 / 458.5）；
   - **最终逐任务最优表**（见 `docs/current-status-and-config.md` 7.1e）：
     - CartPole: `td+boot+terminal+adaptive + noise .3` = **500.0**
     - Flappy: `td+boot+terminal+adaptive` = **1898.8**
     - Pendulum: `td+boot+blend .25+adaptive` = **400/400/400**
     - lag2: `mc+blend .25+固定 r4 + curiosity .5` = **500.0**

2. [x] **公平收敛协议验证**（完成）
   - 基线（4 任务 × 3 seeds，30 轮上限）：**全部收敛**（r10–16）——CartPole 500×3 / Flappy 2000/1806/2000 / Pendulum 400×3 / lag2 500×3；
   - 机制变体：**mc 在 Flappy seed0 30 轮不收敛**（osc .37，1561）；**sum 在 lag2 收敛到坏解 118–171**；td 全任务稳定收敛；
   - **重审**：Flappy 的 blend 崩溃（900）与 Pendulum 的 terminal 回归（299）均为**截断/崩溃检查点伪影**（r12 恰在崩溃中段）；
   - **通用候选 `td + blend + 收敛协议`**：CartPole 500 / Flappy 2000 / Pendulum 400 / lag2 500——四任务全部收敛验证通过；旧默认（mc+blend r4）456.3/1550.4/400/394.6；
   - **50 轮单 seed 震荡审计**：Pendulum 平台 98%、CartPole 83%、lag2 76%（短暂跌落均恢复）、**Flappy 61%（震荡度 0.29，长段跌落）**；
   - **新失效模式**：收敛到塌陷平台（Flappy seed2 81/82/82 被误判收敛）→ `convergence_min_ratio=0.9` 质量护栏 + 建议取验证最好轮次检查点；
   - 剩余：核心默认栈切换决策（待 50 轮数据复核后）。

3. [x] **机制地图应用与 `StateTaxonomy` 方向二落地**（已提交 `c120dd7`）
   - `TaxonomyWorldModel` 增加 `history_dim` / `select_history` 与 `robust_mad` 动作保真，`StateTaxonomy.diagnostics()` 增加 `served_precision`；
   - 极性切换闭环探针（`probes/architecture_state_taxonomy_switching_closed_loop.py`）：`switching` 基线均值 `78.5` → `Taxonomy` **`300.0`**，延迟任务 `cartpole_lag2` 持平并自动选出 `hist=4`。

4. [x] **Flappy 震荡根因定位与独立分裂生长价值规则 `value_model="rules"`**（`seed=0` 验证通过，多 seed 进行中）
   - 反事实组件互换定位：`r=13 (2000.0)` → `r=14 (658.7)` 100% 源自 `val_packed` 在 `|dy|>=0.15` 塌平并高估（`world` 与 `BoundaryRuleSet` 完全一致）；
   - 在 `core/arch/value_rules.py` 实现 `ValueRuleSet` / `EnsembleValueRuleSet`（独立条件规则 + 从高残差父规则分裂生长微调 + 慢速巩固 `cand_credit=0.20` + 候选观察窗保护），接入 `LocalForestValue(value_model="rules")`；
   - Flappy（`seed=0`, `r=10..20`）：基线均值 `1624.5`（`r=14..16` 跌至 `658.7/658.7/552.0`）→ `value_model="rules"` **`11/11 × 2000.0`**（均值 **`2000.0`**），`173/173` 核心单测通过。

---

## 待认领

4. [ ] **held-out 配置选择器**（长期方向）
   - 每任务用少量验证 rollout 在 `value_target(mc/td) × value_td_truncated(bootstrap/mc) × value_aggregation(sum/terminal/blend) × cold_start(first/random/alternate) × adaptive(on/off)` 中自动选择；
   - 不读任务名、不加手工特征；这是"固定默认 vs 任务适应"矛盾的最终解法；
   - 验收：四任务在自动选择的配置下均不低于各自已知峰值。

5. [ ] **adaptive 默认切换决策**（**两次验证均失败，保持按任务 opt-in**）
   - Pendulum 根因已定位：`terminal` 在扁平值场上丢失动作区分度；`blend` 修 Pendulum；
   - 但 blend 三任务验证失败：CartPole 478.1（<496）、Flappy **900.3**（<1550）、DelayedCartPole **341.7**（<394.6）；
   - 聚合机制矩阵（诊断收口）：Flappy 两端点都好、混合崩（破坏性干涉）；lag2 单调（mean 有毒）；Pendulum terminal 无信息量——**三任务失败模式不同构，固定聚合不可能全优**；
   - 下一步：实现 dispersion-gated `value_aggregation="auto"`（per-frame 按候选离散度在 terminal/mean 间二选一，永不混合，无阈值变体优先），四任务验证后决定是否设为默认。

6. [ ] **`value_td_truncated` 默认值复核**（依赖 #1）
   - 若诊断表明自环 bootstrap 是 Pendulum 回归根因，考虑把默认改为 `mc` 并重验四任务；
   - 注意：`bootstrap` 是 Flappy r8 全 cap 的必要条件（mc 只有 1481）；切换需谨慎。

7. [ ] **residual value model 的支持度门控**
   - `value_model="residual"` 在 Flappy r12 提升到 1597.3，但在 DelayedCartPole 因 44 维二次特征外推发散（394/500/284）；
   - 需要按特征维度/support 自动门控或降维。

---

## 已关闭 / 已验证（本轮）

- value 聚合 bug（sum → terminal/blend，CartPole 303→456/485/496）— `2d57af8`
- risk 根因（rules 替换 forest、ridge intercept、cold start 固定偏向、early break 泄漏）— `e9aa522`
- eval 副作用（stage `read_only`、boundary rule `uses` read_only）— `899dda6` / `592c5da`
- boundary rule credit 衰减/派生精化（Flappy 高轮次坍塌修复）— 远端 `ddda8dc`
- adaptive 轮次停止判据（Bellman 残差 + patience + max_rounds）— `9410dc7`
- 跨任务回归验证（四任务无回归）— `e737afe`
- 远端 5 项修复已拉取（boundary credit、TD value、residual、td_risk 截断、taxonomy/cold-start）
- `StateTaxonomy` 方向二（延迟历史维自动选择 + `served_precision` + 极性切换闭环探针）— `c120dd7`
- `value_model="rules"` 独立分裂生长与慢速巩固价值规则接入与单测（Flappy `seed=0` `r10..20` 全满 `2000.0`）— 本次提交

---

## 搁置 / 低优先级

- taxonomy precision 统计 oracle edges / selection 复用 validation / parent 目标不一致（`docs/logic-bug-audit.md` E-3/E-6/E-7）
- history context serve 时 zero-pad（E-8）
- `replay_size<=0` 语义（B-7）、region learning 空转（B-11）
- risk 项折扣仍用 planner gamma 而非 `pain_gamma`（A-9 部分）
- `augment_quadratic` 同时改 value/risk forest（P1-6）
