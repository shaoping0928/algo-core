# TODO 归档：连续控制架构进展（2026-12-07 收口快照及更早）

> 本文件是 2026-12-09 整理时从 TODO.md 迁出的 2026-12-08 之前的架构实验记录。

---

## 三、连续控制与长程阶段架构进展（2026-12-07 收口快照）

### 3.1 当前干净基线（`9c24429`，严格任务无关统一默认配置）
- **核心修复与机制**（`e75cd79` → `9c24429`）：
  - [boundary_rules.py](core/arch/boundary_rules.py) & [forest_field.py](core/arch/forest_field.py)：`BoundaryRuleSet`（反例证伪 + `margin_fraction=0.12`），分离 `_boundary_rules` 与 `_doom_rules`；
  - [sequence_planner.py](core/arch/sequence_planner.py)：`fine_steps` 按 `hist_dim` 自适应单步分支 + `step_stride` 宏步延长，`regime_*` 结构尺度自适应缩放与 `cand_max_pain >= 0.99` 危险清零；
  - [stage_bridge.py](core/arch/stage_bridge.py)：多步阶段图束搜索 + 并行连续耦合稳态视角（`regime_enter` / `regime_exit`），**基础关键特征优先**于 `Z_lead`，`jump_` 模式宏边限定 `_obs_dim`，跨延迟 `lag=0..5` 动作可行性否决；
  - [world.py](core/arch/world.py)：`connect_world` 默认 `action_space=None` 时自动读取 `world.action_space`（修复 Pendulum 丢失右向力矩 `action=2` 的 bug）。
- **已验证表现**：
  - 单元测试：`test_arch*.py`（`96/96`）+ `tests.test_search_stack`（`14/14`）全部通过；
  - **CartPole**（`lag=0, cap=500, h=8`）：**`mean=500.0, med=500.0, 10/10 cap`**；
  - **Pendulum**（`lag=0, cap=400, h=8`）：**`mean=400.0, med=400.0, 10/10 cap`**；
  - **Flappy**（`lag=3, cap=5000, h=8`）：**`mean=4358.5, med=5000.0, 16/20 cap`**（`ceil=0, gnd=0, pipe=4`）。

### 3.2 待接线重构事项（已论证暂不接线，避免引入回归）
1. **预期差异触发的深搜复盘与跨层状态转移反馈（`System 1 / System 2` 闭环）**：
   - **触发条件**：不以单一 `pain > 0.5` 触发，而是在按特征加权后的**预测状态/风险/阶段结果与实际展开的偏差超出预测置信度**时触发高精度深搜（`step_stride=1`、深视野）；
   - **归因边界**：
     - 高层阶段目标未满足（例如未对齐管口）时，不追究高层阶段转移预测责任，转由帧级反馈定位底层搜索/世界模型误差；
     - 高层目标已满足却仍出现预期外失败时，才反馈修正高层阶段特征提炼与转移图；
   - **已验证需避开的坑**：不可拿线性 `RidgeWorldModel` 16 步外推的 `all_doomed` 直接覆写 `_doom_rules` 正样本（会误标安全区导致 `Flappy gnd` 上升与 `CartPole` 下降）；不可用单步状态与终局对比误罚稳态特征。
2. **旧模块机制整合（需完整闭环后再接线）**：
   - [feature_gate.py](core/arch/feature_gate.py)（快/慢双速效用衰减）：接入时需隔离 `Z_lead` 线性外推维，防止线性增益再次压过基础关键特征；
   - [stage_horizon.py](core/arch/stage_horizon.py)（`OpenDemand` + `WiringBelief` 负反馈撤回）：需结合动作可控性/因果杠杆，不能只看 `appeared` 相关性（否则无法撤回 `Flappy factor_id=2` `pipe_x`）；
   - [predictive_option_quotient.py](core/legacy/predictive_option_quotient.py)（阶段内等价动作轨迹聚类）：需先做等价类合并再扩展 `step_stride`，不可直接把 `stride=2` 扩成全排列 4 分支稀释 `beam_width=64`；
   - [multiview_transitions.py](core/legacy/multiview_transitions.py)（`history[lag]` 延迟对齐与 `UNKNOWN` 不视为安全）。
3. **跨任务剩余缺口**：
   - **Flappy 剩余 `4/20` 撞管**：解决出上一根高管后高惯性 `vy=+0.32` 冲向下一根低管的提前收束，以及 `r=9` `jump_2` 仍选到自指 `factor_id=2`（`pipe_x`）的问题；
   - **延迟基准补全**：补测 `CartPole` 与 `Pendulum` 在 `lag=2/3` 下的表现。

### 3.3 StageBridge 反馈污染修复与阶段层负结果（2026-12-07）

- **修复**（`core/arch/stage_bridge.py`）：
  - 命名阶段只有在实际命中 `demand.stage_signal` 时才记到达；其他 admitted cut 按 censored 处理，不再产生假阳性阶段信用；
  - regime 阶段值改用 `max(0.1, bonus_scale × mean_ret)`，不再使用 `max(20, 2 × mean_ret)` 硬下限；
  - 新增 `_seed_stage`，refit 不覆盖已经通过 `settle` 获得 support 的阶段值。
- **测试**：新增错误 cut 负对照、refit 保留测试、regime 阶段值尺度断言；`tests.test_architecture + tests.test_search_stack` 112/112，反馈/阶段相关 93/93。
- **Flappy 对照**（lag=3，2000 帧训练）：
  - 20 worlds / cap=5000，stage off：`mean=4719.2`、`median=5000`、`18/20 capped`、2 次死亡；
  - 20 worlds / cap=2000（当时脚本未覆盖 `probes.architecture_flappy_compare.CAP`）：stage on 修复前 `mean=288.1`；修复后 `mean=264.1`、`0/20 capped`、`settlements=1`；
  - 5 seeds / cap=2000，stage off：`2000/2000`；stage on 修复后：`mean=136.4`、`0/5 capped`；stage on 且 `bonus weight=0`：`2000/2000`。
- **结论**：修复消除了假阳性信用和尺度污染，但 stage-on 仍然失败；`bonus=0` 完全恢复，说明 StageBridge 的记录路径本身无害，问题是阶段 demand 选到的因子（当前为 `regime_exit`）与 Flappy 的存活杠杆不一致，且 20 局仅结算 1 次，阶段价值几乎还是先验。默认 `stage_search=False` 不变；下一步先做“已结算 support/confidence 门控”和“因子动作可控性/因果杠杆门控”，再评估阶段身份稳定化。

### 3.4 StageBridge support/可控性门控试验（2026-12-07）

- **门控**（`core/arch/stage_bridge.py`）：
  - `stage_bonus` 只有 demand 置信度 ≥ `min_stage_confidence`（默认 0.5）、对应因子已获得 `support ≥ 2` 且 `credit > 0` 时才生效；
  - regime demand 的因子必须通过动作可行性检查（`_regime_factor_allowed`，把扩展列映射回基础列后检查 `excluded`）；
  - `best_fid is None` 时同时清空 `_default_demand`，避免上一轮 regime demand 被 `begin_episode` 复活。
- **Flappy 5 seeds / cap=2000**：
  - support 门控后：`2000/2000`、5/5 capped；`bonus_calls=80000`、`bonus_nonzero_calls=0`；唯一结算因子 `support=1 credit=-0.25`，未达门控；
  - 再加可控性门控后：仍 `2000/2000`、5/5 capped；demand factor 从 8 变为 7，但最终 `WiringBelief` 仍只有旧 factor 8 的 `support=1 credit=-0.25`，当前 demand factor 7 没有结算，所以 bonus 仍为 0。
- **结论**：两个门控成功阻止了未验证阶段先验污染搜索（stage-on 已等价于 stage-off），但阶段层在 Flappy 上仍是静默的；demand factor 在 refit 后变化、旧因子信用保留而新因子没有对应结算，说明**阶段/因子身份连续性**和**结算与 demand 的绑定**是下一处缺口。默认 `stage_search=False` 不变。

#### 3.4.1 真实 cap=5000 与身份试验（2026-12-07）

- **修正 eval 污染**：`results/flappy_20w_cap5000_stage.py` 之前没有把 `probes.architecture_flappy_compare.CAP` 改成 5000，实际只跑 2000 帧；修正后重新得到真实结果。
- **真实 20 worlds / cap=5000，gated stage-on**：`mean=4719.2`、`median=5000`、`18/20 capped`、2 次死亡；`bonus_calls=755072`、`bonus_nonzero_calls=0`。frames 与 stage-off 完全相同（seed 213=3592、seed 215=792），证明门控后 stage 层完全静默且无副作用。
- **20 worlds / cap=2000**：stage-off 与 gated stage-on 都是 `mean=1939.6`、`median=2000`、one 792 death（seed 215），逐帧一致。
- **pass-only 5 seeds / cap=2000**：`2000/2000`、5/5 capped；`settlements=6`，出现正 credit 因子 `stage 29 / factor 1, support=3, credit=+0.75`；但最终 demand 是 `stage 30 / factor 9`，没有对应结算，`bonus_nonzero_calls=0/80000`。
- **demand persistence 5 seeds / cap=2000**：
  - 默认 regime 路径：`2000/2000`、`bonus=0`，没有 validated demand；
  - no-regime 路径：`mean=200.0`、`0/5 capped`，`validated stage=regime_enter / factor=1`，`bonus_nonzero_calls=5863/8000`、`bonus_sum≈134550`；
  - no-regime + `stage_bonus_weight=0.001`：frames 与 0.05 完全相同（`200, 0/5`），说明**不是简单幅度问题**；当 pain/value 预测接近零时，stage term 是唯一非零排序信号，缩小权重仍会改变平局。
- **eval 重置修复**：`System._begin_stage_demand` 现在会调用 `stage_bridge.begin_episode()`，`collect_round` 不再单独重复调用；此前 `evaluate`/probe 的 `play` 不会重置 stage demand，属于评估污染。
- **新增实验开关**：`StageBridge.use_regime`（默认 True）和 `persist_validated_demand`（默认 False），默认行为不变。
- **结论**：support/confidence + 可控性门控可以让 stage 层安全地保持静默，但“已验证因子 + 正 credit”仍可能在 Flappy 上把搜索带离存活路径；下一步应把 stage bonus 限制为局部平局时的 tie-break（或要求更强的动作因果/因果杠杆），而不是继续调 bonus 权重。默认 `stage_search=False` 不变。

#### 3.4.2 StageBridge 动作接口边界：tie-break 与 veto（2026-12-07）

- **实现**（`core/arch/sequence_planner.py`，均 opt-in、默认关闭）：
  - `stage_tie_break` + `stage_tie_margin`：局部收益差在 `(0, margin]` 内才允许 stage 打破平局；局部分数完全相等时忽略 stage；
  - `stage_veto`：不添加正 bonus，只在有候选满足已验证因子时把最终选择限制在这些候选内；
  - `build_search_system` 透传这些开关；新增 `_tie_break_choice` / `_veto_choice` 单测。
- **Flappy 5 seeds / cap=2000，no-regime + persistence，validated `stage 29 / factor 1`**：
  - tie-break margin `0.2`：`mean=200`、`0/5 capped`；
  - tie-break margin `0.01`：`mean=200`、`0/5 capped`；
  - tie-break margin `0.0`（stage 完全不参与）：`2000/2000`、5/5 capped；
  - veto：`mean=72.6`、`0/5 capped`，全部约 72 帧死亡。
- **结论**：在 signed/validated 因子 `stage 29 / factor 1`（support 4–6、credit +0.75~+1.5）上，加性 bonus、近邻 tie-break、硬 veto 三种动作接口都失败；只有让 stage 完全不影响动作才恢复到 2000。说明瓶颈不是接口形式，而是当前因子没有可用的动作因果杠杆。默认 `stage_search=False` 不变；下一步应停止调 bonus/tie-break/veto，转向因子动作因果筛选，或把 stage 限定为诊断/状态抽象而非动作打分。

#### 3.4.3 Stage 功能审计（2026-12-07）

新增 `probes/architecture_stage_audit.py` 与 [stage-function-audit.md](docs/stage-function-audit.md)，对 `off/gated/active/tiebreak/veto` 五模式统计数量、质量、采纳和准确率。核心结果：

| 模式 | mean frames | capped | validated factors | settlements | unwired | 到达精度 | value MAE | 动作改变率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 2000 | 5/5 | — | — | — | — | — | 0% |
| gated | 2000 | 5/5 | 0 | 1 | 80 | 0.00 | 1.0 | 0% |
| active | 200 | 0/5 | 1 | 7 | 87 | 0.429 | 1.0 | 3.30% |
| tiebreak | 200 | 0/5 | 1 | 5 | 91 | 0.600 | 1.0 | 3.86% |
| veto | 72.6 | 0/5 | 1 | 9 | 77 | 0.778 | 1.0 | 0.88% |

结论：stage 结构只有 4 个 admitted 信号、3 条 edge、1 个 validated factor；大部分阶段机会 `unwired`（77–91 次），value 只有个位数更新且 MAE=1.0；采纳率不高（动作改变 0.88–3.86%）但影响极大。当前定位应为“实验性阶段状态/信用层 + 诊断”，默认保持 `stage_search=False`。

#### 3.4.4 Stage 因子学习算法审计（2026-12-07）

新增 `probes/architecture_factor_causal_audit.py` 与 [learning-algorithm-audit.md](docs/learning-algorithm-audit.md)，在 `stage_bonus_weight=0`（不影响动作）下逐轮输出学习过程：

- 每轮 demand factor：`5 → 10 → 2 → 9`，持续切换；唯一正 credit 因子 `factor 1`（support 3, credit +0.75）从未被选为 demand；
- `unwired`：`0 → 21 → 61 → 74`，settlements 最终只有 7；
- base channel 的 `survival_lift` 与 `action_gap` 相关系数 `-0.643`；factor 1 的 action gap 0.907 但 survival lift -0.149，factor 5 的 lift +0.053、gap 0.260；最终 selected factor 9 的 lift +0.017、gap 0.227、shuffled gap 0.174，动作效应与负对照接近；
- 简单的 `lift × action_gap` 联合代理每轮第一名：`5 → 6 → 无正 lift 候选 → 5`，比 lift-only 更集中但仍不稳定；精确 passage-lift 仍需从 `fit` 内部导出；
- 结论：当前因子选择目标只看 passage lift，credit/动作效应不参与下一轮选择，且 demand 身份不稳定；下一步应先做“联合分数 + 留出验证 + 持久化”，而不是继续调动作接口。默认 `stage_search=False` 不变。
- **固定因子对照**（同一训练结果、eval 关闭在线 settle、stage value=2.0）：none `2000/5`；joint factor 5 `1725.6/4/5`（一局 628）；action factor 1 `110.8/0/5`；learner factor 9 `2000/5` 但 bonus 非零率仅 1.2%、动作改变 0，属于静默而非有效。adoption：joint bonus 75.8%、动作改变 7.13%；action 78.7%、6.86%。
- **factor 5 强度扫描**：stage value `2.0/1.0/0.5/0.25` 都是 `1725.6/4/5`（0.25 为 1726.4，seed 203=632），动作改变率 6.4%–7.1%。说明不是幅度问题；只要 factor 5 正影响动作，同一批决策仍被改写。joint 因子选择方向正确但还不足以保证安全，下一步需要 decision-aware/counterfactual 因子准入，或把 stage 限定为诊断/状态抽象。

#### 3.4.5 高层状态转移学习初探（2026-12-07）

新增 `probes/architecture_highlevel_transition.py` 与 [highlevel-transition-audit.md](docs/highlevel-transition-audit.md)。按“高层是低层特征的凝练、无低层 context”的设计，用阶段段均值作为高层状态，ridge 学习 `T_h(s_h,a_h) -> s_h'`，按 episode 留出评估：

- 数据：12000 帧 behavior 数据，151 episodes，288 transitions，train/test `196/92`；
- full 6 维：`nmse=0.2272`，no-action `0.2853`，shuffled target `0.9531`；
- 3 维 `[3,4,5]`：full nmse `0.331`，leakage `0.321`；
- 4 维 `[1,3,4,5]`：full nmse `0.263`，leakage `0.266`；
- 5 维 `[0,1,3,4,5]`：full nmse **0.2272**，leakage `0.046`，与 full 6 维打平；
- 结论：高层转移可学且 action 有增益，但当前段均值特征只能从 6 维压到 5 维，4 维就明显损失；可压缩结构不足。下一步应加入 std/delta/跨维关系等低层特征，目标是 2–3 维且 leakage 低、full nmse 接近 full；在此之前不接默认栈。

#### 3.4.6 通用特征库与前向选择（2026-12-07）

新增 `probes/architecture_highlevel_feature_selection.py`：对每个 segment 构造 39 个 universal 特征（mean/std/delta/range/跨维均值差），在 val episodes 上贪心前向选择，test 最终评估，维数不预设。

- 结果：action-only test nmse `0.873`；shuffled target `1.0001`；full 39 维库 `0.1479`；
- 前缀 test nmse：1 `0.675`、2 `0.453`、3 `0.371`、4 `0.306`、5 `0.225`、6 `0.196`、7 `0.182`、8 `0.159`、9 `0.151`、10 `0.1482`、11 `0.1483`；
- 10 维基本饱和，说明相关特征约在 8–10 维，不是固定 3–5 维；
- 选出的特征混合 mean/diff/range/delta/std；omitted `range_5/std_5` 仍有约 `0.269` residual correlation；
- 结论：高层转移误差已降到 `0.148`（mean-only 为 `0.227`），但低层特征压缩/leakage 仍是瓶颈；下一步分视角/target 选择特征并降低 leakage，再谈 value/planner。
- **Per-view 选择**（`probes/architecture_highlevel_views.py`）：每个低层 target 维单独选 universal 特征。维数 `6–9`，不同视角选出的特征明显不同；view0/2/3/4/5 test nmse `0.044–0.099`，view1 为 `0.501`（当前特征库不足）；view2 与 view4 完全重复；residual leakage 仍为 `0.227–0.334`。结论：按视角选特征可行且维数自然变化，但需要增加时序/lag/跨段/非线性特征，优先解决 view1 和 leakage。
- **时序特征 per-view**（`probes/architecture_highlevel_temporal_views.py`）：69 维 universal bank（slope/mean_abs/diff_std/mean_diff/diff_range 等）。view0/3/5 分别改善到 `0.0865/0.0779/0.0380`，view1 从 `0.501` 降到 `0.4278` 但仍最难且需要 17 维；维数 `7–17`，由视角决定；leakage 仍为 `0.21–0.34`，没有随时序特征明显下降。结论：时序特征有增益，但 view1 更像需要隐藏状态/非线性 dynamics，而不是更多段统计。
- **完整 held-out 评估**（`probes/architecture_highlevel_transition_eval.py`）：统一 test 口径后，action-only `0.51–1.16`；one-step `0.038–0.428`；两步 rollout `0.296–0.575`；用 val 残差估计 sigma 后 zstd `0.99–1.06`，90% coverage `0.85–0.92`（view5 0.85、view3 0.89）；独立 return-to-go value head 的 nmse `0.644–0.674`，均值基线 `0.842`。结论：one-step 转移可学，但 rollout 明显累积误差，value 只比均值基线略好；转移、rollout、value 必须分别学习/评估，不能用一个 success/value 代理替代。下一步加 multi-step loss、独立 value 目标，并继续暂停 planner 接线。
- **共享状态基 vs per-view**（`probes/architecture_highlevel_shared_basis.py`）：选一个所有视角共用的 13 维 universal 特征基，shared 全体 one-step `0.1312`（full 69 维 `0.1247`）；每个 view shared vs per-view 差距只有 `0.003–0.025`，但 shared rollout2 `0.3902` 多数优于 per-view，shared value `0.6339` 也略好于 per-view `0.644–0.674`。结论：共享 13 维高层状态可行，不需要每个视角各自一套；剩余瓶颈是 view1（shared `0.4533`）、派生特征闭合性和偏弱的 value。
- **闭合状态基**（`probes/architecture_highlevel_closed_basis.py`）：用 `one-step + 0.5×reconstruction` 选闭合基，closed 21 维 one-step `0.1273`、reconstruction `0.0026`，优于 shared 13 维的 `0.1327/0.0288`；但 closed rollout2 `0.3939`、value `0.6581` 没有优于 shared（`0.3859/0.6339`），full 69 维也是 one-step/reconstruction 最好但 rollout/value 不更好。结论：闭合性不是 rollout/value 的主要瓶颈；共享 13 维仍最平衡。下一步应做 multi-step loss、view1 隐藏状态和独立 value 目标，而不是继续加压重建。
- **机制实现诊断**（`architecture_highlevel_stage_diagnostics.py` / `history_diagnostics.py` / `nonlinear_diagnostics.py` / `view_noise.py`）：stage one-hot 把 nmse `0.1316→0.1244`，per-stage `0.1220`，但 duration 无帮助、一段 history 变差（`0.1344`）、quadratic 过拟合（test `0.1402`）。真正关键：view1 的 autocorr `-0.19`、persistence nmse `9.78`，其他 view autocorr `0.75–0.93`、persistence `0.48–1.17`。说明当前把所有 view 都当“段均值慢状态”是错的；高层特征准入缺少时间稳定性判据。view1 应排除或用 phase/oscillator/更高时间分辨率单独建模，而不是继续加 history/stage/duration/非线性。
- **Hybrid discrete-stage + continuous-feature**（`probes/architecture_highlevel_hybrid.py`）：stage classifier 从当前 basis/action/source stage 预测 destination stage，accuracy `0.951`（majority `0.557`）；用 predicted destination 条件化连续头，nmse `0.1316→0.1250`，view1 `0.444→0.435`；oracle destination 可到 `0.1035`，view1 `0.362`。结论：离散 stage transition 高度可预测，应该显式建模；predicted 与 oracle 的差距来自 5% stage 误分类和未按 stage 对分别建模。正确机制应是 discrete stage transition + conditioned continuous update + fast-view 单独状态，而不是单一全局回归。
- **Stage-conditioned 连续头**（`probes/architecture_highlevel_hybrid_heads.py`）：per-destination head `0.1180`（view1 `0.4126`），oracle dst head `0.0923`（view1 `0.3223`），**source head `0.1163`（view1 `0.3875`）是目前最好的可部署变体**；soft stage `0.1903` 因 train/test 分布不一致变差。结论：连续更新至少按 source stage 分头；destination stage 仍作为离散转移预测，但不要把 soft 概率直接喂给连续头；view1 仍需单独 fast state。
- **Fast view 分离 / stage mixture**（`architecture_highlevel_fast_separation.py` / `stage_mixture.py`）：slow-only basis 12D，global `0.1286`（all 13D `0.1316`），source head `0.1170`（all `0.1163`），view1 仍约 `0.40–0.44`；fast view 分离收益很小。stage mixture：hard dst head `0.1180`，mixture t=.5/1/2 为 `0.1192/0.1377/0.1516`，均不优于 hard；oracle dst `0.0923`。结论：destination stage 用 hard argmax 或 source head，不采纳 soft mixture；当前最优可部署形态是 source-conditioned continuous head + destination classifier（离散预测用）+ view1 单独 fast state。
- **Source-head multi-step rollout**（`architecture_highlevel_source_rollout.py`）：source head one-step `0.1176`（global `0.1339`），但 predicted-stage rollout 变差到 `0.4240`，teacher-stage 仅 `0.3665`；view1 rollout `1.2–1.4`，慢 view 平均 global 约 `0.193`、source teacher 约 `0.197`，无实质提升。结论：one-step source head 会过拟合，多步 rollout 需要显式 multi-step loss + stage 不确定性/beam，不能直接复用 one-step 分头收益。

### 3.5 StateTaxonomy 层级状态实现进展（2026-12-07 至 2026-12-08，Commit 1–5 + P2.5，默认栈未接线）

按 [hierarchical-state-design.md](docs/hierarchical-state-design.md) 完成只读/离线组件 P0–P2 与跨任务 smoke：

- **实现**（`core/arch/state_taxonomy.py`、`probes/architecture_state_taxonomy.py`、`tests/test_state_taxonomy.py`）：
  - **P0（`d85d815`）**：`Constraint`、`FeatureSpec`、`EdgeModel`、`StateNode`、`PrecisionReport`、`StateTaxonomy`，支持按 held-out episode 计算 per-edge `precision / support / rmse / corr`；
  - **P1（`11f900d`）**：`precision-first` 自动递归拆分（训练集分位点生成通用阈值约束，要求子支持度 ≥ `min_support` 且加权 precision 增益 ≥ `min_gain`，精度达标则停止于根节点）；
  - **P2（`3c0759b`）**：`ParentAbstractionReport` 与父节点稳定特征提取 + 可选深层特征（`prod / diff / sq`）ablation，验证“父不是子的简单特征子集”；
  - **跨任务 smoke（统一 API，零任务分支）**：
    - 合成两态 switching system：`nodes=3`，`weighted_precision` 从 `0.1924` 升至 `0.9992`（4/4 retained），父节点 `deep_ops=(('sq', 0, 0),)` 带来 `+0.1189` ablation 增益（`kept_deep=True`）；
    - `Flappy(lag=3)`：`nodes=1`，`sup=3902`，`prec=0.9846`（`corr=0.9988`）；
    - `CartPole(lag=0)`：`nodes=1`，`sup=2862`，`prec=1.0000`；`DelayedCartPole(lag=2)`：`sup=2850`，`prec=0.9988`；`Pendulum(lag=0)`：`sup=2946`，`prec=1.0000`；
    - `tests/test_state_taxonomy.py` 11/11 全部通过（含跨任务 smoke、source/parent 模型、闭环适配、flat equivalence 与无任务 token 源码守卫）。
- **结论**：单步局部状态转移在各连续/延迟任务根节点已达 `0.985–1.000` 精度，在切换系统上能自动拆分并提炼有效深层父特征；下一步（P3 前置）可补充多步 horizon / 节点级 `OutcomeHead` 评估，默认栈仍保持 `stage_search=False` 不接线。

---

## 补充：2026-12-05 时代的组件记录（原位于本节末尾）

- **Top-k stage beam rollout**（`architecture_highlevel_stage_beam_rollout.py`）：argmax `0.4240`，top2 `0.4829`，top3 `0.5049`，teacher `0.3665`；top-k/概率加权更差，错误 stage 分支会带入连续误差。结论：不能靠软/top-k beam 绕过 stage 错误；需要更好的 stage transition 学习（多步/校准）和 view1 fast state。
- **界限质量与最基础精度复核**（`architecture_highlevel_boundary_quality.py` / `architecture_highlevel_basic_accuracy.py` / `architecture_highlevel_boundary_cleanup.py`）：835 cuts / 1322 segments / 288 transitions，但只有 151/508 局有 transition，20/288 条跨过被丢弃的短段；segment 长度中位数 4，31.5% ≤2、57.6% ≤5，10.7% 的 cut 在 2 步内被反向撤销。cut 的 1 步变化是 non-cut 的 2.25×，但 3–5 步窗只有 1.15–1.18×；相邻段差异 3.35，只比段内前后半段 2.64 大 27%；view2/4 段内线性 R²≈1。raw 6D 最基础精度：state `0.3071`、+action `0.2806`、+source stage `0.2454`；universal basis 逐 split 重选：+action `0.1820±0.0667`、+source stage `0.1714±0.0641`、oracle dst `0.1481±0.0509`。单次 split 的 `0.1316` 偏乐观约 `0.75σ`；view1 仍为 `0.63`。结论：界限层是真实瓶颈，段均值同时编码状态与段长/相位；后续机制差异 <0.01 时不能只用单 split 判断。
- **stage 基线修正**：正确 destination 矩阵为 `start→regime_enter 132`（另有 19 条 skipped `start→regime_exit`）、`regime_enter→regime_exit 113`、`regime_exit→regime_enter 23`；per-source majority 已是 `0.931`，分类器 `0.9317±0.0246`，非 skipped 样本 destination 完全由 source 决定（1.000）。之前 `0.951 vs 0.557` 用的是全局 majority，不能当作学到的 stage transition；oracle destination 的增益集中在 20 条 skipped 样本，非 skipped 上等于 source stage 条件。
- **最小界限清理**（`architecture_highlevel_boundary_cleanup.py`）：离线 refractory `gap=2`（禁止连续两步各切一次）把 raw 6D `state` `0.3071→0.2461`、`+action` `0.2806→0.2254`、`+stage` `0.2454→0.1923`，std 也从 `0.0770` 降到 `0.0405`；`gap=3/5/8` 反而变差（`0.2930/0.3264/0.4911`）。结论：consecutive-step cut chatter 可廉价修复，但不能用统一最小段长粗暴合并 2–3 步的真实短 regime；下一步做 opt-in gap=2 并重测 13D/source rollout/beam。
- **Opt-in cut refractory 已实现**（`StageBridge(min_cut_gap=2)` / `SystemConfig.stage_min_cut_gap`，默认 1）：terminal 信号不 gate，在线 `observe_step`、fit trajectory/memory、macro edge 共用同一 gate。实际 fit 结果与离线一致：cuts `835→793`、segments `1322→1280`、transitions `288→292`、memory segments `1321→1279`，raw `+action` `0.2806→0.2254`、`+stage` `0.2454→0.1923`；`tests.test_search_stack` 26/26、`tests.test_stage_memory`+`tests.test_stage_feedback` 16/16 通过。默认栈不变。
- **gap=2 下游复核**：13D basis 逐 split `+action` `0.1820→0.1305`、`+source` `0.1714→0.1246`、`+oracle dst` `0.1481→0.1218`，view1 `0.635→0.394`；source rollout global `0.3757→0.2933`，source head `0.4240→0.3441` 但仍差于 global；beam argmax `0.3441`、top2 `0.4401`、top3 `0.3926`、teacher `0.3441`；stage 分类 `0.983` 且无 skipped transition，oracle dst 增益几乎消失（`0.1887` vs `0.1923`）。结论：界限清理同时改善 one-step 和 rollout，但 source-head rollout 劣势依旧，top-k beam 仍无效；剩余 `enter→enter` 重复同 stage 边界可作为下一步清理点。
- **宏观长程诊断**（`architecture_highlevel_long_horizon.py`，固定 horizon/endpoint 使用 teacher action/stage，属于条件预测上界）：当前数据每个 episode 最多 4 次 transition（1 条 45 局、2 条 88 局、3 条 17 局、4 条 5 局、5+ 条 0 局），固定 horizon 样本数 `292/137/27/5/0`（h=1/2/3/4/5+），平均 test 样本 `58.3/27.3/5.2/1.2/0`。固定 horizon raw 6D：h1 direct/rollout `0.1923`，h2 rollout `0.4222`（direct `0.4363`），h3 rollout `0.6870`（仅 27 样本，std 0.49）；delta nmse `0.538→0.720→0.942`。endpoint：r1 rollout `0.2367`，r2 rollout `0.3780`，r3+ direct macro `0.5224` 优于 rollout `0.6215`（仅 27 样本，std 0.35）；mean baseline `0.98/0.89/1.32`。方向 cosine/sign 普遍 `0.96+`，但 mean baseline 也有 `0.83–0.89`，说明方向指标被稳定漂移抬高，不能代替绝对/delta 精度。结论：h>=3 目前没有统计上可用的长程测试集；先把数据链长做上去（更多 frames / 更长 episode / 提高 transition 密度），再谈 long-horizon 机制。
- **Flappy 长程状态审计**（`architecture_flappy_long_state.py`）：完整 6D 观测的线性一步模型在 teacher action 下 rollout h=1/5/10/20/40 的 NMSE 约 `0/0/0/1e-6/7e-6`，support `45813/37653/28271/17534/5820`；说明 Flappy 的 long-horizon dynamics 本身几乎完全可学，stage 数据“没有长链”是切分/平均造成的。A 特征值含 `1.0`（管道匀速）和 `0.998/1.002`（y/vy），B 主要作用于 y/vy/dy/next_dy。单次 flap 的 impulse 到 20 步仍有 Δy=+0.40、Δvy=+0.20，动作时序是长程信息；只用 horizon 平均动作的 direct h-step 在 h=20/40 退化到 `0.251/0.316`。h=20 去维：去 view1 +0.138、view5 +0.068、view0 +0.013、view3 +0.018、view2/4 0；view1 的段均值不适合慢状态，但其动态特征是核心控制状态。gap=2 共享特征高频项也以 view1 派生特征为主（delta_1/slope_1/std_1/range_1/mean_diff_1）。PCA 压缩：latent 5D 在 h=40 仍约 `7e-6`，4D `0.087`、3D `0.250`、2D `17.9`；6D 的第 6 个奇异值为 0（view2/4 冗余），所以 5D 是 Flappy 的充分压缩维数。stage 层只学到 4 条局部 regime edge、1 个 stage、0 个 factor，success_prob 全 1.0，没有长程内容。结论：Flappy 长程瓶颈在高层表示是否 Markov-sufficient，不在数据量；下一阶段应学习保留 y/vy/管道几何/动作时序的压缩状态，stage 只作事件上下文。
- **通用 PredictiveState 组件**（`core/arch/predictive_state.py` / `architecture_predictive_state_cross_task.py`）：输入只有 `states/actions/episodes`，无任务名、无固定维数；PCA/predictive 两种通用投影，模式与维数由 held-out multi-horizon rollout 选择，最终 train+val 重拟合，test 不参与。跨任务 smoke：synthetic 6D/2 动作选 3D（h20 `0.0081`）、Flappy 6D/2 选 5D（h20 `<1e-6`）、CartPole lag0 5D/2 选 5D（h20 `0.0003`）、MountainCar lag0 3D/3 选 3D（h20 `0.0003`），选中维数 3/5/5/3，证明不是 Flappy 偏袒；`tests.test_predictive_state` 2/2 通过。当前是 linear Markov compressor，默认栈不接线；下一步验证 delayed/partial 下的 history 输入、terminal risk/return 保留，以及第二个真实任务的稳定性。自监督口径：所有 target 只能来自流数据和世界模型反馈，无人工标注；若环境流带 `dopamine/pain/done` 则视为观测反馈，若严格只有世界模型自身反馈，则 value/risk 必须使用 prediction error/surprise/uncertainty/termination probability 等内在目标。
- **通用 history/context 层**（`history_context.py` / `contextual_predictive_state.py` / `architecture_history_context_cross_task.py`）：`HistoryContext` 按 episode 边界构造 current + past states/actions，无任务名/固定 lag；`ContextualPredictiveState` 自动尝试多个 history 配置，按 held-out multi-horizon error 选择，分数接近时偏好更短 history。跨任务：Flappy 自动选 `[]`，h20 保持 `0`（固定 history 会退化到 `0.177`）；DelayedCartPole lag=2 自动选 `[1,2]`，h20 `2.3092→0.0036`；PartialCartPole 自动选 `[1,2,3,4]`，h1/5/10 `0.5795/0.6706/0.8068→0.0061/0.0433/0.1987`，但 h20 仍为 `1.4941`（Markov `1.3040`），说明 history 帮助隐藏状态推断，长程 rollout 仍会累积误差。测试 `tests.test_history_context` + `tests.test_predictive_state` 8/8 通过。下一步：自监督 value/risk 头（只使用流/世界模型反馈），再做 event context 与 planner gate。
- **自监督 value/risk 头**（`core/arch/outcome_head.py` / `architecture_outcome_head_cross_task.py`）：return-to-go 由流反馈折扣累计，terminal risk 由观测到的 done/pain 自生成，无人工标签；value 用 ridge，risk 用 L2 logistic。跨任务：Flappy value nmse `0.5166`（mean `1.0`，corr `0.696`），risk AUC h1/5/10/20 `0.943/0.933/0.883/0.786`；CartPole value `1.0465`（未优于 mean），risk AUC `0.712/0.674/0.635/0.517`；MountainCar 随机策略下反馈恒 0，value 退化，只有 terminal risk 有时间结构。结论：Flappy 可继续验证 value-guided rollout；CartPole/MountainCar 需要更有信息量的内在反馈、压缩状态上的 value、history/非线性头；planner 继续不接线。测试 `tests.test_outcome_head` 4/4 通过。
- **可选 event/context 层**（`core/arch/event_context.py` / `architecture_event_context_cross_task.py`）：`EventContext` 支持 current event、time-since-event、event×state/event×action 交互，事件由调用方自监督发现，组件不知道语义，默认不启用。正对照 synthetic episode-regime：markov h20 `1.1148→event 0.0021`，h1/5/10 `0.0031/0.0834/0.3172→0.0001/0.0016/0.0023`；负对照 Flappy stage cuts：h20 `0→0.3974`，h1/5/10 `0/0/0→0.0842/0.1218/0.1797`。结论：事件只有携带当前状态之外的 regime 信息时才有价值；Flappy 的 cut 是状态函数，强行加入会退化。event/stage context 必须可选、可消融、验证选择。**自动 event 消融已接入 `ContextualPredictiveState`**：同时尝试 history/event 组合，horizon 加权验证选择，分数接近时偏好短 history/无 event；synthetic 自动选 `[] + events=True`（h20 `0.0021`），Flappy 自动选 `[] + events=False`（h20 `0`），拒绝 stage cut。测试 `tests.test_event_context` 4/4 通过。planner 仍不接线。
- **压缩状态上的 value/risk**（`architecture_state_outcome_cross_task.py`）：Flappy latent dim5 value `0.5166` 与 raw 一致；CartPole latent dim5 value `1.0465` 仍差于 mean `1.0`；DelayedCartPole history `[1,2]`/dim10 value `0.8763→0.8635`（略好），risk h10 AUC `0.657→0.696`；PartialCartPole history `[1,2,4]`/dim10 value `1.0438→1.0330` 仍差于 mean，risk 略差。结论：压缩状态+history 不能单独让 value/risk 跨任务可用；瓶颈在反馈信号、value 头非线性/校准，而不是状态压缩。planner 继续不接线；下一步做自监督内在反馈（prediction error/surprise/uncertainty/controllability）或非线性 value/risk。
- **非线性 value/risk（quadratic）**（`OutcomeHead(feature_mode="quadratic")` / `architecture_outcome_multisplit.py`）：10-split value linear→quadratic：Flappy `0.5288±0.0800→0.4766±0.0937`，CartPole `0.9428±0.0647→0.6511±0.0374`，DelayedCartPole `0.9513±0.1592→0.7034±0.1160`，PartialCartPole `0.9311±0.0590→0.7281±0.0467`；quadratic 全部优于 mean `1.0`。risk h1 AUC `0.925–0.953`，h20 `0.562–0.837`。结论：之前 value 弱很大一部分是函数形式/校准，不是状态或反馈完全不可用；planner 从“离线不通过”变为“可做 opt-in 闭环 A/B，但默认不接”。下一步跑 value/risk-guided Flappy 闭环对照，并继续验证内在反馈。

---
