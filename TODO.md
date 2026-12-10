# TODO（连续控制 / 长程架构主线）

> **当前任务看板**：[docs/current-tasks.md](docs/current-tasks.md)。
> 本文件仅保留 2026-12-08 以来的架构进展记录；LM/SSM 线与 2026-12-07 之前的记录已归档（见文末索引）。

---

## 架构进展记录（2026-12-08 ~ 2026-12-10）

- **远端 `value_model="boost"` / `rules` 审查修复与 Flappy 震荡闭环根因修复（2026-12-10，本次提交）**：
  - **代码审查修复（`value_rules.py` / `forest_field.py`）**：
    1. `boost` 分支不再用单轮 in-sample 残差直接调用 `refit_credits` 冲掉 probe 慢巩固，改为仅在 `quality_gate=False` 且 `min_streak=0` 时基于与 `predict_batch()` 对齐的新快照队列残差更新；
    2. `ValueRuleSet.refit_credits()` 跳过被 `min_streak` 屏蔽的未激活规则；
    3. `value_model="rules"` 在 `value_td_iters > 0` 时改为调用 `self._value_rules.predict(...)`，不再把 `next_v` 当全 `0`。
  - **单 seed 震荡诊断（`boost + quality_gate=on + min_streak=2`，Flappy `seed=0` 20 轮）**：
    - `r16:2000 -> r17:1641 -> r18:344 -> r19:248 -> r20:248`；反事实隔离证实 `r18+r16 rules = 344`、`r16+r18 rules = 2000`、`r18 forest-only = 184`，根因仍是 `forest` 在中心 `dy=0` 估值（`40.17`）低于外侧 `dy=±0.25`（`41.75/42.00`）的梯度倒挂，而幸存者偏差（`replay[-4000:]` 洗掉失败反例）+ `gamma=0.98` 饱和平台让随机森林重训噪声放大了这一倒挂。
  - **任务无关解法：`FailurePreservingReplay`（`core/arch/loop.py` `SystemConfig.failure_replay_fraction` opt-in）**：
    - 在 `replay_size=4000` 中保留最多 25%（1000 条）终止失败局末尾 32 步连续轨迹（蓄水池采样），其余 75% 保留最新交互，打断“成功样本洗掉边界死亡记忆”的幸存者偏差。
    - **Flappy 20 轮 3-seed（`worlds=5`，逐位一致构建器 + Numba OFF）**：
      - `s0`: `1970.8 / min=1678.4 / cap=0.91`（vs 基线 `1632.7 / 632.0 / 0.73`）
      - `s1`: `1910.5 / min=1790.4 / cap=0.55`（vs 基线 `1426.0 / 632.0 / 0.27`）
      - `s2`: `1880.1 / min=1390.4 / cap=0.64`（vs 基线 `1082.7 / 136.0 / 0.00`）
    - **Flappy 50 轮 3-seed（`r10..50`, `worlds=5`）**：
      - `s0`: **`1976.5 / min=1678.4 / cap=0.93`**（`P1..P4 = 2000/2000/1968/1968`，vs 基线 `1668.7 / 213 / 0.59`）
      - `s1`: **`1850.5 / min=791.2 / cap=0.44`**（`P1..P4 = 1921/1942/1809/1734, P4_min=1179`，vs 基线 `1598.1 / 472 / 0.46, P4_min=472`）
      - `s2`: **`1952.1 / min=1390.4 / cap=0.85`**（`P1..P4 = 1929/1968/2000/1968, P4_min=1678`，vs 基线 `1334.6 / 136 / 0.24, P4_min=152`）
      - 3-seed 50 轮均值从 `1533.8` 提升至 **`1926.4`**（`min` 均值 `273.7 -> 1286.7`、`cap` 均值 `0.43 -> 0.74`）。
    - **四任务 20 轮回归（`seed=0`, `--failure-replay-fraction 0.25`）**：`cartpole` `496.5`（10/11 满 `500`）、`flappy` `1970.8`、`pendulum` `400.0`（11/11 满 `400`）、`cartpole_lag2` `398.3`；核心 5 套件单测 `189/189 OK`。
  - **性能优化（`f65bd96` + 本次提交）**：
    - `core/arch/_forest_kernel.c`：C 整数树遍历填叶子矩阵 + NumPy `.mean(axis=1)`，`_predict_forest` 微基准提速 **`10.51×`** 且逐位一致；Flappy `seed=0` 20 轮训练 `457s -> 237s`（`1.93×`）并逐轮复现 `1970.8`；
    - `value_td_refit_leaves`（opt-in，默认 `False`，`--td-refit-leaves`）：TD 迭代复用第 0 次树结构仅用 `np.bincount` 更新叶子，2×3 并行 20 轮 Flappy 平均训练耗时再降至 `221s`（vs `c_only` `299s`），`s0/s1/s2` 为 `1929.6 / 1573.9 / 1970.8`（`191/191 OK`）。

- **`StateTaxonomy` 方向二落地与极性切换闭环探针（2026-12-09，已提交 `c120dd7`）**：
  - `core/arch/taxonomy_world.py::TaxonomyWorldModel` 增加 `history_dim`、`select_history`（自动选择延迟历史维并拦截未见动作）与 `robust_mad` 动作保真护栏；`StateTaxonomy.diagnostics()` 增加 `served_precision`。
  - 新增 `probes/architecture_state_taxonomy_switching_closed_loop.py`：`switching`（x=0.4 极性切换）`Baseline` 均值 `78.5`（25.6/53.7/156.1）→ `Taxonomy` **`300.0/300.0/300.0`**（`nodes=5/7/3, srv_prec=0.977~0.986`）；`cartpole_lag2` 持平（432.8/500/500）并自动选出 `hist=4`。
- **Flappy 震荡根因定位与 `value_model="rules"` 完整演进/回归记录（2026-12-09 ~ 2026-12-10，已提交 `8460241`，opt-in）**：
  - **待解原始问题（`seed=0` 高轮次震荡）**：
    - 50 轮配方下基线 `value_model="forest"`（`seed=0`, `td+bootstrap+blend .25, replay=4000, epsilon->0`）在 `r=10..13` 稳在 `2000.0`，但 `r=14..16` 连续崩到 `658.7 -> 658.7 -> 552.0`（`r=17` 恢复 `2000.0`）；
    - 反事实组件互换定位：`r=13 (2000.0)` → `r=14 (658.7)` **100% 源自 `val_packed`**（`world` 最大权重差 `1.52e-7`，`BoundaryRuleSet` 完全一致，仅换 `val_packed` 即在 `2000.0` 与 `658.7` 间切换）；
    - 实例机理：`r=14` 高回报过关轨迹在 replay 中占优（`|dy|<=0.10` `2855/4000`，`|dy|>0.15` `541/4000`），`val_packed` 全局推倒重训并 FIFO 挤出 `self._snapshots[-3:]` 旧快照后，外侧 `|dy|=0.25` 估值从 `41.96/42.14` 塌平并虚高至 `44.73/44.40`（`World 1` 712 步与 `World 2` 1032 步接近管口时 `V14_end` 比 `V13_end` 高估 `+2.5~+4.1`，削弱提前修正激励）。
  - **今晚演进历程**：
    1. **外部验证门控（`val_gate` / `indep_gate`，验证世界 `1_500_000..1_500_001`）**：只回滚 `_snapshots[-1]` 仍会在 `r=14..15` 掉到 `658.7`（`r=14` `fit()` 已把 `r=11` 挤出长度 3 的队列）；改为完整保留受保护的旧 `val_packed` 队列后，`r=14..18` 全部稳住 `2000.0`（仅 `r=19` 因验证 `cap=1000` 漏过掉到 `1114.7`，`r=20` 恢复 `2000.0`），验证“新设想绝不能挤掉或干扰已验证旧规则”；
    2. **内化为独立分裂生长规则 `ValueRuleSet`（无外部闭环门控）**：每条 `ValueRule` 独立保存合取条件、相对父规则的残差微调 `delta` 与 `credit`，从高残差父规则分裂生长。`v1`（单组 `max=256, lr=0.35`）11 轮均值 `1921.9`（vs 基线 `1624.5`，`r=14..15` `1570.7`、`r=16..20` `2000.0`）；`v2`（`max=512, lr=0.25`）`1841.2`；`v3`（残差缩放步长 `eff_lr`）`1797.1`；6 子组集成 `EnsembleValueRuleSet`（bootstrap + `col_subsample`）将 `r=16..20` 全部拉平至 `2000.0`（均值 `1886.1`，中段 `r=13..15` 仍 `1723.0/1213.3/1810.7`）；
    3. **慢速巩固 + 温和信用微调 + 候选保护（已合入 `8460241`）**：第 2 轮起新增规则 `cand_credit=0.20`，跨轮降 MSE 才以 `+0.05` 晋升、恶化则 `*0.95` 温和衰减，并给 `age<=3` 候选保护窗免于在 `max_rules=256` 处被当场截断；Flappy `seed=0`（`r=10..20`）达成 **`11/11 × 2000.0`**（训练 `238s` vs 基线 `370s`），核心单测 `173/173 OK`。
  - **后面显现的回归与踩坑（待解决）**：
    - **多 seed 回归**：`8460241` 版在 `seed=1, 2`（20 轮，`r=10..20`）均值仅 **`65.2`（`58.0..72.0`）** 与 **`229.0`（`72.3..418.7`）**；主因是第 1 轮仅 500 步随机探索短命样本，`base_value` 与初始 32 条规则（`credit=0.75`）过早固化，第 2 轮起无条件 `cand_credit=0.20` 慢巩固压制了低分探索期的正常攀升；
    - **踩坑记录（已回退）**：尝试用 `quality = clip(1 - mse/var, 0, 1)` 动态放大 `init_credit` 并同时在线漂移 `base_value += 0.35*(1-global_quality)*mean(pre_res)`，结果 `seed=0, 1, 2` 全部崩到 **`85.0 / 68.8 / 99.6`**（把 `seed=0` 从 `2000.0` 打崩）——`base_value` 移动破坏了已存 200 条重叠规则的残差基准，且 TD 目标高方差导致 `1 - mse/var` 长期偏低放行过多高信用新规则；
    - **明天排查起点**：1) 先跑 `baseline (forest)` 在 `seed=1, 2` 20 轮基线对照；2) 保持 `base_value` 稳定，把“早期未起步阶段”与“已站稳后的慢巩固保护”干净分离（默认栈暂保持 `forest` 不变）。

- **Opt-in 闭环 A/B 接线与 `CartPole` 诊断（2026-12-08，默认栈不变）**：
  - 通过临时外部适配器将 `StateTaxonomy` 接入 `build_search_system`（`PlannerPolicy.world` 同步替换）与 `RidgeWorldModel` 同种子闭环对比（现已由 `core/arch/taxonomy_world.py::TaxonomyWorldModel` 固化）：
    - `Flappy(lag=3, cap=5000, 20 seeds)`：对齐 `ridge=1e-6`、`drop_terminal=True`、`robust_mad=8.0` 与全量重拟合后，由早先 `25.0 / 80.2` 恢复至 **`5000.0 (20/20 caps)`**，与基线持平；
    - `Pendulum(lag=0, cap=400, 10 seeds)`：**`400.0 (10/10 caps)`**，与基线持平；
    - `CartPole(lag=0, cap=500, 10 seeds)`：在 `state_taxonomy.py` 补齐显式 `next_states` 参数、修复 `val_fraction=0.0` 下 `support` 翻倍 Bug 并启用 `refit_full=True`（保留 held-out 精度审计同时用全量 clean 转移重拟合叶边权重）后，结合抑制冗余历史维（`hdim=0`，对齐基线 `select_history=True`），达到 **`mean=182.2, med=180.5, min=164 (sup=4653)`**，与 `Baseline(Ridge)` 逐位一致。
  - **机制发现**：3 个任务均停在 `tax_nodes=1, w_prec=1.0000`（未触发分层拆分）；`CartPole` 基线停在 ~`182` 步（摆杆全程 `max|theta|<=0.103`，小车单边漂移至 `x<-2.4` 出界）受限于短视界稀疏边界痛觉与非最小相位刹车距离，而非世界模型误差（5 种子测试将 `pain_horizon=24, pain_gamma=0.92, precursor_weight=1.0, horizon=12, value_weight=0.01` 后均值升至 **`339.4`**，`2/5` 触顶 `500`）。下一步应在真正存在多模态切换的闭环任务上验证 `tax_nodes > 1` 增益。
- **StateTaxonomy P2.5：source/parent 模型与可复现闭环 probe（2026-12-08）**：
  - `Constraint` 支持 `< / <= / > / >=`，`negated()` 改为严格补集，左右 child 不再在阈值点重叠；
  - 叶子节点新增 `source_model`（action-aware，`predict/predict_state/predict_batch` 实际使用），内部节点新增 `parent_model`（父层 stable+deep 特征上的局部转移），`predict_parent()` 可显式取父层预测；
  - 新增 `core/arch/taxonomy_world.py::TaxonomyWorldModel`，把 taxonomy 适配为 search stack 的 world 接口；
  - 新增 `probes/architecture_state_taxonomy_closed_loop.py`，同配置 baseline/taxonomy A/B，支持 `--workers` 并行多 seed；smoke：Flappy `72/72`、Pendulum `500/500` 持平；CartPole 3 seeds × 10 worlds 探索性 `310.2` vs `171.9` mean steps，pain `0.633` vs `1.000`，timeout `0.367` vs `0`（3 seeds 不足以作为验收结论）；
  - 合成 switching system：`nodes=3`，`weighted_precision 0.1924→0.9992`，source models `1.0000/0.9978`，parent model `0.3435`；Flappy/CartPole/DelayedCartPole/Pendulum 仍为 `nodes=1`；
  - `held_out` / `eval_count` 写入 edge summary，新增 `require_held_out` 与 `min_eval_count`；`tests/test_state_taxonomy.py` 11/11，相关测试 54/54 通过。
- **StateTaxonomy 10-seed 并行闭环复核（2026-12-08，混合结果）**：
  - CartPole，10 训练 seed × 20 eval world，5 workers：baseline `mean=250.6, median=195.5, pain=0.830, timeout=0.170`；taxonomy `mean=286.5, median=227.4, pain=0.790, timeout=0.210`；
  - 配对差值 `mean=+35.9`、`median=-2.5`、`std=121.7`，每 seed `5 胜 / 5 负`；
  - 3-seed 的 `310.2 vs 171.9` 没有稳定复现，均值被少数大胜 seed 拉高；所有 seed 仍是 `tax_nodes=1`；
  - 诊断定位到混杂因素：baseline `ridge=1e-6`，taxonomy 默认 `ridge=1e-4`；对齐 ridge 后，同样的 10 seeds × 20 worlds 为 baseline `250.58` vs taxonomy `250.37`，`9 平 / 1 负`，pain/timeout 完全一致；
  - 新诊断 probe `probes/architecture_taxonomy_model_diff.py` 在 seed 0/9/4 上确认：共享数据、共享 ridge 时 taxonomy 与 RidgeWorldModel 的 `max_abs_weight_diff=0.0`、`max_abs_prediction_diff=0.0`、闭环步数完全一致；
  - 结论：第一轮“大胜/大败”来自 flat 线性模型的正则化差异被 planner 放大，不是层级机制、数据量或层级不稳定；所有 flat 任务仍是 `tax_nodes=1`，尚未真正测试层级；
  - 设计原则更新：flat 高精度是合法训练结果，不把节点数/深度当目标；下一步做 negative control（flat 足够时保持 flat）与 positive control（flat 不足时自监督生长），再决定 multi-step/control-aware 拆分。
- **CartPole 失败诊断（2026-12-08，待修）**：
  - 简单 PD 控制器 `x+0.2*x_dot+2*theta+0.2*theta_dot` 在 20 个 eval world 上 `500/500`，任务本身可解；
  - baseline seed0 在 176 步因 `x=-2.406` 死亡，seed6 在 450 步因 `x=+2.412` 死亡；不是倒杆，是单侧漂移撞边界；
  - 轨迹显示 `max_pain>=1` 首次出现在死亡前约 `15–17` 步，`P>0` 也在死亡前约 `14–15` 步；此时已无法刹车；
  - 默认 planner `value_weight=1e-4`，前 160 步 `max_pain=0`，value 贡献仅约 `0.03–0.05`，早期动作几乎没有长期信用信号；
  - 根因是风险时序/信用分配，不是 world model（one-step precision≈1.0，flat taxonomy 与 ridge 等价）；
  - 设计约束：只在死亡瞬间有 pain，不能手工标注“离边界多远/何时该怕”；后续改用终止 pain 的折扣 return-to-go / TD 风险头，让风险随经验自监督提前；`pain_horizon/precursor_weight` 只保留为 baseline，不作为核心机制。
  - `discounted_pain`（只监督终止 pain）seed0 轨迹：风险随 `x` 漂移自监督升高（`x=-0.15` 时 `R≈0.23`，`x=-1.5` 时 `R≈0.47`，`x=-2.2` 时 `R≈0.80`；`maxR` 约 `0.33→0.63→0.83`），说明前序状态已经分到风险；但生存仍只有 `319` 步，剩余问题是风险校准和 action-conditioned 信用分配，而不是“只有终止 pain 标签”。
  - 价值语义明确为 Bellman 递归：`V(s_t)=E[r_t+γV(s_{t+1})]`，`Risk(s_t)=E[pain_t+γRisk(s_{t+1})]`；后继状态价值必须进入当前状态价值。当前 `discounted_pain` 是 Monte Carlo 版本，下一步用 TD/eligibility trace 或 fitted value iteration 让后继价值显式进入 target，并支持 `Q_risk(s,a)`。
- **TD 风险目标初测（2026-12-08，seed 0）**：
  - `LocalForestValue(risk_target="td")`：终止 pain 为唯一直接监督，`target = pain_t + γ * risk(s_{t+1})`，先用 discounted return 初始化，再做 fitted value iteration；
  - seed 0 / 20 worlds：baseline `177.4`；discounted γ=.98 `239.4`；TD γ=.99/iters=8 `415.9`；TD γ=.99/iters=8/horizon=12 **`500.0`**（pain 0）；TD iters=16 退化到 `102.6`；
  - **5-seed 复核（20 worlds/seed）**：baseline `mean=270.7, median=227.1, min=148.3, pain=.85, timeout=.15`；TD `mean=236.7, median=216.3, min=114.6, pain=.74, timeout=.26`；per seed `1 胜 / 4 负`（seed0 `227.1→500.0`，seed1 `221.3→118.5`，seed2 `148.2→114.6`，seed3 `296.4→216.3`，seed4 `460.6→234.2`）；
  - 结论：state-only TD risk 方向有效但不稳定，seed0 的 500 不能代表整体；TD 降低 pain 但更保守、mean steps 更低；下一步做 action-conditioned `Q_risk(s,a)` / risk advantage，并稳定 TD 迭代（target averaging/damping），而不是继续调状态风险 target。
- **action-conditioned Q_risk 初测（2026-12-08）**：
  - `LocalForestValue(risk_target="td", risk_action=True)` 学习 `Q_risk(s,a)=E[pain_t+γV_risk(s_{t+1})|s,a]`，planner 最终排序加入 `risk_action_weight*Q_risk(s,a)`；
  - seed0：`w=1/10/100` 约 `332`，`w=1000` 到 `500`；`w=100` pain `.40`、timeout `.60`；
  - 5 seeds × 20 worlds，`w=1000`：baseline `mean=270.7, median=227.1, pain=.85, timeout=.15`；Q_risk `mean=310.1, median=197.4, pain=.61, timeout=.39`，per seed `3 胜 / 2 负`（`500/190.2/164.9/498/197.4` vs `227.1/221.3/148.2/296.4/460.6`）；
  - 结论：`Q_risk` 降低 pain、mean 提升，但方差大、权重敏感，暂不作为验收结论；正在复核 `w=100/300`，并检查 Q_risk 校准/动作覆盖/TD 稳定性；
  - 语义澄清：动作没有独立风险；`Q_risk(s,a)` 只是“采取动作 a 后的未来状态风险期望”，确定性环境下等于后继状态 `V_risk(s')`；动作 one-hot 不是语义特征。主机制仍是 `V_risk(s)` + world model 评估后继状态，`Q_risk` 只作为条件分解/计算捷径。
  - **TD damping 复核（5 seeds × 20 worlds）**：`td_iters=16, td_damping=0.5` 为 `mean=212.6, median=177.6, min=30.0, pain=.74, timeout=.26`，per seed `[177.6, 30.0, 196.9, 500.0, 158.4]`；比 `td_iters=8` 的 `236.7` 更差，damping 没有修复高迭代退化。下一步转状态风险校准/表达/数据覆盖，不再调迭代次数。
- **状态风险校准诊断（2026-12-08）**：
  - 新增 `probes/architecture_cartpole_risk_calibration.py`；baseline horizon risk seed0：episode `227.1`，mean risk `.064`，future pain AUC `0.991/0.989/0.985/0.973`（h=1/5/10/20），风险只在 `x<-1.2` 附近升高；
  - TD risk seed1（失败 policy）：episode `118.6`，mean risk `.388`，range `[.366,.785]`，AUC `0.904/0.872/0.841/0.746`；按位置 risk 约 `.38–.42`，对比度很低；
  - 结论：风险监督不是完全没学会；baseline 风险排序很强，TD 风险排序尚可但绝对风险几乎处处一样，planner 的 `max_pain/sum_pain` 对动作区分不足。下一阶段重点是风险对比度/校准和 value 项，而不是继续改 TD 迭代或加动作风险。
  - **数据量初步扫描（confounded）**：TD risk i8/h12，2000 frames 的 3 seeds 为 `[500.0,118.5,114.6]`；4000 frames 为 `[169.1,150.2,78.2]`；8000 frames seed0 为 `91.4`。但 frames 变化同时改变 `steps_per_round` 和 replay，不能当作纯数据量结论；后续需固定每轮预算再扫 rounds。
- **价值校准诊断（2026-12-08）**：
  - 对已有轨迹比较 `value(s)` 与实际折扣 return：seed0 baseline `V=29.7 vs return=36.2, MAE=7.3, corr=.781`；seed6 `V=32.0 vs return=44.4, MAE=13.1, corr=.492`；
  - 按位置：seed0 `x∈[0,1.2)` `V=24.3 vs return=48.2`；seed6 `x∈[0,1.2)` `V=33.2 vs return=48.9`；价值场系统性低估中间/安全区域的长期 return；
  - `value_weight` 5-seed 对照：baseline `1e-4` mean `270.7`；`0.1` mean `255.0`；`0.3` mean `246.6`；单纯加权重不能修复；
  - 校准 probe（baseline seed0/20 worlds）：`mean value=28.1` vs `mean return=39.1`，MAE `11.6`、RMSE `12.9`、corr `.864`；按位置 `x∈[0,1.2)` V`27.0` vs return`49.3`，`x∈[-1.2,0)` V`34.2` vs `46.5`；
  - 结论：风险排序不错，但价值判断对“哪里更值得去”不够准；下一步转向 value head 表达/校准（quadratic、交互特征、更大 ensemble），再用闭环验证。
  - value head 容量 5-seed 对照：`24/6/3` mean `270.7`；`48/7/3` mean `333.9, median 391.9, pain .63`（per seed `[262.9,391.9,121.9,500.0,392.9]`，3 胜 2 负）；`64/8/5` mean `267.8`，反而退化；
  - **10-seed 复核**：baseline `mean=278.9, median=242.1`；value48 `mean=292.7, median=252.5`；配对 `mean=+13.7, median=-8.1`，`4 胜 / 6 负`；5-seed 的 48/7 正向没有稳定复现；
  - **价值校准对比（5 seeds）**：base24 `MAE=7.60, RMSE=10.67, corr=.698, risk AUC h20=.788`；value48 `MAE=7.03, RMSE=9.46, corr=.629, risk AUC h20=.655`；48/7 绝对误差更低，但 corr 和 risk AUC 下降；
  - 关键 confound：`n_trees/depth/ensemble` 同时改变 risk 和 value forest，不是纯 value 容量实验；下一步固定 risk head 24/6/3，只改 value head 48/7/3，再比较 MAE/RMSE/corr 和闭环；
  - **固定 risk head 对比（value24 vs value48，5 seeds）**：MAE `7.60→7.03`、RMSE `10.67→9.46`，但 corr `0.698→0.629`、risk AUC `0.788→0.655`，mean episode `270.7→333.9`；value48 绝对误差更好，但排序相关性更差；
  - 仍是 online-data confound：value48 改变 policy/data，risk 校准也在不同轨迹上测；下一步做固定 replay 的 value head 对比（同一批 transitions 拟合，held-out episodes 评估，再同 world/planner 闭环）；
  - **固定 replay 5-seed 结果**：value24 `MAE=18.63, RMSE=21.56, corr=.440, steps=229.6, pain=.84`；value48 `MAE=18.44, RMSE=21.43, corr=.442, steps=249.3, pain=.85`；48/7 的改善非常小，控制 2 胜/3 负且主要来自 seed1 波动；
  - 结论：一旦固定数据，value 容量不是主要杠杆，之前的 5-seed 提升主要是 online-data/seed 方差；下一步固定 replay 比较 quadratic/interaction features 或 TD value target，而不是继续加容量；固定 replay 的 train rows 偏少（443–1327），后续需更大 replay 或 transition-level CV。
  - **quadratic value features（固定 replay 5 seeds）**：value24 `MAE=18.63, corr=.4398, steps=229.6`；value48 `MAE=18.44, corr=.4421, steps=249.3`；value24_quad `MAE=18.33, corr=.4397, steps=209.9, pain=.96`；quad 只改善极小 MAE，corr 不变、控制更差（seed4 482.1→257.9）；下一步改 value target（TD/Bellman）或 planner，不再加特征/容量。
- **原始架构决策诊断（2026-12-08）**：
  - 新增 `probes/architecture_cartpole_decision_diagnosis.py`：在真实环境上对每个动作做 `action + PD continuation` 反事实 rollout，比较 planner 动作、真实 best、one-step world error；
  - 5 seeds / 20 worlds / 1395 samples：planner vs PD-best accuracy `0.464`，mean regret `1.23` 步，median regret `0.00`，one-step world MSE `0.000342`；
  - 结论：世界模型 one-step 很准；单步决策虽然常常不是 PD-best，但 median regret 0、mean regret ~1.2 步，说明不是“一步预测/一步决策”失败；真正瓶颈是长程 value/信用判断（value 校准低估安全区域 return），且 CartPole 仍是 `tax_nodes=1`，不是分层风险价值问题；
  - 下一步：做 policy-continuation 的长程决策诊断和 TD/Bellman value target，而不是继续调 one-step 世界模型或风险阈值。
- **失败轨迹 autopsy（2026-12-08）**：
  - seed0 最长同号 `x_dot` 连续段 `t=10..175`，共 `166` 步；从早期开始就是持续单向漂移；
  - 固定早期状态 query 4 个训练 round：`t=50/90/120/150` 的 risk 始终 `0.000`，只有 `t=170` 在 round2/3 升到 `.213/1.000`；value 在 t=50 从 `12.9` 升到 `35.8`，但 risk 不升；
  - 结论：失败反馈只作用到接近终止的状态，没有回传到持续漂移阶段；risk 没有 stage 特征载体，value 学到 on-policy return 但没有标记危险；
  - PD continuation 不是可靠恢复 oracle（近中心状态也可能失败），精确不可恢复点需 policy-continuation/更强 oracle；阶段单向漂移与 risk 缺失已确认。
- **history vs state risk 诊断（2026-12-08）**：
  - 新增 `probes/architecture_history_risk_diagnosis.py`，用原始 lagged states/actions 训练临时 probe，目标为 future terminal pain；
  - 5 seeds / 20 worlds：current learned risk AUC h10/20/50 = `.825/.767/.632`；state-only probe = `.983/.971/.976`；history probe = `.983/.972/.977`；
  - 逐 seed current risk h50：`.792/.682/.635/.549/.500`；state probe h50：`.979/.975/.988/.951/.987`；
  - 结论：原始 history 几乎不增加信息；当前 state 已足够预测未来 pain；真正的差距是 risk head 没有学到/泛化出状态里已有的风险信息，不是 stage 特征缺失；
  - 下一步：在同一 state 上比较 risk target（terminal/discounted、n-step future pain、ridge/forest）的 AUC/校准，定位 risk 头为什么输给简单 probe；再决定是否改 target/模型，而不是继续加 history/手工特征。
- **risk target 对照（2026-12-08）**：
  - 同一批 states / episode split，5 seeds：current risk AUC h10/20/50 = `.825/.767/.632`；ridge 拟合 discounted terminal pain = `.980/.981/.974`；ridge 拟合 n-step future pain = `.983/.971/.976`；
  - 逐 seed h50：current `.792/.682/.635/.549/.500`；ridge_terminal `.986/.985/.986/.932/.979`；ridge_nstep `.979/.975/.988/.951/.987`；
  - 结论：不是 state 特征缺失，也不是 target 不对；是当前 forest + boundary rules + pain_horizon=1 的 risk 模型/学习没有学出同一状态上可达到的风险映射；seed4 current risk 甚至 .500，而 ridge .979；
  - 下一步：实现 opt-in 平滑 ridge/quadratic risk head（discounted terminal pain），与 forest/rule risk 做固定 replay AUC/校准和闭环对照；不加任务标签/history 手工特征。
- **risk 模型/权重闭环诊断（2026-12-08）**：
  - 修正 value RNG 混淆：forest 路径 value 树与 risk 树共用随机流，ridge 路径用 `seed+2`；已统一为独立 `seed+1`，同一 replay 上三个 risk model 的 value 预测一致（新增测试）；注意闭环 round 2–4 的 behavior 是 planner epsilon-greedy，risk 仍会改变后续 replay，比较属于系统级；
  - 固定 replay（forest planner 的同一批 states，5 seeds）：AUC h10/20/50 = forest `.775/.714/.617`（seed1/4 输出恒 0）、linear `.495/.487/.562`、quadratic `.727/.724/.777`、ridge 上界 `.988/.982/.983`；quadratic 是唯一 5 seed 都稳定的 risk head，但仍低于上界；
  - 5 seeds 闭环（risk_weight=100）：forest `260.3`、linear `76.6`、quadratic `336.2`、none（risk_weight=0）`371.4`；默认权重下去掉 risk 反而最好；
  - 权重扫描 5 seeds：forest@0.1/1/10 = `211.2/261.0/259.9`；quadratic@0.1/1/10 = `253.5/340.1/467.9`；q@10 看似接近 cap；
  - 10 seeds 复核：none `327.7`、q@5 `285.0`、q@10 `373.3`（+45.6、sd 156.0、6W/4L）、q@20 `310.0`；5-seed 的 467.9 主要是 seed 0–4 偏乐观，未复现；
  - 训练/评估消融（train q@10，eval 切 0/5/10/100）：`359.7/371.6/373.3/352.2`；eval@10−eval@0 = +13.5（sd 107.6，7W/3L），eval@0−none = +32.0（sd 152.0）；q@10 的优势主要来自风险引导的数据 co-adaptation，不是评估时的 planner risk 项，且都在噪声内；
  - 结论：CartPole 的稠密 dopamine 让 return/value 已直接编码存活，risk 不是稳健瓶颈；forest risk 部分 seed 完全失效；默认保持 forest/100 不变，q@10 仅 opt-in；下一步在 risk_weight=0 下重做 value 容量/数据量/planner horizon，或换稀疏 terminal pain 任务验证 risk。
- **risk/planner 逻辑 bug 审计（2026-12-08，进行中）**：
  - 文档：`docs/logic-bug-audit.md`；
  - 当前状态总览：`docs/current-status-and-config.md`（默认配置、机制解释、跨任务结果、待查问题）；
  - 已修：ridge risk head 缺 intercept（commit `10123ad`）、`effective_risk_target` 报告、`risk_ridge` 校验；
  - 待修：boundary rules 静默替换 pain forest（risk 可为 0）、默认 `pain_horizon=1` / `pain_gamma=0.80` 太 myopic、planner `max_pain` + `risk_weight=100` 压过 value、`risk_weight=0` 时 early break 仍依赖 `max_pain`、discounted risk 是 policy-dependent value 而非 hazard、rule/forest 的 off-policy 覆盖缺口；
  - 5 个只读审查 agent（forest、planner/loop、probes、recent commits、taxonomy/history）结果已并回；修复前 `quadratic@10`、`none`、`eval@0` 的数值只作诊断线索。
- **planner value 聚合 bug（2026-12-08）**：
  - `cand_sum_val += disc * v` 实际是 `Σ_t γ^t V(s_t)`，等价于 `Σ_k (k+1) γ^k r_k`，重复计数并偏向延迟 reward；`objective` 参数未使用；
  - 新增 `value_aggregation="sum"/"terminal"`，`terminal` 设为默认；`cand_last_val=disc*V(s_H)`；
  - 5 seeds × 20 worlds（forest/horizon/risk100）：`sum` mean `303.1` / pain `.74`；`terminal` mean **`474.5`** / median `500` / pain **`.10`**，per-seed `[487,500,500,500,385.7]`；
  - theory-aligned risk（forest/discounted/sum/risk1/terminal）只有 `268.6`，说明当前主因是 value 目标，不是 risk target/权重；
  - **risk 消融反转**：terminal + no risk（10 seeds）= `139.8` / pain `.86`；terminal + risk（10 seeds）= **`444.8`** / median `463.5` / min `333.6` / pain `.23`；修正 value 后 risk 是必需组件，之前“risk 不是瓶颈”的结论基于错误 value 聚合；
  - 10-seed 复确认在跑；之前 value 容量/weight/quadratic 的闭环结论需用 terminal 重跑。
- **跨任务回归与 generic 默认（2026-12-08）**：
  - Flappy 对 `terminal`、随机冷启动、`max(rule, forest)` 敏感；seed100 消融：random+fallback `332`、first+rules `1421`、alternate+gated .8 `1429`、terminal+alternate+gated .8 `177`、blend .25 `1301`；
  - generic 默认改为 `value_aggregation="blend"` / `value_blend=.25`、`cold_start_mode="alternate"`、`risk_combine="gated"` / threshold `.8`；
  - CartPole 5-seed `456.3`（terminal 485.7，仅低 ~30）；Flappy seeds 0–2 **`1550.4` / median `1847.2` / min `828.8`**（seed0 `1975.3`）；Pendulum lag0 `400/400`；DelayedCartPole lag2 `386.4`；
  - Flappy 归档 2000 是单 seed100；generic 在 seed100 为 1301–1429，seeds0–2 均值 1550。**没有任务级失效**，主要是 seed 方差与单 seed 基线不可比；需要旧行为可 opt-in `sum` / `rules_only`。
- **Opt-in `value_target="td"` + `terminal` 自收敛验证（2026-12-08，默认 `"mc"` 不变）**：
  - `LocalForestValue` 与 `build_search_system` 新增 opt-in `value_target="td"`（`value_td_iters=4, value_td_damping=0.5`），使价值头基于 Bellman 递归自举更新而非静态混杂早期回合 MC 回报；
  - 纯 `terminal`（无 `sum/blend` 折中或选择器）跨任务对照：`CartPole`（5 seeds × 10 worlds, r4）`td=489.2` vs `mc=485.8`；`Pendulum`（3 seeds × 5 worlds, r4）`400.0 / 400.0`；`Flappy`（4 seeds: 0,1,2,100 × 5 worlds, horizon=12）`td` 在 r4 起步较慢（`730.9` vs `mc 1384.0`），但到 r8 稳定自收敛至 **`1710.0`**（`seeds 0..2` 均值 `1693.9`，`seed0=2000.0`），反超 `mc`（`1665.1`）与原 `blend 0.25`（`1550.4`）；
  - 全部 8 组单测 `tests.test_state_taxonomy ... tests.test_stage_feedback` `95/95` 通过（含 4 项逻辑修复与 `td` 价值传播回归测试）。下一步可在此基础上设计基于 Bellman 残差/世界误差的自收敛停止判据替代固定 `rounds=4` 截断。
- **`BoundaryRuleSet` 信用衰减与派生精化（2026-12-09，修复 `Flappy` 高轮次坍塌）**：
  - 根因：`Flappy td seed=0` 在 `r=8 (2000.0)` 到 `r=10 (101.3)` 坍塌是因为双向管沿规则 `(|f2|<0.065) AND (|f3|>0.173)` 被单次擦边反证删除后，`replay[-2000:]` 仅剩 5 条单侧失败样本，重学出单侧规则 `(f3<-0.303)` 导致另一侧管沿失去保护（死亡前 8 步 `max_pain=0.0`）；
  - 实现（`core/arch/boundary_rules.py`）：`BoundaryRule` 新增 `credit` 与 `uses`，被反证规则按 `0.5^min(neg,4)` 衰减信用度（仅在 `credit < min_credit` 且 `uses < min_uses_to_keep` 时遗忘），并从旧规则派生满足新反例且继承原 `credit` 的精化规则（阈值收紧或补充合取项）；
  - 复测：`tests.test_state_taxonomy ... tests.test_stage_feedback` **`97/97 OK`**；`DelayedCartPole(lag=2)` `td + terminal` 在 `r4` 与 `r6` 全部打满 **`500.0 / 500.0 / 500.0`**（`pain=0.00`），`mc + terminal` `r6` 升至 **`484.5`**；`Flappy td seed=0` `r=10` 坍塌消除（`101.3 → 1570.7`），`mc seed=0` `r=4..10` 连续 4 轮打满 `2000.0`。
- **`StageBridge` 门控与 opt-in `value_model="residual"` 复测（2026-12-09，默认 `"forest"` / `stage_search=False` 不变）**：
  - `BoundaryRuleSet` 对 `positives < min_support` 的低支持度派生规则限制 `credit <= 0.5`；开启 `stage_search=True`（`stage_min_cut_gap=2`）时配合 `stage_tie_break=True`，彻底消除此前 `DelayedCartPole(lag=2)` `r6` 误干预退化（`444.6/500/343.4 → 500.0/500.0/500.0, sc=0`），`Flappy r8` 3-seed 均值升至 `1480.9`（`r12` 仍受 `seed1=205.3` 拖累，均值 `1079.1`）；
  - `LocalForestValue` 与 `build_search_system` 新增 opt-in `value_model="residual"`（二次平滑 Ridge 基线 + TD 树残差，`value_ridge=1.0`）：在 `Flappy`（`td + terminal + stage_tie_break`）上将 `r12` 3-seed 均值从 `1079.1` 拉升至 **`1597.3`**（`2000.0 / 792.0 / 2000.0`），解决了窄回放池下 `V(s)` 远端对齐梯度变平的问题；但在 `DelayedCartPole(lag=2)` 上因 44 维二次特征在 12 步 beam 边缘外推发散而退化至 `394.4 / 500.0 / 284.4`，因此默认仍保持 `value_model="forest"`；全部 8 组单测 **`98/98 OK`**。
- **eval rule uses / TD 截断语义检查（2026-12-09）**：
  - `BoundaryRuleSet._score_rule` 之前会在 `predict` 时累加 `_rule_uses`，而 `System.evaluate` 也调用 `predict`，导致评估“保护”规则不被遗忘；已新增 `predict(track_uses=...)` 与 `LocalForestValue.read_only`，`evaluate` 期间关闭计数，新增 2 条回归测试；
  - `value_target="td"` 的 `has_next=False` 且 `done=False` 行会用 `V(s')` 自举到同一状态，形成 `V=r+γV` 自环；新增 `value_td_truncated="bootstrap"|"mc"`，默认保持 bootstrap，`mc` 保留截断 MC return；新增对照测试；
  - 相关单测 **`101/101 OK`**。
- **`value_td_truncated` A/B（2026-12-09）**：
  - Flappy r8（4 seeds×5 worlds，`td+terminal`）：`bootstrap` **2000/2000/2000/2000**；`mc` 1481.1（per-seed `[1678.4,1612.8,633.2,2000.0]`）；
  - CartPole（5 seeds×20 worlds，`td+terminal`）：`mc` **500 全 cap / pain 0**；`bootstrap` 448.2 / pain `.18`；
  - 结论：截断行语义在两个任务上最优解相反（Flappy 需要续接估计，CartPole 需要有限 MC）；默认暂保持 `bootstrap`，`mc` 为 opt-in；10-seed 确认进行中；
  - **10-seed CartPole 确认**：`td+terminal+mc` **`485.4`**（8/10 cap，pain `.06`）；`td+terminal+bootstrap` `458.7`（pain `.14`）；
  - **轮次依赖**：Flappy `td` r4 起步慢（730.9 vs mc 1384.0），r8 反超（bootstrap 修复后 2000×4）；固定 `rounds=4` 低估 TD，默认 `value_target="mc"` 暂不变，待自适应停止判据。
- **自适应轮次实现与验证（2026-12-09）**：
  - `SystemConfig` 新增 `adaptive_rounds / min_rounds=4 / max_rounds=8 / value_residual_threshold=.02 / value_residual_patience=2`（默认关闭）；停止判据 = 相对 Bellman 残差（按 `mean|V|` 归一，用 value 头自己的 gamma/截断语义，计算期间抑制 rule-uses）+ patience 平台 + max_rounds 封顶；
  - `System.run` / calibration `_train` / compare probe 均支持；probe 新增 `--adaptive-rounds` 等参数；
  - 验证（`td + bootstrap + terminal + adaptive 4–12`）：CartPole 5-seed **`496.0`**（4/5 cap，pain `.01`）；Flappy 4-seed **`1898.8`**（per-seed `1918/1678/2000/1998`）——同时达到两个任务的历史峰值区间；
  - 默认值未切换；切换前需补 Pendulum / DelayedCartPole 的 adaptive 验证；相关单测 **`103/103 OK`**。
- **adaptive 配方全任务验证（2026-12-09）**：
  - `td + bootstrap + terminal + adaptive 4–12`（3 seeds × 5 worlds）：CartPole **`496.0`**、Flappy **`1898.8`**、DelayedCartPole **`476.7`**（均优于 mc+blend r4）；
  - 但 Pendulum **`299.0`**（129.8/367.2/400，3 seeds 全跑满 12 轮）**回归**——截断自环在 dense-reward 力矩任务上高估 V；
  - **根因诊断（2026-12-09）**：回归不是 td 或 bootstrap，是 **`terminal` 聚合在 stabilization 任务上丢失动作区分度**（Pendulum V 场近常值，`terminal` 只看 endpoint，动作间差异被抹平）；`td + bootstrap + blend .25` 在 Pendulum **400/400/400、零死亡**；
  - **结论：`blend .25` 是正确的通用聚合；`terminal` 是部分任务的增益选项**；默认保持 `mc + blend + 固定 r4`；adaptive 推荐配方修正为 `td + bootstrap + blend .25 + adaptive`；
- **blend 版 adaptive 三任务验证（2026-12-09）——失败**：
  - `td + bootstrap + blend .25 + adaptive`（3 seeds × 5 worlds）：CartPole `478.1`（< terminal 版 496.0）、Flappy **`900.3`**（pain=1.0，低于默认 1550.4）、DelayedCartPole **`341.7`**（低于默认 394.6）；
  - `blend .25`（0.75×terminal + 0.25×mean）修 Pendulum 但毒害 Flappy / DelayedCartPole：mean 分量在 td+bootstrap 下引入误导梯度；
  - **最终结论：聚合没有通用最优——terminal 赢 3/4 任务（CartPole/Flappy/DelayedCartPole），blend 赢 Pendulum；adaptive 默认切换搁置，按任务 opt-in 不变**；
  - 机制诊断进行中：`td+boot+sum`（纯 mean）与 `mc+terminal` 对照，隔离 Flappy 回归是 mean 分量还是 td×blend 交互；机制级候选修复为 dispersion-gated aggregation（terminal 值场扁平→自动回退 mean）；
- **训练期探索机制实现（2026-12-09，待四任务验证）**：
  - 移植旧版 curiosity（PBRS 势差 `cost += w×(Φ(s₀)−Φ(s_H))`，`Φ=1/√(1+count)`，`core/arch/novelty.py`）+ 新增 decision noise（rank 加 `N(0, noise×IQR)`）；
  - 均为 opt-in（默认 0.0），仅训练期生效：`System.evaluate` 强制归零并恢复，密度只在 `collect_round` 观测；
  - 反馈完整性：探索项只进决策代价，value/risk 拟合目标仍是真实 signal，执行转移按原动作归因；
  - 测试 `tests/test_exploration_mechanisms.py` 13 条全绿（默认回归、PBRS 偏好、噪声采纳、评估归零、密度观测）；
  - **四任务验证（默认栈 + curiosity .5 + noise .3）**：CartPole `426.8`（默认 456.3，**-29.5**）；Flappy `1575.5`（+25.1）；Pendulum `400/400/400`（0）；**lag2 `497.5`（默认 394.6，+102.9，pain .07）**；
  - lag2 大幅提升推翻“探索对 lag2 不对症”——采集分布改变 replay 覆盖 → value/risk 头更好 → blend 的 mean 分量不再偏向省力路径；
  - **结论：2 正 1 中 1 轻微回退，opt-in 保留、默认栈不动**；2×2 消融（curiosity-only / noise-only）进行中。
  - **2×2 消融结果**：curiosity-only → CartPole 414.3 ❌ / Flappy **1651.1** ✅ / Pendulum 400 / lag2 **500.0** ✅；noise-only → CartPole **481.4** ✅ / Flappy 1448.8 ❌ / Pendulum **339.3** ❌ / lag2 492.5 ✅；both → 426.8 / 1575.5 / 400 / 497.5；
  - **归因：curiosity 管覆盖型（Flappy/lag2），noise 管决策型（CartPole），互相伤害对方地盘；四任务无单一最优探索配置（第 5 次确认）**；
  - 下一步：探索 × 各任务最优配方叠加验证（adaptive terminal + curiosity for Flappy/lag2；adaptive terminal + noise for CartPole），运行中。
  - **叠加验证结果**：CartPole `adaptive terminal + noise .3` → **500.0**（496→500，全满零疼痛，新最优）；Flappy `adaptive terminal + curiosity .5` → 1372.8（1898.8→1372.8，反噬）；lag2 `adaptive terminal + curiosity .5` → 458.5（476.7→458.5，轻微反噬）；Pendulum `adaptive blend + curiosity .5` → 400（中立）；
  - **最终逐任务最优表**：CartPole 500.0（adaptive terminal+noise）/ Flappy 1898.8（adaptive terminal）/ Pendulum 400（adaptive blend）/ lag2 500.0（默认栈+curiosity）；
  - **探索机制只在默认栈上有正收益，叠到 adaptive 配方上会反噬（CartPole 除外）**；无单一最优配置第 6 次确认 → held-out 选择器为最终解法。
- **诊断探针 history bug（已修）**：手动评估循环每步清零 history 且漏传 signal——lag 任务审计 outcomes 作废（17–75 步）；修复为镜像 `System.evaluate`；config 判定表（用官方 evaluate）不受影响；
- **覆盖审计（lag2，判定 H-B）**：谷区数据充足（250–400 条/桶）、V 最准（corr 0.74–0.86）、穿谷幸存者 8–14 条/系统、行为确实摆荡（|θ|>0.15 占 5–16%）——**H-B 否定，lag2 是"窗口内舒适偏置"（地平线几何）**；探索机制对 lag2 不是对症药，对 Flappy（若训练时病理）才是。
- **公平收敛协议（2026-12-09，进行中）**：
  - 收敛审计 `probes/architecture_convergence_audit.py`：30 轮上限、双判据（残差 < 0.02 且最近 3 轮验证极差 ≤ 5% cap）、阻尼（ε→0、replay 4000）、逐轮曲线；
  - **基线四任务全部收敛（r10–16）**：CartPole 500×3 / Flappy 2000/1806/2000 / Pendulum 400×3 / lag2 500×3；
  - 机制变体：**mc 在 Flappy seed0 30 轮不收敛**（osc .37）；**sum 在 lag2 收敛到坏解 118–171**；td 全任务稳定收敛；
  - **重审**：Flappy 的 blend 崩溃（900）与 Pendulum 的 terminal 回归（299）均为**截断/崩溃检查点伪影**；
  - **通用候选 `td + blend + 收敛协议`**：CartPole 500 / Flappy 2000 / Pendulum 400 / **lag2 500×3（r10–11）**——四任务全部收敛验证通过；旧默认（mc+blend r4）456.3/1550.4/400/394.6；
  - **核心接线**：`SystemConfig.convergence_validation_worlds/convergence_band/convergence_seed_base`（opt-in，双判据停止、残差平台不再单独早停）；测试 `tests/test_convergence_stopping.py` 5 条全绿；统一 3 seeds × 4 任务一致性验证运行中。
  - **50 轮单 seed 震荡审计**（`probes/architecture_oscillation_50r.py`，r10 起逐轮独立进程评测）：Pendulum 平台占比 98%（唯一一次 r49 240→r50 400 恢复）；CartPole 83%（r45 345→恢复）；lag2 76%（r12 321→恢复）；**Flappy 61%、震荡度 0.29（r27 2000→213，r38–40 长段 568/344/970）——Flappy 是真正的震荡任务**；
  - **新失效模式：收敛到塌陷平台**（Flappy seed2 r9 崩到 82 后稳定 81/82/82，双判据误判收敛）→ 增加 `convergence_min_ratio`（0.9）质量护栏 + 推荐取验证最好轮次检查点；测试增至 6 条。
- **机制地图收口（2026-12-09，修复版审计）**：
  - **决策时 vs 训练时分类**：lag2 = 决策时（同一系统 terminal 6/6 cap vs sum 1/6 cap）；Pendulum = 训练时（blend 训练系统用 terminal 评估也 400）；Flappy = 训练时（sum 训练 3/3 满 cap、terminal 2/3、blend 1/3）；
  - **lag2 覆盖复验（正确接线）**：谷区 28–156 条、V 误差 7–8（谷区 corr 0.67–0.93）、穿谷后中位存活 23–24 步、行为摆荡 12–38% → H-B 再次否定；
  - **探针接线教训**：`DelayedCartPole(lag=2)` 需 `action_space=(0,1), lag=0` 适配（env 自带延迟），双重包装会把任务变成 lag≈4 的变体；
  - 探索机制四任务验证启动（默认栈 + `curiosity_weight=0.5, decision_noise=0.3`）。
- **聚合机制矩阵收口（2026-12-09，三对照跑完）**：
  - Flappy：`td+boot+sum` **`1919.5`**（1758/2000/2000，最佳）、`td+boot+terminal` 1898.8、`blend` 900.3、`mc+terminal+adaptive` 1715.2；
  - DelayedCartPole：`sum` 242.1（pain=0.93），与 blend 341.7 / terminal 476.7 构成单调序列；
  - **Flappy 是破坏性干涉（两端点好、混合崩），lag2 是 mean 单调有毒，Pendulum 是 terminal 无信息量——三种失败模式不同构**；
  - **固定 `value_aggregation` 不可能四任务全优（第 4 次确认）**；下一步 dispersion-gated auto（per-frame 按离散度在 terminal/mean 间二选一，永不混合）。
- **信号审计（第一次，作废）**：r8 无 outcomes 版 + r12 镜像版的 outcomes（17–75 步）均因 history bug 作废；干涉假设（corr 低 + 双排除高）的第一次读数同样作废，待修复版重跑后重新判定。
- **跨任务回归验证（2026-12-09，当前 HEAD）**：
  - CartPole 5 seeds × 20 worlds：`456.3`（per-seed `[500,500,500,500,281.6]`，pain `.14`）——与修复前**完全一致**；
  - Flappy seeds 0–2 × 5 worlds：`1678.7`（per-seed `[2000,1036,2000]`，seed0/2 cap）；seed100 × 10 worlds：`1125.7`（单 run 方差）；
  - Pendulum：`400/400/400`；DelayedCartPole lag2：`394.6`（per-seed `[351.4,332.4,500]`，高于 386.4）；
  - 结论：`eval rule-uses` 与 `value_td_truncated` 修复**无任务级回归**。

---

## 历史归档索引

过时记录已原样迁出至以下只读归档文档：

| 日期 / 范围 | 归档文件 | 主要内容 |
|---|---|---|
| 2026-12-08（设计文档 2.8–2.22） | [design-diagnostic-log-2026-12-08.md](docs/archive/design-diagnostic-log-2026-12-08.md) | sum-value 时代的风险/价值诊断弧线（多被 2.23/2.24 修复推翻或吸收） |
| 2026-12-07 及更早（架构） | [TODO-continuous-control-log-2026-12-07.md](docs/archive/TODO-continuous-control-log-2026-12-07.md) | stage bridge、taxonomy P0–P2、预测状态/价值头等组件的早期实验记录 |
| LM / SSM 多 Agent 线 | [TODO-lm-ssm-board-2026-12-07.md](docs/archive/TODO-lm-ssm-board-2026-12-07.md) | 项目背景、可复用资产、LM 任务看板、S1–S5 强化计划 |
| 2026-11-24 ~ 2026-11-27 | [TODO-2026-11-27.md](docs/archive/TODO-2026-11-27.md) | Phase 1–17 阶段总结/方差树/串联主动剪枝/在线 LCB/点事件失败记忆/变物理节点变量/关系差特征/残差门控世界重拟合，及早期多视窗转移与阶段记忆基座记录 |
| 2026-11-23 | [TODO-2026-11-23.md](docs/archive/TODO-2026-11-23.md) | 方向校正、晚间更新、里程碑/阶段总结、Batch 6（图重写/规则库）、P0 time-in-state、Batch 7（B0–B1-plan）、Batch 8（6 步 executor / span / 事件线） |
| 2026-11-21 | [TODO-2026-11-21.md](docs/archive/TODO-2026-11-21.md) | 历史状态快照、Batch 4 尾项、记忆树/阶段图/多尺度历史设计稿、第二层诊断、质量门与 A/B 协议、旧 README 归档索引 |
| 2026-11-20 及更早 | [TODO-appendix-2026-11-20.md](docs/archive/TODO-appendix-2026-11-20.md) | 四子代理解剖附录（信息流/收敛/常数/文献）、死机制清单、三子代理审计整合、早期质量/泛化瓶颈与节点中心改造记录 |
