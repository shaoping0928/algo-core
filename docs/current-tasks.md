# 当前任务看板

> 更新：2026-12-10。
> 技术细节与默认配置：[docs/current-status-and-config.md](current-status-and-config.md)。
> bug 审计：[docs/logic-bug-audit.md](logic-bug-audit.md)。
> 设计原则：[docs/hierarchical-state-design.md](hierarchical-state-design.md)。
> 实验进展流水：[TODO.md](../TODO.md)。

---

## 当前状态速览

| 任务 | 当前默认（mc+blend, r4） | 最优已知配方 | 状态 |
|---|---:|---:|---|
| CartPole | 456.3 | **496.0**（td+bootstrap+adaptive） | ✅ 稳定 |
| Flappy | 1550.4 | **2000×4**（td+bootstrap, r8） | ✅ 稳定 |
| Pendulum | **400/400/400** | 400（td+bootstrap 回归 299） | ⚠️ adaptive 配方回归 |
| DelayedCartPole lag2 | 394.6 | **476.7**（td+bootstrap+adaptive） | ✅ 稳定 |

**默认栈**：`value_target=mc + blend .25 + alternate cold start + gated risk .8 + 固定 r4`；全量测试 **`1153/1153 OK`**（远端合并后套件从 103 条扩到 1153 条）。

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
