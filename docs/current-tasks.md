# 当前任务看板

> 更新：2026-12-09。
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

1. [ ] **训练期探索机制四任务验证**（运行中）
   - 协议：默认栈（mc+blend, 固定 r4）+ `curiosity_weight=0.5, decision_noise=0.3`；3 seeds × 5 worlds（CartPole 5 seeds × 20 worlds）；
   - 对照：CartPole 456.3 / Flappy 1550.4 / Pendulum 400 / lag2 394.6；
   - 预期解读：lag2 无提升 = 验证诊断（决策时问题，探索不对症）；Flappy 脆弱 seed 变稳 = 机制命中；Pendulum/CartPole 无回归 = 机制安全；
   - 结果文件：`results/exploration_four_task_cross.json`、`results/exploration_cartpole.json`。

2. [ ] **机制地图应用：按失效类型分派**（已收口，待落地）
   - 决策时（lag2）→ 聚合选择（terminal）；
   - 训练时（Pendulum/Flappy）→ 探索引导（curiosity + noise）；
   - 长期由 held-out 选择器统一。

---

## 待认领

3. [ ] **held-out 配置选择器**（长期方向）
   - 每任务用少量验证 rollout 在 `value_target(mc/td) × value_td_truncated(bootstrap/mc) × value_aggregation(sum/terminal/blend) × cold_start(first/random/alternate) × adaptive(on/off)` 中自动选择；
   - 不读任务名、不加手工特征；这是"固定默认 vs 任务适应"矛盾的最终解法；
   - 验收：四任务在自动选择的配置下均不低于各自已知峰值。

4. [ ] **adaptive 默认切换决策**（**两次验证均失败，保持按任务 opt-in**）
   - Pendulum 根因已定位：`terminal` 在扁平值场上丢失动作区分度；`blend` 修 Pendulum；
   - 但 blend 三任务验证失败：CartPole 478.1（<496）、Flappy **900.3**（<1550）、DelayedCartPole **341.7**（<394.6）；
   - 聚合机制矩阵（诊断收口）：Flappy 两端点都好、混合崩（破坏性干涉）；lag2 单调（mean 有毒）；Pendulum terminal 无信息量——**三任务失败模式不同构，固定聚合不可能全优**；
   - 下一步：实现 dispersion-gated `value_aggregation="auto"`（per-frame 按候选离散度在 terminal/mean 间二选一，永不混合，无阈值变体优先），四任务验证后决定是否设为默认。

5. [ ] **`value_td_truncated` 默认值复核**（依赖 #1）
   - 若诊断表明自环 bootstrap 是 Pendulum 回归根因，考虑把默认改为 `mc` 并重验四任务；
   - 注意：`bootstrap` 是 Flappy r8 全 cap 的必要条件（mc 只有 1481）；切换需谨慎。

6. [ ] **residual value model 的支持度门控**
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
- 文档整理（历史内容归档、任务看板独立）— 本次提交

---

## 搁置 / 低优先级

- taxonomy precision 统计 oracle edges / selection 复用 validation / parent 目标不一致（`docs/logic-bug-audit.md` E-3/E-6/E-7）
- history context serve 时 zero-pad（E-8）
- `replay_size<=0` 语义（B-7）、region learning 空转（B-11）
- risk 项折扣仍用 planner gamma 而非 `pain_gamma`（A-9 部分）
- `augment_quadratic` 同时改 value/risk forest（P1-6）
