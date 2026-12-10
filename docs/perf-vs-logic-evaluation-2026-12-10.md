# 性能优化 vs 逻辑优化：评估结论（2026-12-10）

> 状态：数据已齐。性能部分收口；逻辑部分完成三 seed 50 轮；代码审查发现的 3 个高优先级问题已修复，全量 1192 条测试 OK。
> 协议：Flappy，20/50 轮，每轮 500 steps，r10 起逐轮独立进程评测 5 个固定 world；指标均为 r10 之后的逐轮 `mean_steps`。
> 干净路径：逐位一致构建器 + Numba OFF + main `.venv`；代码基线 `c9f85d1`。

---

## 0. 结论摘要

### 性能优化

| 项目 | 结论 |
|---|---|
| 逐位一致构建器 | **有效，质量中性**：3/3 seed 逐轮完全复现 y50；单次 fit 21.4s→8.47s（2.5×），端到端训练 1.1–1.8× |
| Numba 遍历 | **负向，默认关闭**：同构建器/同 venv 三 seed 对照，mean 和 cap 比例 3/3 全部下降，幅度 −5%～−48% |
| 旧向量化构建器 | **偶发结构漂移，不采用**：6 seed 配对 4 正 2 负，均值 +61.5，95% CI 含 0，符号检验 p=0.34 |
| 环境（main vs numba312） | **排除**：Numba OFF 时两者逐轮完全一致（s1 均为 1749.4） |

### 逻辑优化（gate-off boost，三 seed 50 轮）

| 项目 | 结论 |
|---|---|
| 干净 20 轮 fixed boost | s2 全面改善；s0/s1 的 mean、cap 比例明显下降，min 上升 |
| 干净 50 轮 fixed boost | s0/s1 的 mean、cap 低于 forest 且 P4 未收敛；s2 的 mean/min/P4 改善，cap 略低；1/3 改善，2/3 退化 |
| 总体判断 | 当前 fixed boost **未通过**“mean/cap/min 三项不低于 forest”的验收；更像“按基线健康度条件生效”，而非全局收敛机制 |

---

## 1. 评估边界

### 1.1 两条独立问题

1. **性能优化是否劣化质量**：只改变速度/数值路径，不应改变模型语义。
2. **今天的逻辑优化是否有效**：规则/残差修正是否在干净基线上改善震荡与收敛。

两类问题必须使用同一条性能路径比较，否则结论会被数值漂移污染。

### 1.2 为什么之前的结果不可直接比较

时间线：

```text
09:40  vk_forest_s1/s2        干净基线 1426 / 1082.7
10:07  构建器向量化
10:28  Numba 后端
13:02  boost4 s0/s1/s2        已在 fast path 上
14:47  boost50 s0             修复前代码
14:50  452dcb7 修复
15:22  streak 门
16:08  逐位一致构建器
```

- 干净 forest 20 轮基线（1426 / 1082.7）产生于性能提交之前；
- boost4/5/6、fixed、旧 boost50 全部产生于性能提交之后；
- 因此“boost vs forest”的早期对比跨了性能路径，不能作为逻辑有效性的判据。

---

## 2. 性能优化结论

### 2.1 逐位一致构建器（保留）

**实现**：只批量计算 quantile；阈值循环保留原始精确掩码求和。单元测试用 `assert_array_equal` 对比参考实现，树和预测逐位相同。

**端到端复现（vs y50）**：

| seed | y50 mean | exact mean | 逐轮一致 | 训练耗时 |
|---|---:|---:|---|---|
| s0 | 1632.7 | 1632.7 | 11/11 | 1152s → 648s（1.78×） |
| s1 | 1426.0 | 1426.0 | 11/11 | 966s → 753s（1.28×） |
| s2 | 1082.7 | 1082.7 | 11/11 | 758s → 710s（1.07×） |

**结论**：行为零变化；单次 fit 2.5×，端到端受数据收集/评测占比影响为 1.1–1.8×。这是唯一可直接默认启用的性能优化。

### 2.2 Numba 遍历（禁用）

同代码、同向量化构建器、同 `numba312` venv，仅切换 `ALGO_FOREST_NUMBA`：

| seed | OFF mean | ON mean | mean 变化 | OFF cap | ON cap |
|---|---:|---:|---:|---:|---:|
| s0 | 1657.5 | 1570.7 | −86.8（−5.2%） | 0.55 | 0.27 |
| s1 | 1749.4 | 915.3 | −834.1（−47.7%） | 0.45 | 0.00 |
| s2 | 1359.1 | 1199.3 | −159.8（−11.8%） | 0.27 | 0.09 |

- mean 和 cap 比例 **3/3 全部下降**；
- min 混合（s0/s2 略升，s1 崩溃）；
- 机制：Numba 与 numpy 的求和顺序差 ~1e-16，经 planner 的 near-tie 决策和闭环数据收集放大。

**结论**：Numba 不是质量中性优化，训练/验证默认关闭。`ALGO_FOREST_NUMBA` 不应出现在质量实验命令中。

### 2.3 旧向量化构建器（不采用）

同 venv、Numba OFF、只差构建器的 6 seed 配对：

| seed | exact mean | vec mean | diff |
|---|---:|---:|---:|
| s0 | 1632.7 | 1657.5 | +24.8 |
| s1 | 1426.0 | 1749.4 | +323.3 |
| s2 | 1082.7 | 1359.1 | +276.4 |
| s3 | 1500.1 | 1596.5 | +96.4 |
| s4 | 1533.0 | 1497.6 | −35.4 |
| s5 | 1836.1 | 1519.5 | −316.7 |

统计：

- 4 正 2 负；均值 +61.5，中位数 +60.6，标准差 232.2；
- bootstrap 95% CI **[-114.0, 220.1]**，包含 0；
- 符号检验单侧 **p=0.3438**；
- vec 在 mean 上赢 4/6，但 min 只赢 3/6，cap 只赢 3/6；
- baseline 与 diff 相关系数 **−0.84**：forest 越差越容易“提升”，forest 越好越容易被破坏。

**代码层原因**：两个构建器增益公式相同，唯一差异是 `wm[mask].sum()` vs `maskf @ wm` 的浮点求和顺序；树差异来自 near-tie 的 `argmax` 翻转，不是更好的分裂准则。

**结论**：初期 3/3 提升是运气。旧向量化构建器改变的是模型结构，不是质量；不能作为性能或质量优化采用。

### 2.4 环境隔离

| s1 配置 | mean | 说明 |
|---|---:|---|
| 干净 y50 | 1426.0 | 基线 |
| 向量化 + `numba312`，Numba OFF | 1749.4 | — |
| 向量化 + main venv，Numba OFF | 1749.4 | 与上一行逐轮完全一致 |

**结论**：1749.4 来自构建器结构变化，不是 Python/numpy 版本差异；venv 混淆排除。

---

## 3. 逻辑优化结论（gate-off boost）

### 3.1 干净 20 轮：fixed boost vs forest

配置：`value_model=boost --quality-gate off --rules-scale 0.5 --rules-confidence off --min-streak 0`。

| seed | forest mean / min / cap | boost mean / min / cap | 判定 |
|---|---|---|---|
| s0 | 1632.7 / 632 / 0.73 | 1527.9 / 873.6 / 0.09 | min↑，mean/cap↓ |
| s1 | 1426.0 / 632 / 0.27 | 1069.9 / 799.4 / 0.00 | min↑，mean/cap↓ |
| s2 | 1082.7 / 136 / 0.00 | 1695.3 / 1356.8 / 0.27 | 三项全↑ |

模式：

- boost 在三个 seed 上都抬高 min（最差情况改善）；
- 但在 forest 本来健康的 s0/s1 上压低 mean 和 cap 比例；
- 在 forest 本身很差的 s2 上大幅改善。

这说明 boost 更像“按基线健康度条件生效”，而不是全局收敛机制。

### 3.2 干净 50 轮：forest 基线

> s0 使用昨天的 y50 50 轮审计（`oscillation_50r.json`）；exact 构建器已在 20 轮 3/3 逐轮复现 y50，forest 路径的后续代码改动也被证明惰性，但 50 轮 s0 未单独重跑。s1/s2 为今天的 clean 50 轮。

| seed | 全局 mean/min/cap | P1 r11–20 | P2 r21–30 | P3 r31–40 | P4 r41–50 | P4 min |
|---|---|---|---:|---:|---:|---:|---:|
| s0 | 1668.7 / 213 / 0.59 | 1596 | 1782 | 1578 | 1685 | 1227 |
| s1 | 1598.1 / 472 / 0.46 | 1369 | 1948 | 1587 | 1448 | 472 |
| s2 | 1334.6 / 136 / 0.24 | 1105 | 1141 | 1905 | 1235 | 152 |

forest 自身在 50 轮内也没有收敛：s1/s2 的 P4 仍有 552/472、392/152 级别的深跌。因此 Q2 的判据是“boost 是否比 forest 的晚期更稳”，而不是“追上稳定 forest”。

### 3.3 干净 50 轮：fixed boost

| seed | forest 全局 mean/min/cap | boost 全局 mean/min/cap | boost P1 | P2 | P3 | P4 | P4 min |
|---|---|---|---:|---:|---:|---:|---:|
| s0 | 1668.7 / 213 / 0.59 | 1321.8 / 232 / 0.12 | 1481 | 1650 | 1012 | 1077 | 232 |
| s1 | 1598.1 / 472 / 0.46 | 1432.7 / 463 / 0.15 | 1097 | 1527 | 1790 | 1380 | 463 |
| s2 | 1334.6 / 136 / 0.24 | 1525.8 / 568 / 0.17 | 1708 | 1217 | 1605 | 1569 | 600 |

逐 seed：

- **s0**：不是慢启动后收敛，而是 r30 之后继续恶化；最后 10 轮没有一轮到 2000（r34 344、r37 680、r40 501、r45 232）。50 轮比 20 轮更差（20 轮 clean boost s0 = 1527.9）。
- **s1**：前 30 轮逐步升到 1790，但最后 10 轮又跌回 1380，r44–45 出现 568/463；P4 cap 为 0。
- **s2**：唯一整体改善的 seed：mean +191、min +432，P4 1569 vs forest 1235；但仍未消除震荡（r22–24 600/568/762，r45 600），cap 比例还略低（0.17 vs 0.24）。

### 3.4 逻辑优化判定

当前 fixed boost **未通过**验收：

- 20 轮：s0/s1 的 mean 和 cap 比例显著低于 forest；只有 s2 全面改善；
- 50 轮：s0、s1 的 mean/cap 均低于 forest，且 P4 没有收敛；s2 的 mean/min/P4 更好，但 cap 略低、仍有震荡；
- **三 seed 中只有 1 个改善，2 个退化**，不满足“无单一 seed 损伤”的通用性要求；
- 因此“拉高准入门槛换稳定”在当前全局 boost 形态上没有成立；更像“按 forest 健康度条件生效”。

> 注意：以上 50 轮使用的是 `quality_gate=off, min_streak=0`，不经过 streak/probe 准入路径，因此这些结果是 gate-off boost 的真实表现。代码审查发现的 streak/准入问题（见 3.5）影响的是 gate-on / `min_streak>0` 变体：在这些 bug 修复前，不能启动相应的门控实验，也不能用它们判断“拉高门槛”是否有效。

### 3.5 代码审查发现（高优先级）

1. **`min_streak > 0` + `quality_gate=False` 时，所有规则永久不生效。**
   - `streak` 只在 `_evidence_update()` 中更新，而该函数只在 `quality_gate=True` 时调用；
   - 复现：`quality_gate=False, min_streak=2`，连续 fit 4 轮，所有规则 `streak=0`，`predict` 方差为 0（只剩 `base_value`）；
   - 影响：计划中的 `--quality-gate off --min-streak 2/3` 实验会直接把 boost 关掉，结果无意义。

2. **`_evidence_update()` 的 removal gain 对“未激活规则”不成立。**
   - 公式 `2*w*mean(m*res) + w^2*mean(m^2)` 是“移除一个当前正在生效的规则”的 MSE 变化；
   - 但 `predict()` 已按 `min_streak` 过滤，未激活规则并不在残差里，公式里的 `w^2` 项会让任何未激活规则在平坦残差上看起来“有益”；
   - 复现：两条 `streak=0` 规则、目标全 0、预测全 0，连续两轮后 `streak` 变为 1、2，规则被错误激活并改变预测，第三轮又被清零；
   - 影响：streak 门会自发激活不需要的规则，造成周期性偏移/震荡。

3. **probe 准入否决在 `514f397` 被移除，且未在提交说明中声明。**
   - `00f9e14` 曾在生长循环里用 `probe_res` 计算 held-out 增益，低于 `min_rel_gain` 的候选会 `rejected += 1; continue`；
   - 当前 `fit()` 只在样本内生长，`last_rejected` 永远为 0；但 docstring 仍写“admitting only rules that reduce held-out probe error”；
   - `test_non_predictive_rule_rejected_on_probe` 只检查新规则 credit ≤ 0.35，不再验证“被拒绝”，测试名与实现不符；
   - 影响：新规则可以在没有任何 held-out 证据的情况下进入，违反“新规则不能损伤旧规则”的设计前提。

4. **次要问题**
   - `_evidence_update()` 在 `valid.sum() < 2` 时直接返回：只有一条规则有支持时，streak/evidence 永远不更新；
   - deadzone（quality=0）会把 streak 清零，而“缺席/无证据”按设计应保持 streak；
   - `rank_ema`、`parent_credit` 已无实际用途；`value_model="rules"` 路径忽略 `value_rules_scale` / `value_rules_confidence`。

5. **测试覆盖**
   - `tests.test_value_rules` 10/10 通过，但没有 streak 门的测试，也没有断言 `last_rejected > 0`；
   - 绿色测试不能证明 streak 逻辑正确。

### 3.6 修复状态（2026-12-10，全量 1192 OK）

已修复：

1. `min_streak` 与 `quality_gate` 解耦：`min_streak > 0` 时即使 gate off 也会创建 held-out probe 并更新 streak/evidence；不再出现“所有规则永久不生效”。
2. `_evidence_update()` 对 active / inactive 规则分别使用 removal gain / addition gain；未激活规则不会在平坦残差上自激活。
3. 恢复 probe 准入否决，`last_rejected` 真实计数；docstring 与测试同步。
4. 中性证据（deadzone）保持 streak，只有负证据清零；`valid.sum() < 2` 的提前返回改为 `not valid.any()`。
5. 旧 pickle 缺失 `min_streak` / `evidence_alpha` / `credit_step` / `min_rel_gain` 时用 `getattr` 默认值；`_rules_correction` 对 `value_rules_scale` / `value_rules_confidence` 同样兼容。
6. 新增 5 条 streak/probe/兼容性回归测试，并给原有 probe rejection 测试补上 `last_rejected > 0` 断言。

验证：

- `tests.test_value_rules` 15/15、`tests.test_architecture` 96/96，合计 111 条通过；
- **全量测试**：`python -m unittest discover -s tests -t .` → **1192 tests OK**（2026-12-10）；
- 注意：不带 `-t .` 时 discovery 会绕过 `tests/__init__.py`，出现 19 个 probe import loader errors；这是测试命令路径问题，不是代码失败；
- 现有 gate-off 50R 结果不经过这些修复路径，结论不受影响。

---

## 4. 建议

1. **先修代码，再判断逻辑机制**：
   - 让 `streak` 的更新与 `quality_gate` 解耦，或在 `min_streak > 0` 时强制 `quality_gate=True`；
   - 区分“已激活规则的移除增益”和“未激活规则的加入增益”，未激活规则不得用当前 removal 公式累积 streak；
   - 恢复 probe 准入否决（或明确删除并同步 docstring/测试），`last_rejected` 必须真实计数；
   - 补 streak 测试：K 次正证据、缺席保持、反例清零、gate off 行为、未激活规则不得自激活。
2. **默认保持 forest**；boost 继续 opt-in，不设为默认。
3. **默认启用逐位一致构建器**；Numba 保持默认关闭。
4. **旧向量化构建器不采用**，归档为“行为漂移”。
5. 修复后先重跑干净 20 轮；只有三 seed 的 mean/min/cap 都不低于 forest，才进入 50 轮。
6. 逻辑方向若继续：
   - 现有 50 轮显示“s2 改善、s0/s1 损伤”的条件模式；
   - 下一步应做**条件门控**（按 forest 的稳定性/置信度决定是否启用 boost），而不是全局 boost；
   - streak K=2/3 只有在修复上述逻辑后才值得作为门控候选。
7. 所有后续质量实验必须显式记录：构建器、Numba 状态、venv、代码 commit。

---

## 5. 实验资产

### 性能

| 内容 | 路径 |
|---|---|
| 逐位一致构建器 exact 20r | `results/exact_s0.json` / `exact_s1.json` / `exact_s2.json` |
| y50 20r 基线 | `algo-core-y50/results/y50_s0.json` / `y50_s1.json` / `y50_s2.json` |
| 旧向量化构建器 20r | `algo-core-perf/results/perf_s{0,1,2}_nonumba.json`；`builder_vec_s{3,4,5}.json` |
| 构建器配对 exact s3–5 | `results/builder_exact_s{3,4,5}.json` |
| env 隔离 s1 | `algo-core-perf/results/perf_s1_nonumba_main.json` |

### 逻辑

| 内容 | 路径 |
|---|---|
| 干净 forest 20r | `results/exact_s{0,1,2}.json` |
| 干净 fixed boost 20r | `results/clean_boost_s{0,1,2}.json` |
| 干净 forest 50r | s0: `results/oscillation_50r.json`；s1/s2: `results/clean_forest50_s{1,2}.json` |
| 干净 fixed boost 50r | `results/clean_boost50_s{0,1,2}.json` |

---

## 6. 变更记录

- 2026-12-10：建立文档；性能部分收口；逻辑部分三 seed 50 轮完成；代码审查发现 streak/准入/证据公式 3 个高优先级问题。
- 2026-12-10：修复上述 3 个问题并补回归测试；全量 1192 tests OK；README/wiki 测试命令统一为 `discover -s tests -t .`。
