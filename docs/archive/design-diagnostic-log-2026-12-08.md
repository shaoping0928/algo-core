# 设计文档归档：2.8–2.22 诊断记录（2026-12-08，sum-value 时代）

> 本文件是 2026-12-09 整理时从 hierarchical-state-design.md 迁出的诊断弧线。
> 其中多数结论已被 2.23（value 聚合修复）与 2.24（跨任务 generic 默认）推翻或吸收；
> 存活结论见 [docs/current-status-and-config.md](../current-status-and-config.md) 与 [docs/logic-bug-audit.md](../logic-bug-audit.md)。

---

### 2.8 多 seed 闭环复核：混杂因素定位（2026-12-08）

第一轮 CartPole，10 个训练 seed × 20 个 eval world，5 workers 并行：

| 指标 | baseline | taxonomy |
|---|---:|---:|
| mean steps | 250.6 | 286.5 |
| median steps | 195.5 | 227.4 |
| pain rate | 0.830 | 0.790 |
| timeout rate | 0.170 | 0.210 |
| 每 seed 胜负 | — | 5 胜 / 5 负 / 0 平 |

配对差值：`mean +35.9`、`median -2.5`、`std 121.7`。表面上“均值有提升”，但 5/5 胜负说明并不稳定。

进一步检查发现混杂因素：

- baseline `ridge=1e-6`；
- `StateTaxonomy` 默认 `ridge=1e-4`；
- 其他设置基本一致。

把 taxonomy ridge 对齐到 `1e-6` 后，同样的 10 seeds × 20 worlds 结果：

| 指标 | baseline | taxonomy |
|---|---:|---:|
| mean steps | 250.58 | 250.37 |
| median steps | 195.5 | 195.5 |
| pain rate | 0.830 | 0.830 |
| timeout rate | 0.170 | 0.170 |
| 每 seed 胜负 | — | 0 胜 / 1 负 / 9 平 |

seed 4 的 `497.6 -> 495.4` 是唯一非平局，量级很小；其余 9 个 seed 完全一致。

共享数据诊断（`probes/architecture_taxonomy_model_diff.py`）在 seed 0 和 seed 9 上确认：

```text
ridge weights shape = (8, 5)
taxonomy weights shape = (8, 5)
max_abs_weight_diff = 0.0
max_abs_prediction_diff = 0.0
closed-loop steps: ridge == taxonomy
```

结论：

> **第一轮的“大胜/大败”不是层级机制，也不是数据量不足或层级不稳定；是 flat taxonomy 的 ridge 与 baseline 不一致，导致学到了不同的线性 world model，planner 又放大了这个差异。对齐后，flat StateTaxonomy 与 RidgeWorldModel 数学上等价。**

由于所有 seed 仍是 `tax_nodes=1`，这两轮实验都没有真正测试 parent/child 层级。但需要明确：**CartPole 保持 flat 且 one-step precision 接近 1.0，本身是合理的训练结果，不是失败**。它说明该任务可能不需要层级，而不是层级机制应该被强行触发。

后续任何 A/B 必须先对齐超参数，并确认 `tax_nodes > 1` 或至少 world model 确实不同；验证重点是“需要时能否生长”，而不是“是否一定生长”。

### 2.9 TD 风险目标初测（2026-12-08，seed 0）

`LocalForestValue(risk_target="td")` 使用终止 pain + 后继风险 bootstrapping：

```text
risk_target(s_t) = pain_t + gamma * risk(s_{t+1})
```

seed 0 / 20 eval worlds 的探索性结果：

| 配置 | mean steps | pain | timeout |
|---|---:|---:|---:|
| baseline（horizon risk） | 177.4 | 1.00 | 0.00 |
| discounted risk, gamma=.98 | 239.4 | 1.00 | 0.00 |
| TD risk, gamma=.99, td_iters=8 | 415.9 | 0.25 | 0.75 |
| TD risk, gamma=.99, td_iters=8, horizon=12 | **500.0** | 0.00 | 1.00 |
| TD risk, td_iters=16 | 102.6 | 1.00 | 0.00 |

5 个训练 seed × 20 eval worlds 复核：

| 指标 | baseline | TD risk |
|---|---:|---:|
| mean steps | 270.7 | 236.7 |
| median steps | 227.1 | 216.3 |
| min steps | 148.3 | 114.6 |
| pain rate | 0.850 | 0.740 |
| timeout rate | 0.150 | 0.260 |
| 每 seed | — | 1 胜 / 4 负 |

逐 seed：

```text
seed 0: 227.1 -> 500.0
seed 1: 221.3 -> 118.5
seed 2: 148.2 -> 114.6
seed 3: 296.4 -> 216.3
seed 4: 460.6 -> 234.2
```

结论：

- 后继价值显式进入风险 target 的方向是有效的，seed 0 可以达到 cap；
- 但 **state-only TD risk 多 seed 不稳定**，seed 0 的 500 不能代表整体；
- TD 降低了 pain rate（0.85 -> 0.74），但 mean steps 更低、timeout 更少，说明策略更保守但不会把小车带回中心；
- `td_iters=16` 出现明显退化，fitted value iteration 需要稳定化；
- 增加 `td_damping=0.5` 后，`td_iters=16` 的 5-seed 结果为 `mean=212.6, median=177.6, min=30.0, pain=.74, timeout=.26`，仍未恢复，说明单纯 damping 不能解决；
- 初步数据量扫描：2000 frames 的 3 seeds 为 `[500.0, 118.5, 114.6]`，4000 frames 为 `[169.1, 150.2, 78.2]`，8000 frames seed0 为 `91.4`；但 frames 变化同时改变 `steps_per_round` 和 replay，不能当作纯数据量结论；
- 下一步应优先做状态风险校准/函数表达和数据覆盖，而不是继续加迭代或动作条件化；
- 仍然不使用 `pain_horizon`、`precursor_weight`、boundary/doom rules 或任务边界特征。

### 2.10 action-conditioned Q_risk 初测（2026-12-08）

`LocalForestValue(risk_target="td", risk_action=True)` 学习：

```text
Q_risk(s,a) = E[ pain_t + gamma * V_risk(s_{t+1}) | s_t=s, a_t=a ]
```

planner 在最终动作排序中加入 `risk_action_weight * Q_risk(s,a)`。

5 个训练 seed × 20 eval worlds，`risk_action_weight=1000`：

| 指标 | baseline | Q_risk |
|---|---:|---:|
| mean steps | 270.7 | **310.1** |
| median | 227.1 | 197.4 |
| min | 148.3 | 164.9 |
| pain | 0.850 | **0.610** |
| timeout | 0.150 | **0.390** |
| 每 seed | — | 3 胜 / 2 负 |

逐 seed：

```text
seed 0: 227.1 -> 500.0
seed 1: 221.3 -> 190.2
seed 2: 148.2 -> 164.9
seed 3: 296.4 -> 498.0
seed 4: 460.6 -> 197.4
```

结论：

- `Q_risk` 显著降低 pain（`0.85 -> 0.61`），mean steps 提升；
- 但方差仍然很大，两个 seed 接近 cap，两个 seed 明显变差；
- `risk_action_weight` 的尺度很敏感（seed 0 上 `1/10/100` 约 `332`，`1000` 才到 `500`）；
- 需要澄清：`Q_risk(s,a)` 不是“动作本身的风险”，而是“采取动作 a 后未来状态风险的条件期望”；在确定性环境里它等于后继状态的 `V_risk(s')`；
- 因此这个结果不能证明动作有独立语义，可能只是条件分解/加权正则化的效果；
- 主机制仍应是 `V_risk(s)` + 世界模型评估后继状态；`Q_risk` 只作为可选的条件分解和计算捷径；
- 下一阶段若仍不稳定，应做 `V_risk(s)` 的 held-out 校准、后继状态覆盖和 TD 稳定化，而不是继续加大动作权重。

### 2.11 状态风险校准诊断（2026-12-08）

新增 `probes/architecture_cartpole_risk_calibration.py`：训练后在新 world 上跟随策略，记录 `risk(s)`，并计算未来终止 pain 的 AUC。

baseline（horizon risk）seed 0 / 20 worlds：

```text
episode length = 227.1
risk range = [0.0, 1.0]
mean risk   = 0.064

future pain h=1:  AUC 0.991
future pain h=5:  AUC 0.989
future pain h=10: AUC 0.985
future pain h=20: AUC 0.973

mean risk positive / negative:
  h=1:  0.926 / 0.060
  h=10: 0.732 / 0.033
  h=20: 0.542 / 0.018
```

按位置：

```text
x in [-2.4,-1.2): risk 0.173
x in [-1.2, 0.0): risk 0.000
x in [0.0, 1.2):  risk 0.000
```

TD risk（失败 policy）seed 1 / 20 worlds：

```text
episode length = 118.6
risk range = [0.366, 0.785]
mean risk  = 0.388

future pain h=1:  AUC 0.904
future pain h=5:  AUC 0.872
future pain h=10: AUC 0.841
future pain h=20: AUC 0.746

by position:
  x in [-1.2,0.0): risk 0.421
  x in [0.0,1.2):  risk 0.379
  x in [1.2,2.4):  risk 0.599
```

结论：

- baseline horizon risk 对未来 pain 的排序很强（h=20 AUC `0.973`），且风险只在左侧边界附近升高；
- TD risk 仍然有排序能力，但 **绝对风险几乎处处在 `0.37–0.42`，对比度很低**；
- 这不是“风险没学到”，而是 **风险校准/对比度不足**：planner 看到的 `max_pain/sum_pain` 在动作之间差异很小；
- 因此剩余瓶颈更可能在 **planner 如何把 risk 转成动作选择**、value 权重、risk 对比度，而不是风险监督本身；
- 需要继续看 value_weight 对照，确认 value 项是否能补偿风险对比度不足。

### 2.12 价值校准诊断（2026-12-08）

对已有轨迹直接比较 `value(s)` 与实际折扣 return：

```text
seed0 baseline (176 steps):
  V mean 29.7, return mean 36.2
  MAE 7.3, RMSE 10.4, corr 0.781

seed6 baseline (450 steps):
  V mean 32.0, return mean 44.4
  MAE 13.1, RMSE 15.6, corr 0.492
```

按位置：

```text
seed0:
  x in [-1.2, 0.0): V 36.3, return 42.5
  x in [0.0, 1.2):  V 24.3, return 48.2

seed6:
  x in [0.0, 1.2):  V 33.2, return 48.9
  x in [1.2, 2.4):  V 27.7, return 27.2
```

校准 probe（baseline seed0 / 20 worlds）也得到同样结论：

```text
mean value prediction = 28.1
mean actual return     = 39.1
MAE = 11.6, RMSE = 12.9, corr = 0.864

by position:
  x in [-2.4,-1.2): V 19.4, return 25.9
  x in [-1.2, 0.0): V 34.2, return 46.5
  x in [0.0, 1.2):  V 27.0, return 49.3
```

也就是说：**价值场系统性地低估了“中间/安全区域”的长期 return**，尤其是能把小车带回中心的状态。

`value_weight` 对照（5 seeds × 20 worlds）：

| 配置 | mean steps | median |
|---|---:|---:|
| baseline, value_weight=1e-4 | 270.7 | 227.1 |
| baseline, value_weight=0.1 | 255.0 | 215.1 |
| baseline, value_weight=0.3 | 246.6 | 190.7 |

结论：

- 单纯提高 value 权重不能修复控制，因为 value 本身对安全状态的判断偏弱；
- 风险排序已经不错（AUC 高），但 **价值判断**对“哪里更值得去”不够准；
- 当前瓶颈从“风险学习”转向 **价值函数表达/校准**；
- value head 容量对照（5 seeds × 20 worlds）：
  - `24 trees/depth 6/ensemble 3`：mean `270.7`, median `227.1`, pain `.85`；
  - `48 trees/depth 7/ensemble 3`：mean `333.9`, median `391.9`, pain `.63`, per seed `[262.9,391.9,121.9,500.0,392.9]`，3 胜 / 2 负；
  - `64 trees/depth 8/ensemble 5`：mean `267.8`, median `244.9`, pain `.82`；
- 10-seed 复核（补 seeds 5–9）：
  - baseline `mean=278.9, median=242.1`；
  - value48 `mean=292.7, median=252.5`；
  - 配对差值 `mean=+13.7`、`median=-8.1`，`4 胜 / 6 负`；
- 说明 5-seed 的 48/7 正向结果没有稳定复现；价值容量不是稳定的杠杆，单纯加树/深度不能解决；
- 下一步应转向 value target / 校准 / 特征表达（quadratic、interaction），而不是继续调容量；
- 仍然不使用任务特定状态标签或手工风险区。

### 2.13 24/6/3 vs 48/7/3 价值校准对比（2026-12-08）

5 个训练 seed，相同 20 eval worlds：

| 指标 | base 24/6/3 | value48 48/7/3 |
|---|---:|---:|
| mean value prediction | 34.90 | 36.39 |
| mean actual return | 39.73 | 40.89 |
| MAE | 7.60 | **7.03** |
| RMSE | 10.67 | **9.46** |
| corr | **0.698** | 0.629 |
| risk AUC h=20 | **0.788** | 0.655 |
| mean episode length | 270.7 | 333.9 |

逐 seed MAE：

```text
seed 0: 11.56 -> 9.07
seed 1:  6.40 -> 5.51
seed 2:  6.21 -> 4.76
seed 3:  5.73 -> 9.01
seed 4:  8.12 -> 6.78
```

结论：

- 48/7 确实降低了 MAE/RMSE（4/5 seed 更好），价值绝对值更接近 return；
- 但 **corr 下降**（0.698 -> 0.629），说明价值排序/相对差异没有更好，甚至更差；
- 同时 risk AUC 从 `0.788` 降到 `0.655`，因为当前 `n_trees/depth/ensemble` 同时改变 risk 和 value 两个 forest；
- 因此这组对比**不是纯 value 容量实验**，不能直接把控制变化归因于 value 或 planner；
- 下一步必须先分离 `value_capacity` 与 `risk_capacity`：
  - 固定 risk head 为 24/6/3，只把 value head 改成 48/7/3；
  - 再用同一个校准 probe 比较 MAE/RMSE/corr 和闭环；
  - 如果 value 更准但控制不变，才是 planner 使用问题；如果 value 排序/corr 不变，则是 forest/target 表达问题。

### 2.14 固定 risk head 的 value 容量对比（2026-12-08）

固定 risk head 为 `24/6/3`，只改变 value head：

| 指标 | value24 | value48 |
|---|---:|---:|
| MAE | 7.60 | **7.03** |
| RMSE | 10.67 | **9.46** |
| corr | **0.698** | 0.629 |
| risk AUC h=20 | 0.788 | 0.655 |
| mean episode（5 seeds） | 270.7 | 333.9 |

结论：

- 固定 risk 容量后，value48 的 MAE/RMSE 仍然更低；
- 但 corr 仍然更低，value 的**排序/相对差异**没有更好；
- risk AUC 仍会随 policy 改变，因为校准是在当前 policy 的轨迹上测的，不是固定数据；
- 因此这仍然不是纯 value 表达实验：value48 改变了训练/评估数据分布；
- 下一步必须做 **固定 replay 的 value head 对比**：同一批 transitions 上拟合 value24/value48，在 held-out episodes 上比较 MAE/RMSE/corr，再在相同 world/planner 下闭环；
- 只有固定数据下 value 更准且 corr 更高，才能进一步判断 planner 是否没有用好 value。

### 2.15 固定 replay 的 value head 对比（2026-12-08）

同一 collector replay、同一 train transitions、同一 world/risk/planner：

| 指标 | value24 | value48 |
|---|---:|---:|
| held-out MAE | 18.63 | 18.44 |
| held-out RMSE | 21.56 | 21.43 |
| held-out corr | 0.4398 | 0.4421 |
| closed-loop mean steps | 229.6 | 249.3 |
| pain | 0.84 | 0.85 |

逐 seed：

```text
seed 0: MAE 14.64 -> 14.19, steps 127.4 -> 165.0
seed 1: MAE  7.29 ->  7.01, steps 227.1 -> 303.8
seed 2: MAE  6.20 ->  6.02, steps 140.9 -> 140.7
seed 3: MAE 32.46 -> 32.27, steps 170.6 -> 169.4
seed 4: MAE 32.59 -> 32.69, steps 482.1 -> 467.8
```

结论：

- 固定数据后，48/7 的 MAE/RMSE/corr 改善都**非常小**；
- 控制变化仍是 2 胜 / 3 负，主要由 seed1 的大波动贡献；
- 说明 **value 容量不是主要杠杆**；之前的 5-seed 提升主要是 online-data/seed 方差；
- 也说明问题更可能在 **value target 或特征表达**，而不是树的数量/深度；
- 下一步应固定 replay，比较 `augment_quadratic` / interaction features / TD value target，而不是继续加容量；
- 固定 replay 的 holdout 是按 episode 切的，部分 seed 的 train rows 很少（443–1327），绝对误差偏高；后续应增加总 replay 或改用 transition-level cross-validation。

### 2.16 固定 replay 的 quadratic value 对比（2026-12-08）

在同一 collector replay 上比较：

| 指标 | value24 | value48 | value24 + quadratic |
|---|---:|---:|---:|
| held-out MAE | 18.63 | 18.44 | **18.33** |
| held-out RMSE | 21.56 | 21.43 | 21.36 |
| held-out corr | 0.4398 | **0.4421** | 0.4397 |
| closed-loop mean steps | 229.6 | **249.3** | 209.9 |
| pain | 0.84 | 0.85 | 0.96 |

逐 seed 控制：

```text
seed 0: 127.4 / 165.0 / 179.5
seed 1: 227.1 / 303.8 / 302.2
seed 2: 140.9 / 140.7 / 140.9
seed 3: 170.6 / 169.4 / 169.2
seed 4: 482.1 / 467.8 / 257.9
```

结论：

- quadratic 只带来极小的 MAE/RMSE 改善，**corr 没有改善**；
- 控制反而更差，pain 上升到 0.96，主要因为 seed4；
- 这也说明 value 的问题不是简单的“容量/交互特征不足”；
- 下一步应改 **value target**（TD/Bellman value）或 planner 的使用方式，而不是继续加特征。

### 2.17 原始架构决策诊断（2026-12-08）

新增 `probes/architecture_cartpole_decision_diagnosis.py`，直接在当前 search stack 上比较：

- planner 实际动作；
- 真实环境里每个动作 + 固定 PD continuation 的真实生存步数/return；
- 同一动作的 one-step world-model 误差。

5 个训练 seed × 20 eval worlds，1395 个采样状态：

| 指标 | 结果 |
|---|---:|
| planner 动作 vs PD-continuation best | `0.464` |
| mean regret（生存步数） | `1.23` |
| median regret | `0.00` |
| one-step world MSE | `0.000342` |

逐 seed accuracy / regret：

```text
seed 0: 0.462 / 1.32
seed 1: 0.496 / 1.03
seed 2: 0.382 / 1.46
seed 3: 0.471 / 1.01
seed 4: 0.509 / 1.30
```

结论：

- one-step world model 很准（MSE `3.4e-4`），不是世界模型问题；
- planner 动作只有约 `46%` 与 PD-continuation best 一致，但 **median regret 为 0**、mean regret 约 `1.2` 步，说明大量动作是近似的 tie，单步决策损失不大；
- 真正的失败不是“当前一步选错”，而是 **长程价值/信用判断**：当前 policy 在后续几十步内无法维持安全，value 校准又系统性低估安全/中间区域的 return；
- CartPole 当前仍是 `tax_nodes=1`，所以这不是“分层风险价值”问题，而是 flat risk/value 头 + planner 的问题；
- 下一步应优先做 **长程 value target / policy continuation 决策诊断**，而不是继续调 one-step 世界模型或风险阈值。

### 2.18 失败轨迹 autopsy：为什么进入不可恢复区、为什么失败没有反馈到阶段

对 seed0 失败轨迹做阶段统计：

```text
最长同号 x_dot 连续段: t=10..175，共 166 步
```

也就是从很早期开始，小车就持续向同一方向移动，直到死亡。  
轨迹中的风险却几乎没有变化：

```text
t=10:  x=+0.09, x_dot=-0.03, risk=0.000
t=50:  x≈0.07,  x_dot=-0.03, risk=0.000
t=90:  x=-0.23, x_dot=-0.40, risk=0.000
t=120: x=-0.44, x_dot=-0.40, risk=0.000
t=150: x=-0.67, x_dot=-0.79, risk=0.000
t=170: x=-1.84, x_dot=-0.39, risk=0.000
```

然后在同一批固定状态上，检查 4 个训练 round 后的 risk：

| 状态 | round0 | round1 | round2 | round3 |
|---|---:|---:|---:|---:|
| t=10 | 0.000 | 0.000 | 0.000 | 0.000 |
| t=50 | 0.000 | 0.000 | 0.000 | 0.000 |
| t=90 | 0.000 | 0.000 | 0.000 | 0.000 |
| t=120 | 0.000 | 0.000 | 0.000 | 0.000 |
| t=150 | 0.000 | 0.000 | 0.000 | 0.000 |
| t=170 | 0.000 | 0.000 | 0.213 | **1.000** |

同时 value 在这些状态上是变化的，例如 t=50：

```text
round0: 12.9 -> round3: 35.8
```

结论：

- 失败后，risk 只在**接近终止的最后状态**升高；
- 早期/中期持续漂移阶段的 risk 始终是 0；
- value 学到了 on-policy 的 return，但没有把“持续单向漂移”标成危险；
- 说明失败反馈没有从终止 pain 回传到整个危险阶段，也没有 stage 特征作为载体；
- 另一个 caveat：PD continuation 不是可靠的恢复 oracle（从一些近中心状态也会失败），所以精确“不可恢复点”需要 policy-continuation/更强 oracle；但“阶段单向漂移”和“risk 缺失”是明确的。

### 2.19 原始 history 是否能补足风险预测？（2026-12-08）

新增 `probes/architecture_history_risk_diagnosis.py`：不改变 learner，用原始 lagged states/actions 训练临时 probe，比较未来 terminal pain AUC。

5 seeds × 20 worlds：

| 指标 | h=10 | h=20 | h=50 |
|---|---:|---:|---:|
| current learned risk | 0.825 | 0.767 | 0.632 |
| state-only probe | **0.983** | **0.971** | **0.976** |
| history probe | 0.983 | 0.972 | 0.977 |

逐 seed 的 current risk AUC h=50：

```text
seed0 .792 / seed1 .682 / seed2 .635 / seed3 .549 / seed4 .500
```

而 state-only probe h=50：

```text
seed0 .979 / seed1 .975 / seed2 .988 / seed3 .951 / seed4 .987
```

结论很重要：

- **原始 history 几乎不增加信息**（history probe 与 state probe 差距 <0.001）；
- 当前 state 已经足以预测未来 pain（简单 ridge 在 h=50 AUC 仍约 `0.976`）；
- 真正的差距是 **learned risk head**：它只到 `0.632`，远低于同一状态上的简单 probe；
- 所以在当前 CartPole 轨迹上，问题不是“阶段特征完全没被提取”，而是 **risk 头没有学到/泛化出状态里已经存在的风险信息**；
- 可能原因：risk target（terminal/discounted、pain_horizon=1、boundary rules）、训练分布、单侧覆盖、模型表达/优化，而不是缺少 stage/history 输入；
- 下一步应做 risk target 对照：同一 state 上比较 terminal/discounted、n-step future pain、learned ridge/forest 的 AUC/校准，找出 risk 头为什么输给简单 probe。

### 2.20 risk target 对照：问题在 risk 模型，不在 target/feature（2026-12-08）

固定同一批状态和 episode split，比较：

- 当前 learned risk；
- ridge 拟合 discounted future terminal pain；
- ridge 拟合 n-step future pain。

5 seeds × 20 worlds：

| 指标 | h=10 | h=20 | h=50 |
|---|---:|---:|---:|
| current risk | 0.825 | 0.767 | 0.632 |
| ridge, discounted terminal pain | **0.980** | **0.981** | **0.974** |
| ridge, n-step future pain | 0.983 | 0.971 | 0.976 |

逐 seed h=50：

```text
seed0: current .792 / ridge_terminal .986 / ridge_nstep .979
seed1: current .682 / ridge_terminal .985 / ridge_nstep .975
seed2: current .635 / ridge_terminal .986 / ridge_nstep .988
seed3: current .549 / ridge_terminal .932 / ridge_nstep .951
seed4: current .500 / ridge_terminal .979 / ridge_nstep .987
```

结论非常明确：

- **不是 state 特征缺失**：同一 state 上 ridge 可到 `.97+`；
- **不是 risk target 不对**：只用 discounted terminal pain 的 ridge 也到 `.974`；
- **是当前 risk 模型/学习/规则没有把这个信息学出来**：
  - forest + boundary rules + `pain_horizon=1` 的当前 risk 头在 h=50 只有 `.632`；
  - seed4 当前 risk 甚至 `.500`，而同一状态 ridge 是 `.979`；
- 因此优先级应从“加 history/手工 stage 特征”转向“修 risk 模型”：
  - 用平滑的 ridge/quadratic risk head 拟合 discounted terminal pain；
  - 对比 forest/rule risk；
  - 固定 replay 校准 + 闭环验证；
  - 仍然只使用终止 pain，不加任务标签。

### 2.21 risk 模型、权重与规划消融：CartPole 上不是稳健瓶颈（2026-12-08）

#### 修正 value 头的 RNG 混淆

forest 路径的 value 树与 risk 树共用随机流，ridge 路径使用 `seed+2`，所以换 `risk_model` 会同时改变 value 头。已统一为独立的 `seed+1`：

- 同一批 replay 上，forest/linear/quadratic 的 value 预测完全一致；
- 新增回归测试 `test_forest_value_predictions_match_across_risk_models`。

注意：闭环训练时 risk 仍会通过行为策略改变后续 replay。`DiverseColdStartBehavior` 在第一轮 `fit` 后切换为围绕 planner 的 epsilon-greedy，因此 round 2–4 的数据受 risk 头/权重影响。以下比较都是**系统级**比较，不是纯 planner 消融。

#### 固定 replay 上的 risk 质量（5 seeds × 20 worlds）

用 forest planner 收集同一批 states，再让三个训练后的 risk 头在同一批 states 上打分：

> 注意：此表采集于 ridge intercept 修复和 successor-state 标签对齐之前；AUC、绝对 risk 和 seed1/4 的“恒 0”结论都需要重跑确认，不能直接作为最终数值。

| risk head | AUC h10 | h20 | h50 | 备注 |
|---|---:|---:|---:|---|
| forest | 0.775 | 0.714 | 0.617 | seed1/4 输出恒 0 |
| linear | 0.495 | 0.487 | 0.562 | 基本无效 |
| quadratic | 0.727 | 0.724 | 0.777 | 5 个 seed 均可训练 |
| ridge probe（上界） | 0.988 | 0.982 | 0.983 | 同一 states 的离线拟合 |

- forest 在 seed1/4 的所有 states 上 risk 精确为 0（mean 0、max 0），不是阈值问题；
- quadratic 是唯一在 5 个 seed 上都稳定输出风险信号的 head；
- 但即使 quadratic 也明显低于同一状态上的 ridge 上界 `.983`。

#### 闭环：5 seeds × 20 worlds（`risk_weight=100`）

| 配置 | mean steps | median | min | pain |
|---|---:|---:|---:|---:|
| forest | 260.3 | 288.6 | 117.3 | 0.85 |
| linear | 76.6 | 66.8 | 25.8 | 0.94 |
| quadratic | 336.2 | 390.4 | 149.2 | 0.49 |
| none (`risk_weight=0`) | **371.4** | **453.2** | **171.7** | **0.50** |

在默认权重 100 下，去掉 risk 项反而最好。forest 的 `pain_horizon=1` + boundary rules 在部分 seed 上失效，linear 完全不可用。

#### 权重扫描与 10-seed 复核

5 seeds：

| risk_weight | forest | quadratic |
|---:|---:|---:|
| 0.1 | 211.2 | 253.5 |
| 1 | 261.0 | 340.1 |
| 10 | 259.9 | **467.9** |
| 100 | 260.3 | 336.2 |

`quadratic@10` 的 5-seed 结果接近 cap（per-seed `430/500/497/483/429`），但 10-seed 复核没有复现：

| 配置 | mean | median | min | pain |
|---|---:|---:|---:|---:|
| none | 327.7 | 351.5 | 123.5 | 0.585 |
| quadratic@5 | 285.0 | 260.6 | 55.5 | 0.625 |
| quadratic@10 | **373.3** | **429.8** | 72.4 | **0.505** |
| quadratic@20 | 310.0 | 298.0 | 58.1 | 0.585 |

逐 seed `quadratic@10 - none`：

```text
+181 +328 +44 -3 -68 +21 +39 -125 +212 -175
mean +45.6, sd 156.0, 6W/4L
```

5-seed 的 `467.9` 主要是 seed 0–4 偏乐观；10 seeds 上方向为正但不显著。

#### 训练/评估消融：规划收益 vs 数据 co-adaptation

每个 seed 用 `quadratic@10` 训练，然后在同一系统上切换评估时的 `risk_weight`：

| 评估 risk_weight | mean | median | min | pain |
|---:|---:|---:|---:|---:|
| 0 | 359.7 | 343.1 | 150.6 | 0.595 |
| 5 | 371.6 | 402.9 | 73.1 | 0.520 |
| 10 | 373.3 | 429.8 | 72.4 | 0.505 |
| 100 | 352.2 | 442.3 | 72.9 | 0.490 |

- `eval@10 - eval@0 = +13.5`，sd `107.6`，7W/3L；
- `eval@0 - none = +32.0`，sd `152.0`，7W/3L；

即：quadratic@10 的大部分优势来自**风险引导的数据收集/共适应**，而不是评估时的 planner risk 项；两者都在噪声范围内。

#### 结论

- CartPole 的 dopamine 是稠密的每步存活奖励，return/value 已经直接编码“活得久”；risk 不是这个任务的稳健瓶颈（**2026-12-08 修正：该结论基于错误的 planner value 聚合；见 2.23，修正后 risk 是必需组件**）；
- forest risk 在部分 seed 上完全失效，quadratic 是更好的 head，但不足以稳定改善控制；
- `risk_weight=100` 明显压过 value；`@10` 在 5 seeds 上很好，但 10 seeds 不复现；
- **默认保持 `risk_model="forest"` / `risk_weight=100` 不变**；`linear`/`quadratic` 与 `risk_weight` 继续作为 opt-in 诊断面；
- 下一步应转向 value/长程规划瓶颈（在 `risk_weight=0` 下重做 value 容量、数据量、planner horizon），或换一个 terminal pain 稀疏、return 不稠密的任务来验证 risk 机制。

### 2.22 risk 根因复盘：默认实现仍是 myopic boundary detector（2026-12-08）

新增 `probes/architecture_cartpole_risk_root_cause.py`，直接打印规则、风险墙、planner cost 分解和两种 risk target。

#### 证据 1：规则只覆盖训练分布里的终态特征

默认 `forest` / `horizon` / `risk_weight=100`，seed0/1：

```text
seed0 rules: ['f2 > 0.209', 'f2 < -0.209', 'f0 < -2.399']
seed1 rules: ['f2 > 0.209', 'f2 < -0.210']
pain_forest_present: False（两个 seed）
```

`f0=x, f2=theta`。规则学到的是两侧杆角边界，以及 seed0 单侧（左）小车边界。
seed1 的失败是向右漂到 `x=2.38`、杆角很小；规则里没有右侧 x 边界，所以在 `theta=0, x_dot=0` 的 x 轴上 **risk 全为 0**。

`BoundaryRuleSet` 是“零假阳性纯合取规则”的覆盖算法：它只覆盖训练数据中观察到的正例，不负责外推到新的失败模式。训练 behavior 的失败以杆角为主，eval planner 的失败以小车慢漂为主，于是规则对后者完全沉默。

#### 证据 2：target 有 lead time，默认 head 把它丢掉了

同一条 seed1 失败轨迹：

| t | x | risk | 1-step target | discounted target |
|---:|---:|---:|---:|---:|
| 10 | -0.08 | 0.00 | 0.00 | **0.19** |
| 50 | 0.38 | 0.00 | 0.00 | **0.28** |
| 120 | 1.28 | 0.00 | 0.00 | **0.58** |
| 150 | 1.95 | 0.00 | 0.00 | **0.78** |
| 175 | 2.38 | 0.00 | 1.00 | 1.00 |

默认 forest target 是：

```python
end = min(n, idx + self.pain_horizon)
pains_out.append(max(pains[idx:end]))   # pain_horizon=1
```

它只在进入终点的最后一步为 1。`discounted_out` 早已存在，但只被 opt-in 的 ridge / `discounted_pain` 使用。

#### 证据 3：planner 把风险变成硬约束

同一 seed0 失败轨迹 t=279：

```text
risk_term = 954.17
value_term = 2.22
risk_value_ratio = 430.7
```

planner cost：

```python
risk_weight * (cand_max_pain + sum_pain_weight * cand_sum_pain)
- value_weight * cand_sum_val
```

`risk_weight=100`、`value_weight=0.01`，风险项系数是 value 的 10^4 倍；`max_pain` 是 rollout 内最坏值。
risk head 拟合的是 discounted terminal pain（期望值），planner 却用 `max_pain` 做 minimax 硬约束——**目标函数不一致**。

#### 证据 4：只换 discounted target 也不够

`forest` + `risk_target="discounted_pain"`（无规则，pain forest 存在）seed0：

```text
risk_wall: x=-2.5 → 0.89, x=0 → 0.775, x=+2.5 → 0.76
trajectory: t=10 risk=0.775, t=50 0.429, t=150 0.576
```

risk 不再恒 0，但中心也高、左右不对称。原因是训练 replay 的失败率很高，discounted pain 的**条件均值在几乎所有状态都高**；模型学到的是“这个 policy 下平均会失败”，不是“当前状态离不可恢复有多远”。
seed1 在这个配置下 20 个 eval world 都没有失败轨迹，可能是高风险让 planner 变得保守，但这不是可解释的风险梯度。

#### 证据 5：ridge risk head 缺少 intercept（已修）

`_risk_design` 标准化后均值为 0，但 solve 没有 bias；预测在均值状态恒为 0，而 discounted target 均值 >0。
AUC 在 clip 前排序不变；但 bias 会把分数推入 `[0,1]` 的 clip 边界，实际 AUC 可能改变——这解释了 quadratic head risk range 经常只有 0–0.5、需要 `risk_weight=10` 才有效。
已改为中心化 target + 加回 `_risk_bias`，并新增测试；之前的 quadratic 权重结论需要用修复后的 head 重新验证。

#### 根因总结

1. **目标层**：默认用 1-step hazard（`pain_horizon=1`）而不是 discounted future pain；前者没有 lead time。
2. **模型层**：规则存在时完全不训练 pain forest（`need_p_trees=False`），规则没覆盖就返回精确 0；没有 fallback。
3. **决策层**：`max_pain` + `risk_weight=100` vs `value_weight=0.01`，把期望风险变成硬 veto；绝对 risk 的 policy-dependent base rate 被放大。
4. **数据/理论层**：risk 是 policy-dependent value，不是 state-intrinsic hazard；训练 behavior 与 eval planner 的失败模式不同，纯规则无法外推；CartPole 的稠密 dopamine 又让 value 已经编码存活。三层错配叠加，导致“risk 要么为 0（太晚），要么处处高（太泛）”。

#### 修复方向

- **A. 禁止静默零风险**：规则存在时仍训练 pain forest，并在预测时与规则组合（fallback 或 max），不让 `_pain_packed=None`。
- **B. 默认改用 discounted terminal pain**：移除 `pain_horizon=1` 作为默认核心机制；至少让 `effective_risk_target` 显式可见，不再让 ridge 配置静默忽略 `risk_target`。
- **C. 对齐 planner 聚合**：用 `sum_pain`（期望）而不是 `max_pain` 作为梯度项；`max_pain` 只做校准后的 veto，不用 100 倍权重。
- **D. 中心化风险**：用相对风险/基线校准，去掉 policy-dependent base rate；绝对 risk 不能直接当 cost。
- **E. 重新验证**：intercept 修复后重跑 fixed replay AUC/校准和 `risk_weight` 扫描；之前的 quadratic@10 结论暂时视为“biased head 下的结果”。

