# 层级状态与精确转移：设计、现状与改造方案（2026-12-07）

这份文档把三件事放在一起：

1. 当前已经完成的工作和可复现结果；
2. 刚刚明确的层级状态设计原则；
3. 据此给出的下一阶段改造方案。

目标仍然是任务无关、自监督、默认栈不接线；新机制全部 opt-in。

---

## 1. 设计原则

### 1.1 状态转移必须小而精

每个状态转移应是一个局部对象：

```text
T_e: local_features(src_state, action) -> local_features(dst_state)
```

要求：

- 输入/输出维度不需要多；
- 但精度/关联度必须高：高 R²、低残差、条件分布集中；
- 每个 edge 有自己的 support 和 precision；
- 不用一个全局高维模型拟合所有转移。

如果一个转移需要很多维度、精度仍低，通常说明：

- 当前“状态”不是真状态；
- 该转移应拆成更具体的子状态；
- 或当前特征提取不对。

因此 **precision 是状态拆分/合并的判据**，不是维度大小。

### 1.2 父子阶段是约束细化，不是特征裁剪

父子关系类似名词分类：

```text
parent: 鸟
child:  麻雀 = 鸟 + 更多约束（小、棕色、城市常见……）
```

- 子阶段是父阶段的更具体状态，约束更多；
- 父阶段不是子阶段的“少数特征维度”；
- 父阶段可以从多个子阶段提取共享/稳定特征，并继续提取更深层特征；
- 子阶段可能只关注局部表层特征和少数深层特征，不需要关心父阶段的深层抽象。

结论：

> 约束层级是“父约束更少、子约束更多”；  
> 特征层级不一定“父是子的子集”，父可以有子没有的深层特征。

### 1.3 特征提取是逐层静态抽象

每个节点有自己的静态特征提取器：

```text
child:  φ_child(x) = 局部表层特征 + 少数深层特征
parent: φ_parent(x) = g(多个 child 的稳定特征) + 可能的更深层特征
```

- child 的静态特征只覆盖它相关的局部结构；
- parent 不直接重复 child 的所有特征，而是从多个 child 的稳定特征中提取共性；
- parent 可以继续深挖，得到 child 层面没有的深层次特征；
- 特征维度不是固定目标，可能变多、变少或重组。

这更像一个递归的静态特征抽象树/DAG，而不是全局 feature bank + 降维。

### 1.4 自监督与默认栈约束

- 训练目标只来自流数据和世界模型反馈，不使用人工标签；
- `dopamine/pain/done` 若存在，是观测反馈，不是人工标注；
- history、event、value、risk 都必须自生成目标；
- 所有新机制 opt-in；默认 `stage_search=False`；
- planner 接线必须经过离线多 split、跨任务和闭环 A/B 门槛。

### 1.5 层级是可生长的选项，不是任务要求

层级不是必须出现的结构，而是假设空间的一部分：

- 系统从 flat 根节点开始；
- 只有当 held-out 自监督证据显示拆分有稳定增益时才生长；
- 如果 flat 已经足够精确，保持 flat 是**正确的训练结果**，不是缺陷；
- 生长门控应使用：
  - held-out one-step / rollout error 改善；
  - value/risk 或动作选择的可验证改善；
  - 子节点 support 足够；
  - 拆分在不同 split/seed 上稳定；
- 拆分后如果 support 不足或 held-out 增益消失，应允许合并/剪枝；
- 评价体系不能以节点数、深度或“是否分层”为目标，而要看预测精度、控制收益和 support。

因此本文后续的“必要性审计”同时包含：

```text
negative control: flat 已足够 -> 应该保持 flat
positive control: flat 不足 -> 应该自监督生长
```

### 1.6 风险只能从终止 pain 自监督学习

环境只在失败/死亡瞬间给出 pain；不能手工标注：

- “离边界还有多远”；
- “多少步后会失败”；
- “哪些状态应该害怕”。

风险必须是**从终止 pain 反传出来的预测**：

```text
risk(s)   = E[ sum_k gamma^k * pain_{t+k} | s_t = s ]
risk(s,a) = E[ sum_k gamma^k * pain_{t+k} | s_t = s, a_t = a ]
```

其中 `pain` 只在终止时刻为 1，其余时刻为 0。训练时用轨迹上的折扣 return-to-go 或 TD 目标，让模型自己学到“接近危险区域时风险升高”。

`pain_horizon`、`precursor_weight`、手工边界距离、手工“危险区”标签都不能作为核心机制；它们只能作为 baseline/diagnostic。任何任务特定的 boundary feature/label 不得进入 core。

验收时要检查：

- 风险是否只由终止 pain 监督；
- risk 是否随经验增加而提前升高；
- 是否没有使用任务名、边界距离、手工危险区等标注。

### 1.7 价值是当前与未来的递归量

价值不是“当前状态的局部分数”，而是当前和未来回报的折扣和。后继状态的价值必须影响当前状态的价值：

```text
V(s_t)       = E[ r_t + gamma * V(s_{t+1}) ]
Q(s_t, a_t)  = E[ r_t + gamma * V(s_{t+1}) ]
```

风险也是价值的一部分，满足同样的递归：

```text
Risk(s_t)      = E[ pain_t + gamma * Risk(s_{t+1}) ]
Q_risk(s_t,a_t)= E[ pain_t + gamma * Risk(s_{t+1}) ]
```

其中 `pain_t` 只在终止时刻非零，其余时刻由后继价值反传。

### 1.8 动作没有独立风险；Q_risk 只是状态风险的条件分解

风险属于状态和轨迹，不属于动作本身。动作只是选择后继状态分布：

```text
V_risk(s) = E[ future pain | s, policy ]
Q_risk(s,a) = E[ future pain | s, a, policy ]
           = pain(s,a) + gamma * sum_s' P(s'|s,a) * V_risk(s')
```

因此：

- `Q_risk(s,a)` 不是“动作的风险”，而是“在状态 s 采取动作 a 后，未来状态风险的条件期望”；
- 在确定性环境里，`Q_risk(s,a) = pain(s,a) + gamma * V_risk(s')`，动作只是索引到后继状态；
- 动作 one-hot 不是语义特征，不能把动作当成有独立风险/价值的实体；
- 主机制应优先学习 `V_risk(s)`，再用世界模型预测每个动作的后继状态并评估 `V_risk(s')`；
- `Q_risk` 只能作为条件分解/计算捷径，不能替代状态风险本身。

因此：

- 终止 pain 是边界条件，不是每个状态的手工标签；
- 前序状态获得风险，是因为它们的后继价值中包含风险；
- risk 和 return 可以是两个价值头，也可以合成一个带风险权重的标量价值，但都必须满足 Bellman 递归；
- 层级关系中，父状态价值应能由子状态价值聚合/抽象，父转移的目标也应包含后继价值；
- 不能用“当前 pain 是否为 1”代替价值，也不能只拟合终止回报而忽略后继状态的价值。

---

## 2. 当前进度

截至提交 `1a9bf30`（2026-12-08），本地 `main` 与 origin 同步。默认栈未接新组件；远端已完成 StateTaxonomy P0–P2，本文档在 2.7 补充实现与验证状态。

### 2.1 界限质量与 gap=2 refractory

- 12000 帧、508 episodes、835 cuts、288 transitions；
- 只有 151/508 局产生 transition；
- segment 长度中位数 4，31.5% ≤2，57.6% ≤5；
- 10.7% cut 在 2 步内被反向信号撤销；
- 20/288 transition 跨过被丢弃的短段。

opt-in `StageBridge(min_cut_gap=2)`：

| 指标 | gap=1 | gap=2 |
|---|---:|---:|
| cuts | 835 | 793 |
| transitions | 288 | 292 |
| skipped transitions | 20 | 0 |
| raw `state` | 0.3071 | **0.2461** |
| raw `+action` | 0.2806 | **0.2254** |
| raw `+source stage` | 0.2454 | **0.1923** |

默认仍是 `min_cut_gap=1`，不改变历史行为。

### 2.2 基础转移精度

| 指标 | gap=1 | gap=2 |
|---|---:|---:|
| universal basis `+action` | 0.1820 ± 0.0667 | **0.1305 ± 0.0325** |
| universal basis `+source stage` | 0.1714 ± 0.0641 | **0.1246 ± 0.0304** |
| view1 | 0.635 | **0.394** |

单次 split 的 `0.1316` 比 10-split 均值低约 0.75σ，不能作为稳定结论。

### 2.3 Flappy 长程状态审计

完整 6D 观测的线性一步模型，teacher action rollout：

| horizon | support | rollout NMSE |
|---:|---:|---:|
| 1 | 45813 | 0.0000 |
| 5 | 37653 | 0.0000 |
| 10 | 28271 | 0.0000 |
| 20 | 17534 | 0.000001 |
| 40 | 5820 | 0.000007 |

- 5D PCA 已足够保留 h=40，4D 开始损失，3D 不够；
- view1（vy）是长程状态核心；view2/4 在此步长冗余；
- stage 层只学到 4 条局部 regime edge、1 个 stage、0 个 validated factor；
- 结论：Flappy 长程 dynamics 可学，瓶颈是高层表示是否 Markov-sufficient，不是数据量。

### 2.4 通用组件

已完成：

- `PredictiveState`：通用多 horizon 压缩，模式/维数由 held-out error 选择；
- `HistoryContext` / `ContextualPredictiveState`：自动 history/event 消融；
- `OutcomeHead`：自监督 value/risk，支持 linear/quadratic；
- `EventContext`：可选 event/time-since/interactions。

跨任务验证：

| 模块 | 结果 |
|---|---|
| history | Flappy 自动选 no history；DelayedCartPole 选 `[1,2]`，h20 `2.3092→0.0036`；PartialCartPole 短 horizon 大幅改善，h20 仍 compounding |
| event | synthetic regime 选 events，h20 `1.1148→0.0021`；Flappy 自动拒绝 stage cuts，保持 h20 `0` |
| value/risk（10-split quadratic） | Flappy `0.4766`、CartPole `0.6511`、DelayedCartPole `0.7034`、PartialCartPole `0.7281`，均优于 mean `1.0`；risk h1 AUC `0.925–0.953`，h20 `0.562–0.837` |

### 2.5 闭环状态

greedy one-step value/risk-guided Flappy：

```text
value/risk policy: 25.0 frames（所有 risk weight）
zero policy:       25.0 frames
random:            11.9 frames
scripted:          74.6 frames
```

离线 value/risk 精度改善没有转化为闭环控制能力；一步 value 无法体现 flap 的长期收益。

### 2.6 测试与状态

- StateTaxonomy 11/11 测试通过；连同 predictive state、history、event、outcome、search stack 共 54/54 通过；
- 默认栈不变；
- 本地与 origin 已同步；直连 SSH 不稳定时可用本地 7897 的 SOCKS5 + `connect.exe -S` 完成 fetch。

### 2.7 StateTaxonomy P0–P2 实现状态（2026-12-08）

远端提交：

| 提交 | 内容 |
|---|---|
| `d85d815` | P0：`Constraint`、`FeatureSpec`、`EdgeModel`、`StateNode`、`PrecisionReport`、`StateTaxonomy` |
| `11f900d` | P1：precision-first 自动递归拆分 |
| `3c0759b` | P2：父节点稳定特征 + 深层特征 ablation |
| `b25e38a` | 跨任务 smoke + 测试 |
| `1a9bf30` | 显式 `next_states`、`refit_full`、精确 `support` |

本地在此基础上补了四点：

1. **严格的 child 边界**
   - `Constraint` 支持 `< / <= / > / >=`；
   - `negated()` 使用严格补集，例如 `<= t` 的补集是 `> t`；
   - 左右 child 不再在阈值点重叠。

2. **source / parent 模型进入真实预测路径**
   - 每个叶子节点存储 `source_model`：`[phi_leaf, action, 1] -> phi_leaf(next)`；
   - 每个内部节点存储 `parent_model`：父特征（含 stable/deep）上的局部转移；
   - `predict()` 现在使用 source model，而不是按 support 选一条 dst edge；
   - `predict_state()` / `predict_batch()` 把节点特征映射回完整状态向量；
   - `predict_parent()` 暴露父层转移预测；
   - parent deep features 不再只是 diagnostic。

3. **可复现的闭环 A/B probe**
   - 新增 `core/arch/taxonomy_world.py` 的 `TaxonomyWorldModel`；
   - 新增 `probes/architecture_state_taxonomy_closed_loop.py`；
   - 支持 `--workers` 并行多个训练 seed；
   - 只替换 search stack 的 world model，planner/value/config 保持不变；
   - smoke 结果：Flappy `72/72`、Pendulum `500/500` 与 baseline 持平；
   - CartPole 3 seeds × 10 worlds 探索性结果：taxonomy `310.2` vs baseline `171.9` mean steps，pain `0.633` vs `1.000`，timeout `0.367` vs `0`（后续 10-seed 复核未稳定复现，见 2.8）；
   - 多 seed 并行命令：`python -m probes.architecture_state_taxonomy_closed_loop --task cartpole --train-seeds 10 --eval-worlds 20 --workers 5`。

4. **held-out 诊断更严格**
   - edge summary 增加 `held_out` / `eval_count`；
   - `require_held_out=True` 时只有验证样本足够（`min_eval_count`）的 edge 才算 retained；
   - `val_fraction=0` 不再被误标为 held-out。

当前验证数值：

```text
合成 switching system:
  nodes=3, weighted_precision 0.1924 -> 0.9992, 4/4 retained
  source models 1.0000 / 0.9978
  parent model 0.3435 (stable+deep)

Flappy:        nodes=1, sup=3902, precision=0.9846
CartPole:      nodes=1, precision=1.0000
DelayedCartPole(lag=2): nodes=1, precision=0.9988
Pendulum:      nodes=1, precision=1.0000
```

仍需注意：真实任务仍然全部停在根节点，`parent_model` 还没有接入默认 planner；CartPole 的闭环差异需要更多 seed 复核，不能只凭单次 20-world 结果选机制。


### 2.8–2.22 诊断记录（已归档）

2026-12-08 的风险/价值诊断弧线（sum-value 时代的结论，多数已被 2.23/2.24 的修复推翻或吸收）已迁出至
[docs/archive/design-diagnostic-log-2026-12-08.md](docs/archive/design-diagnostic-log-2026-12-08.md)。
存活结论：value 聚合 bug 与 terminal/blend 修复（2.23）、跨任务 generic 默认（2.24）、
以及 [docs/logic-bug-audit.md](logic-bug-audit.md) 与 [docs/current-status-and-config.md](current-status-and-config.md)。

### 2.23 planner value 聚合 bug：terminal bootstrap 修复（2026-12-08）

#### 问题

`SequenceSearchPlanner` 的 value 项是：

```python
cand_sum_val += disc * v   # v = V(cand_state)
```

对确定性轨迹，`Σ_t γ^t V(s_t)` 等价于 `Σ_k (k+1) γ^k r_k`：每个 reward 被之前所有状态重复计一次，越晚的 reward 权重越大。
这不是 return，也不是 terminal bootstrap；它会奖励“延迟 reward”，在 CartPole 上把 planner 推向错误动作。

#### 修复

新增 `value_aggregation`：

```python
value_aggregation="sum"       # legacy
value_aggregation="terminal"  # disc^H * V(s_H)
```

`terminal` 现在是默认值；`sum` 保留为 opt-in 诊断。

#### A/B（5 seeds × 20 worlds，forest/horizon/risk_weight=100）

| value 聚合 | mean | median | min | pain | per-seed |
|---|---:|---:|---:|---:|---|
| `sum`（旧） | 303.1 | 277.1 | 185.6 | 0.74 | 185.6 / 500 / 308 / 244.9 / 277.2 |
| `terminal`（新） | **474.5** | **500.0** | **385.6** | **0.10** | 487.0 / 500 / 500 / 500 / 385.7 |

只改 value 聚合，risk 配置完全不变（forest/horizon/100），CartPole 从 303 步、pain .74 提升到 474.5 步、pain .10。

同时对照了 theory-aligned risk 配置（forest/discounted/sum/risk_weight=1/terminal）：5-seed 268.6，反而更差。
说明当前 CartPole 的主要缺口是 **planner value 目标错误**，不是 risk target/权重；risk 默认保持 forest/horizon/100。

#### 影响

- 之前所有 value 容量、value_weight、quadratic value 的闭环结论都建立在错误 value 项上，需要重跑；
- `risk_weight=0` 的对照也需要用 terminal 重跑，才能判断 risk 是否真的有用；
- 10-seed 复确认在跑。

#### Risk 消融（terminal value 下）

| 配置 | seeds | mean | median | min | pain |
|---|---:|---:|---:|---:|---:|
| terminal + risk（forest/horizon/100） | 5 | **474.5** | **500.0** | **385.6** | **0.10** |
| terminal + risk（forest/horizon/100） | 10 | **444.8** | **463.5** | **333.6** | **0.23** |
| terminal + no risk | 10 | 139.8 | 101.8 | 22.9 | 0.86 |
| sum + no risk（旧默认） | 10 | 327.7 | 351.5 | 123.5 | 0.585 |
| sum + risk（旧默认） | 5 | 303.1 | 277.1 | 185.6 | 0.74 |

`risk_stat` 对照（forest/horizon/terminal，5 seeds）：

| risk_stat / weight | mean | median | min | pain |
|---|---:|---:|---:|---:|
| `max_plus_sum` / 100（默认） | **474.5** | **500.0** | **385.6** | **0.10** |
| `sum` / 1 | 459.6 | 481.5 | 361.1 | 0.17 |
| `sum` / 10 | 448.2 | 500.0 | 353.9 | 0.20 |

`sum` 的理论语义更干净（期望风险，不是最坏值），但 5-seed 上没有超过默认 `max_plus_sum`；暂不替换默认，保留 opt-in。

结论发生反转：

- **正确 value 聚合下，risk 是必需的**：去掉 risk 后 10-seed 从 444.8 掉到 139.8，pain .23 → .86；
- 之前的 `none`（sum value、risk=0）有 327.7，是因为错误的 value-sum 本身提供了一种粗糙的“累积价值”信号，掩盖了 risk 的作用；
- 当前默认 `forest + horizon + risk_weight=100 + terminal value` 在 10 seeds 上 mean 444.8 / median 463.5 / min 333.6 / pain .23，是 CartPole 上第一个稳定接近 cap 的组合；
- 之前“CartPole 上 risk 不是稳健瓶颈”的结论（2.21）应修正为：**在错误的 value 聚合下，risk 的效果无法被正确归因；修正 value 后 risk 是关键组件。**

#### 修正后的默认

- `value_aggregation="terminal"`：默认（本次修复）；
- `risk_model="forest"`、`risk_target="horizon"`、`risk_weight=100`：暂时保持；
- discounted/ridge risk 与 `risk_stat="sum"` 仍是 opt-in，需要重新做 A/B；当前 5-seed 证据不支持替换默认 risk。

### 2.24 跨任务回归：generic blend + alternate + gated（2026-12-08）

核心修复后做 Flappy / Pendulum / DelayedCartPole 回归，发现 Flappy 对三个改动敏感：

1. **value 聚合**：`terminal` 对 CartPole 好，对 Flappy 很差；
2. **cold start**：固定偏向 action 0（旧）比对称随机对 Flappy 好，但会造成单侧数据；
3. **risk combine**：`max(rule, forest)` 会覆盖 Flappy 管道规则；`rules_only` 恢复大部分性能。

Flappy seed100 消融（`sum/h8/v1e-4`，10 worlds）：

| 配置 | mean frames |
|---|---:|
| random + fallback risk | 332 |
| first + fallback risk | 986 |
| random + rules_only | 795 |
| first + rules_only（旧基线口径） | 1421 |
| **alternate + gated .8** | **1429** |
| alternate + rules_only | 1307 |
| terminal + alternate + gated .8 | 177 |
| blend .25 + alternate + gated .8 | 1301 |

CartPole 5-seed（20 worlds）：

| 配置 | mean | median | pain |
|---|---:|---:|---:|
| terminal + random + fallback | 485.7 | 500 | .08 |
| terminal + alternate + rules_only | 480.0 | 500 | .06 |
| terminal + alternate + gated .8 | 480.0 | 500 | .06 |
| **blend .25 + alternate + gated .8** | **456.3** | **500** | **.14** |

跨任务默认改为：

```text
value_aggregation = "blend"
value_blend       = 0.25
cold_start_mode   = "alternate"
risk_combine      = "gated"
risk_forest_threshold = 0.8
```

结果：

- CartPole 只比 terminal 低约 30 步，10-seed terminal 为 459.8；
- Flappy 从 collapse（177–332）恢复；generic 默认在 seeds 0–2 上 mean **1550.4** / median **1847.2** / min 828.8 / per-seed `[1975.3, 828.8, 1847.2]`，seed0 接近 cap；
- Pendulum lag0 为 **400/400**（3 seeds）；
- DelayedCartPole lag2 为 **386.4**（3 seeds，per-seed `[376.5, 282.7, 500.0]`）。

Flappy 的旧归档 2000 是单个 seed100；generic 在同一 seed 上是 1301–1429，但在 seeds 0–2 上均值 1550、seed0 1975。
因此当前证据支持：**generic 默认没有任务级失效，主要是 Flappy 的 seed 方差和旧单 seed 基线不可比。**
若某任务明确需要旧行为，仍可 opt-in `value_aggregation="sum"` / `risk_combine="rules_only"`。

## 3. 与目标设计的差距

P0–P2 已经补上了数据模型、precision 拆分、source/parent 局部模型和父层 deep ablation，但距离完整目标仍有四个差距：

1. **真实任务目前保持 flat；这是有效结果，但自适应生长还未被验证**
   - 合成 switching system 能拆到 `nodes=3`；
   - Flappy / CartPole / DelayedCartPole / Pendulum 停在 `nodes=1`，且根节点精度已经很高；
   - 这说明这些任务可能确实不需要层级，保持 flat 是合理的；
   - 尚未验证的是：当任务需要层级时，系统能否从数据中自监督生长，而不是靠手工设计。

2. **逐节点静态特征仍不完整**
   - 父节点已有 stable + deep 特征；
   - 叶子节点仍继承全局根特征，没有“只提取局部表层和少数深层”的 child 特征选择；
   - 约束目前只作用于原始状态列，还不能直接作用于父节点稳定特征。

3. **per-edge 结构仍偏向 source 侧**
   - leaf→leaf edge、source model、parent model 都已存在；
   - 但 destination 由低层 assignment 决定，没有真正的 destination taxonomy / 联合 edge 学习；
   - edge 还共享同一个动作 one-hot，没有 per-edge 动作子集选择。

4. **parent 还没有进入默认决策**
   - `parent_model` 现在可以预测父层特征，但 planner 仍然只使用 leaf→full-state 的 source model；
   - parent/child 约束一致性和 parent 预测对控制的增益还没有闭环验收。

---

## 4. 改造方案

### 4.1 形式化

```text
Node n:
  C_n            约束集合（越往下越多）
  φ_n(x)         静态特征提取器（局部表层 + 深层）
  E_n            该节点的转移边

Edge e = (n -> m):
  z_e = ψ_e(φ_n(x), a)
  T_e: z_e -> φ_m(x')
  precision_e     高关联度 / 低残差 / 条件分布集中
  support_e       足够样本
```

父子关系：

```text
child c ⊂ parent p:
  C_c = C_p ∧ ΔC_c          # 子阶段约束更多
  φ_c 不一定 ⊂ φ_p          # 特征不是简单子集
  φ_p = g({stable(φ_c)}, deep_p)
```

### 4.2 节点与边

节点保存：

- 约束集合 `C_n`；
- 静态特征提取器 `φ_n`；
- 子节点/父节点关系；
- 局部转移边集合；
- support/precision 诊断。

边保存：

- 源/目标节点；
- 局部特征选择 `ψ_e`；
- 小模型 `T_e`；
- precision（R²/相关/残差/条件熵）；
- support；
- 是否需要继续拆分。

### 4.3 拆分/合并判据

拆分：

- 某条 edge 的 precision 低；
- 或同一节点下转移异质性强；
- 或 child 约束能显著提高局部精度。

合并/抽象：

- 多个 child 的转移稳定且共享特征；
- parent 特征能覆盖 child 的稳定部分；
- 合并后 precision 不明显下降。

原则：**先保证每个 child 转移小而精，再抽象 parent；不要为了降维提前合并。**

### 4.4 逐层静态特征提取

child：

- 只从与自己相关的表层特征和少数深层特征中静态提取；
- 不需要覆盖父阶段的全部信息；
- 目标是让 child 内部转移精度高。

parent：

- 从多个 child 的稳定特征中提取共性；
- 允许继续深挖出 child 没有的深层特征；
- 用 parent-child 约束一致性检查；
- 用 ablation 验证 parent 深层特征确实带来额外预测力。

### 4.5 转移模型

- 每条 edge 一个小的局部模型；
- parent 转移可以是 child 转移的边缘化/聚合，或 parent 特征上的独立局部模型；
- 不再使用一个全局高维回归覆盖所有转移；
- action/event/duration 作为可选局部输入，由验证选择。

### 4.6 评估

必须从全局 NMSE 转向：

1. **per-edge precision**：R²/相关、残差、条件分布集中度；
2. **support**：低 support edge 不参与机制比较；
3. **parent-child consistency**：child 必须满足 parent 约束；
4. **parent feature ablation**：去掉 parent 深层特征后精度是否下降；
5. **跨任务**：至少两个任务上不退化；
6. **闭环 A/B**：value/risk/planner 只在闭环不劣于 baseline 时接线。

---

## 5. 实施阶段

### P0：taxonomy 数据模型 + precision 审计（已完成）

- `Constraint` / `FeatureSpec` / `EdgeModel` / `StateNode` / `PrecisionReport` / `StateTaxonomy`；
- 按 held-out episode 输出 per-edge `precision / support / rmse / corr`；
- 支持显式 `next_states`、`refit_full`、精确 `support`；
- 验收：合成系统可拆分；Flappy/CartPole/Pendulum 根节点单步精度 `0.985–1.000`。

### P1：precision-first 拆分/合并（已完成拆分）

- 训练集分位点生成通用阈值约束；
- 子支持度 ≥ `min_support`、加权 precision 增益 ≥ `min_gain` 才拆分；
- 合成 switching system：`0.1924 → 0.9992`；
- 合并/抽象仍是基础版；真实任务未触发拆分。

### P2：parent 静态特征再提取（已完成基础版）

- parent 从 child 稳定特征中提取共性；
- 允许 `prod / diff / sq` 深层特征；
- deep feature ablation 通过；
- `parent_model` 已把父层特征用于局部转移预测；
- 合成系统父层 deep gain `+0.1189`，parent model precision `0.3435`；
- 父层本身的预测精度仍远低于 child edge，需要继续改进。

### P2.5：source/parent 转移与闭环适配（已完成基础版）

- 叶子 `source_model`：action-aware、用于 `predict / predict_state / predict_batch`；
- 内部 `parent_model`：父特征上的局部转移；
- `TaxonomyWorldModel`：把 taxonomy 接入 search stack 的 world 接口；
- `probes/architecture_state_taxonomy_closed_loop.py`：同配置 baseline/taxonomy A/B；
- 目前只做探索性 smoke，不作为 planner 接线门槛。

### P3：value/risk 与闭环（未开始）

- value/risk 按节点/edge 训练或条件化；
- 多步 lookahead 替代 greedy one-step；
- 只在多 seed、跨任务闭环 A/B 不劣于 baseline 时接 planner；
- 默认仍不接线。

---

## 6. 当前未决与风险

- stage transition 链长仍不足，h>=4 统计支撑弱；
- 当前真实任务保持 flat；需要 positive control 验证“需要时能生长”，同时 negative control 验证“不需要时不强行生长”；
- 生长门控在 flat 高精度任务上不能误触发；
- child 特征仍继承全局根特征，局部表层/少数深层提取未实现；
- 约束只作用于原始状态列，还不能直接作用于父节点稳定特征；
- parent deep 特征容易过拟合，需要更大 support/ablation；
- `val_fraction=0` 或验证样本不足时 precision 会退化为 in-sample，必须看 `held_out`；
- 自监督反馈在稀疏任务上信息不足；
- 闭环 greedy 已证明“离线 value 好 ≠ 控制好”；
- 默认栈不能因实验机制被污染。

---

## 7. 结论

当前已经完成：

- 界限清理与基础转移精度复核；
- 通用状态压缩、history/event 消融；
- 自监督 value/risk（quadratic 已跨任务优于 mean）；
- 长程状态与闭环诊断；
- StateTaxonomy P0–P2：数据模型、per-edge 审计、precision-first 拆分、父层 stable/deep 特征；
- source/parent 局部模型、`TaxonomyWorldModel` 和可复现闭环 A/B probe。

下一阶段的主线：

> **让层级在需要它的任务上自监督生长，在不需要它的任务上保持 flat：每个 child 转移小而精；parent 从多个 child 的稳定特征中再抽象、继续深挖；生长/合并由 held-out 预测、控制收益和 support 决定，而不是由节点数目标决定。**

这与默认栈保持隔离；任何 planner 接线都必须等 taxonomy、value/risk 和闭环 A/B 同时通过。

---

## 8. 代码落点与接口

第一版不要改默认栈，先做只读/离线组件。

### 8.1 文件规划

```text
core/arch/state_taxonomy.py
  StateNode            节点：约束、父/子、特征提取器、source/parent 模型
  EdgeModel            单条 edge 的局部模型
  StateTaxonomy        构建、拆分、合并、诊断、predict_state/predict_batch
  PrecisionReport      per-edge precision/support

core/arch/taxonomy_world.py
  TaxonomyWorldModel   把 taxonomy 适配成 search stack 的 world 接口

probes/architecture_state_taxonomy.py
  合成 switching system + Flappy + 跨任务 precision 审计

probes/architecture_state_taxonomy_closed_loop.py
  baseline RidgeWorldModel vs TaxonomyWorldModel 闭环 A/B

probes/architecture_taxonomy_model_diff.py
  共享数据上的 world model 等价比对（权重/预测/闭环）

tests/test_state_taxonomy.py
  约束边界、per-edge precision、source/parent 模型、闭环适配、flat equivalence、无任务 token
```

### 8.2 最小 API

```python
@dataclass
class StateNode:
    node_id: int
    parent_id: int | None
    constraints: tuple[Constraint, ...]
    feature_spec: FeatureSpec
    children: tuple[int, ...]
    outgoing: dict[int, EdgeModel]   # dst_node -> edge
    depth: int
    source_model: EdgeModel | None   # leaf: [phi, action] -> phi(next)
    parent_model: EdgeModel | None   # internal: parent local transition

@dataclass
class EdgeModel:
    src: int
    dst: int
    feature_spec: FeatureSpec
    target_spec: FeatureSpec | None
    weights: np.ndarray
    action_space: tuple[int, ...]
    precision: float
    support: int
    residual_summary: dict

class StateTaxonomy:
    def fit(
        self, states, actions, episodes, events=None, feedback=None,
        next_states=None,
    ): ...
    def assign(self, states) -> np.ndarray: ...
    def predict(self, state, action): ...
    def predict_state(self, state, action): ...
    def predict_batch(self, states, actions): ...
    def predict_parent(self, state, action, node_id=None): ...
    def split(self, node_id, constraint): ...
    def merge(self, node_ids): ...
    def diagnostics(self) -> dict: ...
```

约束先用通用形式：

```text
Constraint(feature, op, threshold)
op ∈ {"<", "<=", ">", ">="}
```

`negated()` 使用严格补集，保证 child 边界不重叠。feature 目前是原始状态列；后续应允许父节点稳定特征和通用派生特征，不能是任务语义 token。

`StateTaxonomy.fit` 的 `next_states` 是显式对齐的下一状态；不传时从相邻行构造。`refit_full=True` 会在 held-out 精度审计后用全量 clean 转移重拟合权重。

### 8.3 与现有组件的职责边界

| 组件 | 在层级系统中的职责 |
|---|---|
| `PredictiveState` | 可作为低层充分状态压缩器/edge 的 fallback；不是 taxonomy 本身 |
| `HistoryContext` | 当 child/edge 输入非 Markov 时的可选输入 |
| `EventContext` | 当事件提供状态外信息时的可选 edge 输入 |
| `OutcomeHead` | 节点/edge 级 value/risk；先离线，后闭环 |
| `TaxonomyWorldModel` | 把 `StateTaxonomy` 适配成 world 接口；仅 opt-in probe 使用 |
| `SequenceSearchPlanner` | 最后接线；默认不接 |

---

## 9. 第一版实现算法

### 9.1 根节点

1. 用 `PredictiveState` 或低层充分状态得到根特征 `φ_root`；
2. 所有 transition 按 episode/time 顺序建立 `(state, action, next_state)`；
3. 根节点覆盖全部样本。

### 9.2 收集 outgoing transitions

对每个源节点 `n`：

```text
D_n = {(φ_n(x), a, φ_m(x'))}
```

目标节点 `m` 暂时由根/当前约束 assignment 决定；第一版可以只做 src 侧拆分，dst 侧先用低层状态聚类/约束投影。

### 9.3 拟合局部 edge

第一版用小型 ridge：

```text
T_e: [φ_src, action] -> φ_dst
```

要求：

- 特征维度小（例如 ≤ 8）；
- 只在 `D_n` 上拟合；
- 用 held-out episode 计算 precision：

```text
precision_e = 1 - MSE_e / Var(target_e)
support_e   = 样本数
corr_e      = 预测/目标相关
```

低 precision 或低 support 的 edge 不进入可用图。

### 9.4 拆分

如果节点 `n` 的加权 edge precision 低：

1. 生成候选约束：对每个可用 feature 的 quantile（如 0.25/0.5/0.75）；
2. 将 `D_n` 分成两个 child；
3. 分别拟合 edge；
4. 计算增益：

```text
gain = precision(parent) - Σ (support_child/support_parent) * precision(child)
```

5. 选择 gain 最大且每个 child support ≥ `min_support` 的约束；
6. 递归直到：
   - precision ≥ `precision_target`；
   - 或 depth/support 不足；
   - 或增益低于 `min_gain`。

这一步是 precision-first 的核心：**先拆到局部转移精确，再谈父层抽象。**

### 9.5 合并/父抽象

当多个 child 稳定后：

1. 收集 child 的稳定特征（低方差、跨 child 共享、对 edge 重要）；
2. 构造 parent 特征：

```text
φ_parent = g(stable_child_features, optional_deep_features)
```

3. `g` 第一版可以是：
   - 共享特征选择；
   - 简单派生（ratio/product/difference）；
   - 后续再加更深的静态提取器；
4. 用 parent edge precision 对比：
   - 不加 deep features；
   - 加 deep features；
5. 只有 ablation 证明 deep features 有增益时才保留；
6. 当前实现会把父特征上的局部模型存入 `StateNode.parent_model`，并通过 `predict_parent()` 暴露；它还不直接驱动默认 planner。

### 9.6 目标节点

第一版可以简化为：

- source taxonomy 先做；
- destination 用当前 child assignment + 低层特征预测；
- 等 source 侧 precision 稳定后，再做 destination/联合 taxonomy。

不要一开始就做双向复杂图。

---

## 10. 验收与测试

### 10.1 单元/合成测试

1. 两 regime switching linear system：
   - taxonomy 应能用一个通用约束分开；
   - 每个 edge precision 接近 1；
   - 拆分后精度显著高于 flat 模型。
2. 连续低层状态：
   - 无约束可拆时，taxonomy 不应强行拆分；
   - 根节点 precision 已足够时直接停止。
3. 约束边界：
   - 左右 child 必须严格不相交，并覆盖父节点可表示的范围；
   - child 必须满足 parent；不能出现跨父约束的样本。
4. source/parent 模型：
   - `predict()` 必须 action-aware；
   - `predict_state()` / `predict_batch()` 必须回到完整状态形状；
   - `parent_model` 必须能使用父层 deep features。
5. 闭环适配：
   - `TaxonomyWorldModel` 只替换 world，不改变 planner/value/config；
   - 未拟合时必须是 identity prediction。
6. flat equivalence：
   - 共享数据、共享 `ridge` 时，`StateTaxonomy` 的 source 权重必须与 `RidgeWorldModel` 一致；
   - 这是区分“层级机制”和“正则化差异”的回归护栏。
7. 源码守卫：
   - core taxonomy 不包含任务名/任务特征。

### 10.2 真实任务 smoke

- Flappy：根 5D 充分状态；检查 per-edge precision/support、是否出现可解释的 child 约束；
- 第二个任务（CartPole/MountainCar）：同一 API，不写任务特定逻辑；
- 对比 flat `PredictiveState`：
  - per-edge precision；
  - 加权误差；
  - 支持覆盖率。

### 10.3 机制验收门槛

- retained edge 的 precision ≥ `precision_target`（建议先 0.9）；
- support ≥ `min_support`（建议先 30–50）；
- 验收时设置 `require_held_out=True`，且 `eval_count >= min_eval_count`；
- 拆分后加权 precision 提升 ≥ `min_gain`（建议 0.02–0.05）；
- parent deep feature ablation 有稳定增益，且 parent model 的 held-out precision 报告完整；
- 两任务都不退化；
- 默认栈仍未接线；
- 多 seed、跨任务闭环 A/B 通过后才允许 planner opt-in。

---

## 11. 提交与下一步

已完成：

1. **数据模型 + precision 审计**（`d85d815`）
2. **precision-first 拆分**（`11f900d`）
3. **父节点特征抽象**（`3c0759b`）
4. **跨任务 smoke + 测试**（`b25e38a`）
5. **显式 `next_states` / `refit_full` / 精确 support**（`1a9bf30`）
6. **source/parent 模型 + `TaxonomyWorldModel` + 闭环 probe**（本次提交）

下一步按顺序：

1. **锁定 flat equivalence 回归**
   - 10-seed 复核已定位为 ridge 混杂；对齐后 9/10 seed 完全一致；
   - 保留 `test_flat_taxonomy_matches_ridge_on_shared_data`，任何 A/B 前先确认 flat taxonomy 与 RidgeWorldModel 在共享数据上权重/预测一致；
   - 以后所有 contrast 必须对齐 `ridge / robust_mad / drop_terminal / history / feature dims / action space / eval seeds`。

2. **层级必要性审计（双向验证）**
   - **negative control**：平滑系统 / CartPole 等 flat 已高精度的任务，验证不会强行拆分、也不会退化；
   - **positive control**：构造一个连续多 regime 控制任务，使 flat 的 one-step 或 rollout 精度不足，验证系统能自监督拆出 `tax_nodes > 1` 并获得 held-out 收益；
   - 指标同时看 one-step、rollout、per-edge precision/support、value/risk 分散度和闭环表现；
   - 不把“节点数增加”本身当作成功。

3. **multi-step / control-aware 生长**
   - 只有在必要性审计显示 flat 确实不足时，才扩展 `split_objective`；
   - 生长门控使用 held-out rollout/control gain + support + 稳定性；
   - 数据量扫描只在已经出现拆分后进行，避免把 flat model 的正则化差异误判成数据量问题；
   - 拆分后如果收益消失，应允许合并/剪枝。

4. **P3：节点/edge 级 value/risk + 多步 lookahead**
   - 先离线比较节点条件化的 quadratic value/risk；
   - 再用 multi-step lookahead 替代 greedy one-step；
   - 只有多 seed、跨任务、闭环 A/B 同时通过才接 planner。

5. **默认栈仍不接线**
   - `stage_search=False`；
   - `TaxonomyWorldModel` 仅由显式 probe 使用。

---

## 12. 反模式（明确不要做）

- 不要假设 parent 是 child 的特征子集；
- 不要用固定维度/固定层数；
- 不要用全局 NMSE 代替 per-edge precision；
- 不要把低 support edge 混进平均指标；
- 不要用任务特定 token 生成约束；
- 不要把 parent 深层特征只当成 ablation 数字，却不进入任何预测路径；
- 不要把 `val_fraction=0` 的 in-sample precision 当成 held-out 精度；
- 不要把节点数、深度或“是否分层”当作优化目标；
- 不要为了让任务出现层级而强行拆分；flat 高精度是合法结果；
- 不要手工给中间状态标注 pain/风险，或把“离边界多远”编码成任务特征；
- 不要把价值当成当前状态的静态分数；价值必须包含后继状态的价值；
- 不要只拟合终止回报而忽略 Bellman 递归/后继价值；
- 不要把动作当成有独立风险/价值的实体；`Q_risk(s,a)` 只是状态风险的条件期望；
- 不要把 `pain_horizon` / `precursor_weight` / 手工危险区当成核心风险机制；
- 不要在 taxonomy 未稳定前接 planner；
- 不要用一次 split 或单 seed 闭环结果选机制。
