# Stage 因子学习算法审计（2026-12-07）

本审计只看 **StageBridge 如何选择因子、如何积累 credit**，不启用 stage 对动作的影响（`stage_bonus_weight=0`，`persist_validated_demand=False`）。因此它衡量的是学习算法本身，而不是控制接口。

## 1. 设置

- 环境：Flappy，`lag=3`，`cap=2000`；
- 训练 2000 帧，4 rounds；
- `use_regime=False` 只关闭 regime 的 `_default_demand` 分支；`_build_stage_edges` 仍会 admitted `regime_enter/exit`，`plan_stage` 仍可能选出 regime 命名的 demand。因此这里审计的是 **stage graph demand 路径**，不是纯 pass 路径；
- 探针：`probes/architecture_factor_causal_audit.py`；
- 每个 fit 输出 admitted/edge/demand/factor/settlement 和 selected factor 的动作效应；
- 训练后对每个 base observation channel 计算：
  - `survival_lift`：通道高于中位数的 episode 与低于中位数的 episode 的存活率差；
  - `action_gap`：lag 1–6 内，不同动作的未来通道均值差（按 pooled std 归一化）；
  - `shuffled_gap`：episode 内打乱动作标签后的同一指标，作为动作效应的负对照。

## 2. 每轮 fit 输出

```text
fit=0 rows=500  admitted=done,pain,regime_enter                 edges=1 demand=5  factors=[]                                      validated=0 settlements=0 unwired=0  selected_gap=0.392@lag4
fit=1 rows=1000 admitted=done,pain,regime_enter,regime_exit     edges=3 demand=10 factors=[]                                      validated=0 settlements=0 unwired=21 selected_gap=0.386@lag5
fit=2 rows=1500 admitted=done,pain,regime_enter,regime_exit     edges=3 demand=2  factors=[10:s1/c-0.25, 1:s3/c+0.75]           validated=1 settlements=4 unwired=61 selected_gap=0.246@lag6
fit=3 rows=2000 admitted=done,pain,regime_enter,regime_exit     edges=3 demand=9  factors=[10:s1/c-0.25, 1:s3/c+0.75, 8:s3/c-0.25] validated=1 settlements=7 unwired=74 selected_gap=0.227@lag3
```

关键事实：

- demand factor 每轮都变：**5 → 10 → 2 → 9**；
- 唯一正 credit 因子是 **factor 1**（support 3, credit +0.75），但从未成为 demand；
- `unwired` 从 0 增长到 74，settlements 只有 7；
- 每次被选中的 factor 都有非零动作效应（0.23–0.39），但选择结果不稳定。

如果只看 base channel 的 `survival_lift × action_gap` 联合分数，每轮第一名是：

```text
fit=0: factor 5
fit=1: factor 6
fit=2: 没有正 lift 的候选（全部 0）
fit=3: factor 5
```

它比 lift-only 的 `5 → 10 → 2 → 9` 更集中，但仍不稳定。  
注意这里的 `survival_lift` 是 episode 存活率的代理指标，不是 `StageBridge` 内部使用的 passage lift；精确的 passage-lift 审计需要下一步把 `fit` 内部候选分数也导出。

## 3. Base channel 的 lift 与动作效应

| factor | survival_lift | action_gap | shuffled_gap |
|---:|---:|---:|---:|
| 5 | **+0.053** | 0.260 | 0.099 |
| 2 | +0.017 | 0.237 | 0.175 |
| 4 | +0.017 | 0.237 | 0.175 |
| 6 | -0.027 | 0.157 | 0.168 |
| 0 | -0.086 | 0.338 | 0.134 |
| 3 | -0.105 | 0.203 | 0.069 |
| 1 | **-0.149** | **0.907** | 0.337 |

- `survival_lift` 与 `action_gap` 的相关系数：**−0.643**；
- 动作效应最强的 factor 1 反而 survival lift 为负；
- 唯一正 survival lift 的 factor 5，动作效应只有 0.260；
- 打乱动作标签后，factor 1 的 gap 从 0.907 降到 0.337，factor 5 从 0.260 降到 0.099，说明动作效应有一部分是真实的，但它并不等于“阶段因果”。

最终 demand 选择的是 extended factor 9（不在 base channel 表里）：

- survival lift：`+0.017`；
- action gap：`0.227@lag3`；
- 打乱动作标签后的 gap：`0.174`。

它的动作效应与负对照很接近，不是强因果因子；而真正强动作效应的 factor 1 又与存活负相关。

## 4. 学习算法的问题

### 4.1 选择准则只看 lift，不看已有 credit

`fit` 里的 `best_fid` 只按 `factor_lift`/passage lift 选；`WiringBelief` 的 support/credit 不参与下一次选择。结果是：

- 已经得到正 credit 的 factor 1 从不被选；
- 每轮选择切换到另一个 lift 候选；
- credit 和 demand 永远对不上。

这不是样本不够，而是目标函数缺项。

### 4.2 动作效应和阶段效应可能反向

在 Flappy 这份日志里：

- 动作能改变 factor 1（gap 0.907），但它和存活/阶段结果负相关；
- factor 5 和存活正相关，但动作效应中等；
- 没有一个 base factor 同时具备强 lift 和强 action gap。

因此“动作敏感”与“阶段有用”必须一起验证，单独优化任何一个都会选错。

### 4.3 身份不稳定

demand factor 每轮换，stage id 也会随 `_build_stage_edges` 重建而变。  
credit 按 `(stage_id, factor_id)` 存，旧 credit 和新 demand 不对应；`unwired` 因此持续增长。

## 5. 结论

当前学习算法的核心缺口是：

> **因子选择目标 = passage lift；信用更新目标 = 单次 committed wiring；两者没有联合，也没有稳定身份。**

所以它不是“学得不够多”，而是“学错了对象”：

- 选因子时没有用 action effect；
- 用 action effect 时没有验证 stage outcome；
- 学到 credit 后没有反馈到下一次因子选择；
- demand 身份不稳定，credit 无法积累。

## 6. 下一步

1. 给候选因子计算联合分数，例如 `lift × action_gap`，并要求两者都为正、support 足够；
2. 用留出 episode 验证联合分数，而不是只看训练 passage；
3. 加入身份持久化：同一 stage signal/factor 跨 fit 保持 key；
4. 在联合分数通过之前，stage 仍只做诊断，不影响动作。

在这份日志里，只有 factor 5 是“弱正 lift + 中等 action gap”的候选；factor 1 是“强动作效应 + 负 lift”的典型反例。

## 6.1 固定因子选择试验（同一训练结果，留出 seeds）

用同一训练结果，固定 stage value=2.0、`stage_bonus_weight=0.05`，eval 时关闭在线 settle，只比较因子选择：

| 变体 | factor | mean frames | capped | bonus 非零率 | 动作改变率 |
|---|---:|---:|---:|---:|---:|
| none | — | 2000 | 5/5 | 0% | 0% |
| joint | 5 | 1725.6 | 4/5 | 75.8% | 7.13% |
| action | 1 | 110.8 | 0/5 | 78.7% | 6.86% |
| learner | 9 | 2000 | 5/5 | 1.2% | 0% |

解释：

- `learner` factor 9 的“安全”来自 **几乎不触发**（bonus 非零率 1.2%，动作改变 0），不是有效；
- `action` factor 1 虽然有最强动作效应，但直接崩溃，证明 action-only 不够；
- `joint` factor 5 明显好于 factor 1，也明显好于 learner 的静默，但仍有 1 个 seed 掉到 628；
- 因子选择方向是对的，但 joint 准入还需要校准/留出验证/强度控制。

### 6.2 factor 5 的强度扫描

固定 joint factor 5，只改变 stage value：

| stage_value | mean frames | capped | frames | 动作改变率 |
|---:|---:|---:|---|---:|
| 2.00 | 1725.6 | 4/5 | 2000,2000,2000,628,2000 | 7.13% |
| 1.00 | 1725.6 | 4/5 | 2000,2000,2000,628,2000 | 6.76% |
| 0.50 | 1725.6 | 4/5 | 2000,2000,2000,628,2000 | 6.41% |
| 0.25 | 1726.4 | 4/5 | 2000,2000,2000,632,2000 | 6.38% |

结论：**不是 stage value 幅度问题**。即使把影响降到 0.25，仍然会改变约 6.4% 的动作，并且 seed 203 仍然在 628 帧左右死亡。只要 factor 5 对动作有正影响，同一批决策就会被改写。

这说明：

- factor 5 比 factor 1 安全得多，但仍不是一个可靠的因果杠杆；
- “选对因子 + 调小权重”不足以让它安全；
- 需要 decision-aware / counterfactual 的因子准入，或者把 stage 限定为诊断/状态抽象，不进入动作选择。

一个最简单的联合分数 `lift × action_gap` 在这批 base channel 上是：

| factor | lift × gap |
|---:|---:|
| 5 | **+0.0138** |
| 2 | +0.0040 |
| 4 | +0.0040 |
| 6 | -0.0042 |
| 0 | -0.0291 |
| 3 | -0.0213 |
| 1 | -0.1352 |

只有 factor 5 为正。下一步应先用离线 replay 验证这种联合分数是否能稳定选出 factor 5 这类因子，再考虑接线。
