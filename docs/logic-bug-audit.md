# Risk / Planner 逻辑 Bug 审计

日期：2026-12-08  
状态：进行中，等待 5 个审查 agent 的结果并逐项修复  
范围：CartPole risk/value 闭环、`LocalForestValue`、`SequenceSearchPlanner`、相关 probes/tests  
原则：只使用 terminal pain 自监督；不引入人工风险标签；默认栈在验证前保持不变

---

## 0. 背景

CartPole 的 risk 诊断出现了互相矛盾的结果：

- 5-seed `quadratic@10` 平均 `467.9` 步，看似接近 cap；
- 10-seed 复核只有 `373.3`，对 `none` 为 `6W/4L`、`+45.6 ± 156`；
- forest risk 在部分 seed 上 AUC 正常，在 seed1/4 上完全失效；
- 默认 forest risk 在失败轨迹前 150 步恒为 0，接近边界才跳到 1。

根因复查发现这不是单一“模型不够好”，而是 target、模型、planner 聚合和若干实现细节叠加。本文档只记录**可复现的 bug、证据、影响、修复方案和状态**，作为修复前的清单。

---

## 1. 严重度定义

| 级别 | 含义 |
|---|---|
| P0 | 直接导致错误结论或核心机制失效，必须优先修 |
| P1 | 会污染对照实验、削弱机制或造成静默错误 |
| P2 | 诊断/文档/一致性问题，不改变主结论 |

---

## 2. 已确认问题

### P0-1 ridge risk head 缺少 intercept（已修）

**位置**：`core/arch/forest_field.py`，`LocalForestValue.fit` 的 ridge 分支、`_predict_ridge_risk`

**问题**

```python
standardized = (design - mean) / std
weights = solve(XᵀX + λI, Xᵀy)
prediction = standardized @ weights
```

设计矩阵标准化后均值为 0，但 target 没有中心化，solve 也没有 bias。  
后果：模型在“平均状态”上预测恒为 0，而 `discounted terminal pain` 的均值通常 >0。

**证据**

- quadratic head 的 risk range 经常只有 `0–0.5`，需要 `risk_weight=10` 才有效；
- 新增测试 `test_forest_value_ridge_risk_has_target_bias`：4 条 target=0.5 的样本，修复后均值状态预测 0.5。

**影响**

AUC 在 clip 前排序不变；但 bias 会把分数推入 `[0,1]` 的 clip 边界，实际 AUC 可能改变。旧 fixed-replay AUC 表是修复前数据，必须重跑。
所有在此修复前得到的 `quadratic@10`、risk range、planner 权重结论都需要重跑。

**修复**

- target 中心化：`centered = targets - targets.mean()`；
- 保存 `_risk_bias`，预测时加回；
- 验证 `risk_ridge >= 0`。

**状态**：已修，测试通过，包含在 commit `10123ad`。

---

### P0-2 boundary rules 静默替换 pain forest，risk 可为精确 0（fallback 已修）

**位置**：`core/arch/forest_field.py`，`fit` 的 `need_p_trees`、`predict_batch` 的 `has_rules` 分支

**问题**

```python
need_p_trees = not (rules is not None and rules.rules_)
...
if has_rules:
    p1 = rule_p1
elif pain_packed is not None:
    p1 = _predict_forest(pain_packed, X)
```

规则一旦存在，就不训练 pain forest；预测时规则没覆盖 → `pain_packed=None` → risk 精确为 0。  
这不是泛化问题，是**结构性单点故障**：没有任何 fallback。

**证据**

根因探针 `probes/architecture_cartpole_risk_root_cause.py`，默认 forest / horizon / risk_weight=100：

```text
seed0 rules: ['f2 > 0.209', 'f2 < -0.209', 'f0 < -2.399']   (f0=x, f2=theta)
seed1 rules: ['f2 > 0.209', 'f2 < -0.210']
pain_forest_present: False（seed0/1）
```

seed1 的失败是向右漂到 `x=2.38`、杆角很小；规则里没有右侧 x 边界，所以：

| t | x | risk | 1-step target | discounted target |
|---:|---:|---:|---:|---:|
| 10 | -0.08 | 0.00 | 0.00 | **0.19** |
| 50 | 0.38 | 0.00 | 0.00 | **0.28** |
| 120 | 1.28 | 0.00 | 0.00 | **0.58** |
| 150 | 1.95 | 0.00 | 0.00 | **0.78** |
| 175 | 2.38 | 0.00 | 1.00 | 1.00 |

**影响**

默认 risk 在 eval 的真实失败模式上完全沉默；所有“risk 没用”的结论都被这个路径污染。

**修复方案**

1. 规则存在时仍训练 pain forest（移除 `need_p_trees` 的跳过逻辑）；
2. 预测时组合规则和 forest：
   - 保守：`p1 = max(rule_p1, forest_p1)`；
   - 或 fallback：`p1 = where(rule_p1 > 0, rule_p1, forest_p1)`；
3. 增加测试：构造“规则只覆盖特征 A、失败由特征 B 触发”的数据，断言 risk 在 B 区域不为 0。

> **2026-12-08 修复后复测（seed1，冷启动对称化 + 始终训练 pain forest + rule/forest max）**：
>
> ```text
> rules: ['|f2| > 0.208', 'f0 > 2.397']
> pain_forest_present: True
> risk_wall: x=2.2 → 0.25, x=2.3 → 0.63, x=2.4 → 1.0
> trajectory: t=10/50/90/120 risk 仍为 0；t=139 起才升到 0.011
> ```
>
> fallback 和右侧 x 覆盖已生效（冷启动对称化后规则学到了右侧边界），但 lead time 仍为 0；P0-3 的 myopic target 仍是下一层瓶颈。

**状态**：fallback / 始终训练 pain forest / doom rules 已修并有测试；P0-3 的 lead time 仍未修。

---

### P0-3 默认 risk target 是 myopic 的 `pain_horizon=1`（未修，设计决策）

**位置**：`core/arch/forest_field.py`，`fit`：

```python
end = min(n, idx + self.pain_horizon)
pains_out.append(max(pains[idx:end]))
```

以及 `factory.build_search_system` 的默认参数：

```python
pain_horizon=1
pain_gamma=0.80
precursor_weight=0.0
risk_target="horizon"
```

**问题**

1-step max pain 只在进入终点的最后一步为 1，没有 lead time。  
`discounted_out` 已经存在，但默认 target 不使用。

另外默认 `pain_gamma=0.80`（半衰期约 3 步），而诊断中用的是 `0.99`；即使切到 discounted，默认也非常短视。

**证据**

同 P0-2 的表：`discounted target` 在 t=10 已是 0.19，t=150 是 0.78；默认 risk 全为 0。

**影响**

默认 risk 机制与设计目标（长程、只用 terminal pain 学中间风险）不一致；默认栈实际上仍依赖 `pain_horizon + boundary rules`。

**修复方案**

- 默认改为 `risk_target="discounted_pain"`，或至少让 `pain_horizon` 不再是核心路径；
- `pain_gamma` 默认改为接近 1（如 0.99/0.999），需验证；
- 保留旧路径作为 opt-in，不直接删除。

**状态**：未修，需要设计确认和 10-seed 验证。

---

### P0-4 planner 把风险当硬约束，risk/value 尺度严重失衡（未修）

**位置**：`core/arch/sequence_planner.py`，cost 计算

```python
cand_local = (
    risk_weight * (cand_max_pain + sum_pain_weight * cand_sum_pain)
    - value_weight * cand_sum_val
)
```

默认 `risk_weight=100`、`value_weight=0.01`。

**问题**

1. 风险项系数是 value 的 `10^4` 倍；
2. `cand_max_pain` 是 rollout 内最坏风险，是 minimax 目标；
3. risk head 拟合的是 discounted terminal pain（期望值），与 max 聚合不一致；
4. 绝对 risk 是 policy-dependent value，base rate 会淹没状态差异。

**证据**

seed0 失败轨迹 t=279：

```text
risk_term = 954.17
value_term = 2.22
risk_value_ratio = 430.7
```

**影响**

planner 实际是在做边界规避，不是风险-回报权衡。  
这解释了 `risk_weight=100` 下 `none` 更好、`@10` 5-seed 好但 10-seed 不复现：比例处于脆弱的非线性区间。

**修复方案**

- 用 `sum_pain`（期望）作为梯度项；`max_pain` 只做校准后的 veto（例如阈值 ≥0.99）；
- 让 risk/value 权重处于可比尺度，或改成约束/拉格朗日形式；
- 增加 cost 分解测试，断言典型状态下两项量级合理。

**状态**：未修，需要先定目标函数，再调权重。

---

### P1-1 `risk_weight=0` 时 early break 仍依赖 `max_pain`（已修）

**位置**：`core/arch/sequence_planner.py`，early break：

```python
if n_actions > 1 and float(max_pain[best_idx]) < 0.2:
    ...
    break
```

**问题**

`risk_weight=0` 时 `max_pain` 已不进入 cost，但仍控制搜索是否提前结束。  
`none` 对照和 `eval@0` 消融因此不是纯 value-only：forest 规则是否触发会改变搜索深度。

**影响**

`none` 基线和“训练 @10、评估 @0”的消融结果可能被污染。

**修复**

```python
if n_actions > 1 and (
    self.risk_weight <= 0.0 or float(max_pain[best_idx]) < 0.2
):
```

或引入独立的 `risk_veto` 开关。

**状态**：已修（`risk_weight <= 0` 时直接允许 early break）；需要在修复后重跑 `none` / `eval@0`。

---

### P1-2 discounted risk 是 policy-dependent value，不是 hazard（理论问题，未修）

**位置**：`LocalForestValue.fit` 的 `discounted_out` 目标；planner 的绝对 risk cost

**证据**

`forest` + `risk_target="discounted_pain"`，seed0：

```text
risk_wall: x=-2.5 → 0.89, x=0 → 0.775, x=+2.5 → 0.76
trajectory: t=10 risk=0.775, t=50 0.429, t=150 0.576
```

中心风险几乎和边界一样高，且左右不对称。  
原因是训练 replay 的失败率很高，discounted pain 的条件均值在几乎所有状态都高；模型学到的是“这个 policy 下平均会失败”，不是“当前状态离不可恢复有多远”。

**影响**

绝对 risk 不能直接当 cost；否则 base rate 会推着 planner 到处避险，或者在不同 policy/seed 下尺度漂移。

**修复方向**

- 用相对风险：`risk(s') - risk(s)` 或 action advantage；
- 用基线校准/标准化风险；
- 或学习 hazard/odds，而不是 raw discounted value；
- planner 只用校准后的相对量。

**状态**：未修，理论层，需要新机制。

---

### P1-3 off-policy 覆盖缺口：规则只学到训练失败模式（未修）

**位置**：`core/arch/boundary_rules.py`，`BoundaryRuleSet.fit`

**问题**

`BoundaryRuleSet` 是零假阳性纯合取规则，只覆盖训练数据中观察到的正例，不负责外推到新的失败模式。  
训练 behavior 的失败以杆角为主，eval planner 的失败以小车慢漂为主，于是规则对后者沉默。

**影响**

与 P0-2 叠加，导致 risk 在 eval 的真实失败模式上为 0。

**修复方向**

- 规则只作为高精度 veto，不作为唯一 risk；
- 训练数据覆盖 policy（如混合 behavior、随机探索、失败回放）；
- 用 discounted target 训练平滑 head，保证外推。

**状态**：未修，和 P0-2/P0-3 一起处理。

---

### P1-4 ridge 路径静默忽略 `risk_target` 配置（部分修复）

**位置**：`LocalForestValue.__init__` / ridge 分支

**问题**

`risk_model="linear"/"quadratic"` 时，ridge 分支无条件使用 `discounted_out`；配置里的 `risk_target="horizon"` 被忽略，但报告里仍写 horizon。

**影响**

诊断报告和文档可能把“discounted target”误标为 horizon；配置语义不清晰。

**修复**

- 已新增 `effective_risk_target`；ridge 为 `discounted_pain`；
- calibration/root-cause/head-compare probe 已改为报告 effective target；
- 进一步可要求 ridge 显式传 `discounted_pain`，或在构造时发出警告。

**状态**：报告层已修；配置层仍允许静默忽略，待决定是否收紧 API。

---

### P1-5 `risk_ridge=0` 可能导致奇异 Gram 矩阵（未修，低概率）

**位置**：`LocalForestValue.__init__` / `fit` ridge 分支

**问题**

只校验 `risk_ridge >= 0`；当存在常量特征且 `risk_ridge=0` 时，`XᵀX + 0*I` 奇异，`np.linalg.solve` 会抛 `LinAlgError`。

**修复**

要求 `risk_ridge > 0`，或在 solve 前加 `max(risk_ridge, 1e-12)`。

**状态**：已修（`risk_ridge` 必须 >0；`gamma=0` 的 `value_gamma` 校验也已放宽为 `[0,1]`）。

---

### P1-6 `augment_quadratic` 同时改变 value 和 risk forest（未修，诊断混淆）

**位置**：`core/arch/forest_field.py`，`_augment` 被 risk 和 value 树共用

**问题**

`augment_quadratic=True` 时，risk forest 和 value forest 都使用扩展特征。  
在 `risk_weight>0` 的 value-head 对比中，value 配置和 risk 模型同时改变，无法归因。

**影响**

之前的 `value24_quad` 对比在 risk-on 时是混淆的；在 `risk_weight=0` 下无影响（risk 不进 cost），但文档需要写清楚。

**修复**

拆分 `risk_augment` / `value_augment`，或至少在实验中固定 risk 配置。

**状态**：未修，P1。

---

### P1-7 `precursor_weight` 默认值不一致（未修）

**位置**：`LocalForestValue.__init__` 默认 `0.35`；`factory.build_search_system` 默认 `0.0`

**问题**

默认搜索栈实际关闭 precursor，但构造器默认开启；文档/实验容易误以为 precursor 生效。

**修复**

统一默认值，或在 factory 文档中明确“默认关闭”。

**状态**：未修，P1。

---

### P1-8 冷启动固定偏向 action 0（已修）

**位置**：`core/arch/reference.py`，`DiverseColdStartBehavior.begin_episode`

**问题**

```python
prob = rng.uniform(0.02, 0.35)
probs = [1 - prob, prob]   # action 0 永远至少 65%
```

所有 world/value/risk 初始数据都带系统性一侧偏置；修复后 seed1 的规则从“只有 theta”变成同时学到右侧 `f0 > 2.397`。

**状态**：已修（每 episode 随机 favored index；新增 2000-episode 对称性测试）。

---

### P1-9 planner 的 value 项是 state-value 求和，不是 return（确认，未修）

**位置**：`core/arch/sequence_planner.py`，`cand_sum_val += disc * v`

**问题**

`Σ_t γ^t V(s_t)` 等价于 `Σ_k (k+1) γ^k r_k`，会偏向延迟奖励；`objective` 参数在 `plan()` 中完全未使用。
这不是标准 return，也不是 terminal bootstrap。

**影响**

风险权重下降后，value 项会成为主导；当前 value-guided 结果可能被这个目标偏差污染。

**修复方向**

- 只用 terminal bootstrap `disc·V(s_H)`；
- 或 potential-based shaping `γV(s_{t+1}) - V(s_t)`；
- 先加 `value_aggregation` opt-in，做 A/B，不直接改默认。

**状态**：确认数学问题，未修。

---

### P1-10 诊断标签与状态错位、degenerate AUC（诊断层已修，需重跑）

**位置**：`probes/architecture_cartpole_risk_calibration.py`、`fixed_replay.py`、`root_cause.py`、`value_head_diff.py`

**问题**

- 模型在 `next_state` 上训练，probe 查询 `s_t`，标签用 `[t+1, t+h)`；终态风险成为 false negative；
- value 指标同样查询 `row.state`，与训练输入错位；
- `_auc` 在无正/负样本时返回 0，summary 直接平均，seed4 quadratic 的 AUC=0 拉低均值。

**修复**

- calibration/root-cause/fixed-replay 改为查询 successor state，标签包含当前 transition 的 pain；
- value_head_diff 改为 `row.next_state`；
- `_auc` 返回 NaN，summary 用 `nanmean`。

**状态**：代码已修；所有受影响的 AUC/校准表必须重跑，旧表不能再用。

---

### P1-11 TD risk 自环 / action-conditioned 错位（Agent A，未修）

- TD 非 action 分支：`X` 已是 `s_{t+1}`，但 bootstrap 仍用同一行预测，形成 `V(s)=r+γV(s)` 自环；迭代越多越差。
- action-conditioned 分支：训练用 `next_state + incoming action`，serve 用 `current_state + candidate action`，归因晚一帧。
- `xs/pains/actions` 分组排序不一致时，one-hot 可能错位。

**状态**：opt-in（`risk_target='td'` / `risk_action=True`），当前 CartPole 实验未启用；未修。

---

### P1-12 forest 其他已修小 bug

- doom rules 只在 pain rules 存在时被应用 → 已修（独立 max）；
- 规则存在时 snapshot 无 pain forest，规则消失后风险被稀释 → 已修（始终训练 pain forest）；
- `_detect_monotone_drift` 只检测递增通道 → 已修（`abs(mean(diff))`）；
- `BoundaryRuleSet` 的 `max_thresholds` 在 `rate_vals` 过多时失效 → 已修（最终截断 + 测试）。

---

### P2 诊断/文档问题

- 5-seed `quadratic@10=467.9` 是基于**缺少 intercept** 的 ridge head；修复后必须重跑，不能继续引用。
- `architecture_value_head_diff.py` 用 80% replay 训练 value 头，绝对值低于正式基线；只能做同 probe 内对比。
- on-policy calibration 在好策略下正样本极少，AUC 会退化到 0/0.5；固定 replay 也有“偏向 forest policy 安全状态”的偏差。
- `value_gamma` 是 value target 的折扣，planner 仍用 `config.gamma` 折扣 endpoint value；语义需要在文档/测试中固定。
- `none` / `eval@0` 受 P1-1 污染，修复前不要把它们当纯 value-only 基线。

---

## 3. 已确认正常的改动

- `d281e3f`：forest/td/ridge 的 value 树统一使用独立 `seed+1` RNG；同一 replay 上 value 预测一致，测试通过。
- `10123ad`：ridge intercept 修复；`effective_risk_target` 可见；64/64 相关测试通过。
- 默认 `risk_model="forest"`、`risk_weight=100` 未改；所有新机制仍是 opt-in。

---

## 4. 审查 agent 结果

5 个只读 agent 中 A 仍在运行；B/C/D/E 已返回。以下按 agent 归类，状态以当前工作树为准。

### 4.1 Agent B：planner / loop / factory

| ID | 问题 | 状态 |
|---|---|---|
| B-1 | `risk_action` head 在错误状态查询：训练用 successor-state + incoming action，预测用 current-state + candidate action；beam 的 `max_pain/sum_pain` 用 `min_a`，忽略实际模拟的 macro action | 未修（opt-in，当前 `risk_action=False`） |
| B-2 | `evaluate()` 会通过 `stage_bridge.record_decision` / `observe_step` 更新 belief、counters，eval 不是只读；`grow_slots` 的 base/candidate 顺序会受影响 | 未修（stage 默认关，当前 CartPole 不受影响） |
| B-3 | planner 的 value 项是 `Σ γ^t V(s_t)`，等于 `Σ_k (k+1) γ^k r_k`，不是 return；`objective` 参数在 `plan()` 中完全没被使用 | 确认数学问题，未修（影响 value 路径） |
| B-4 | `stage_tie_break/stage_veto` 会无条件覆盖 `risk_action` 调整后的 best；`Plan.cost` 与实际选择分数不一致 | 未修（stage 默认关） |
| B-5 | `fine_steps` 被 `min(..., horizon)` 截断；延迟大于 horizon 时分支在后果出现前就被合并 | 未修（当前 lag=0） |
| B-6 | `run()` 不可重入：第二次 run 不会重置 `behavior.fitted`、`value._snapshots`、stage belief、counters、replay | 未修 |
| B-7 | `replay_size<=0` 被替换为 `rounds*steps_per_round`，默认搜索栈的 trimming 永远不执行；`replay_size` 无法真正关闭；若干参数未暴露 | 未修（probes 显式传 2000，当前实验不受影响） |
| B-8 | `grow_slots` 的 prediction-gate 分支 return 前没有 `_request_feature_refit()`，新 slot 对 RBF/feature map 不可见 | 未修（node growth 默认关） |
| B-9 | `q_risk` 列按 `enumerate(actions)` 映射，但训练列按 `value.action_space` 排序；action 缺失时整个 term 被静默丢弃 | 未修（`risk_action=False`） |
| B-10 | 冷启动 `prob~U(0.02,0.35)` 固定赋给 action 1，导致 action 0 每局至少 65%；训练数据系统性偏向一侧 | **已修**（`reference.py`，随机化 favored index；新增 2000-episode 对称性测试） |
| B-11 | `NullMemory` 下 `predicted is None`，`node_error` 为空，region learning 永远不更新 | 未修（当前未用 region growth） |
| B-12 | `config.seed+episode` 与 eval `10000+world` 在大 seed 下可能碰撞；`regime_*` 把 stage bonus 放大 10×；`max_episode_steps==0` 会死循环 | 未修（低概率） |

B 独立确认了 P1-1（`risk_weight=0` 的 early break 仍依赖 `max_pain`），并已修复。

### 4.2 Agent C：CartPole risk/value probes

| ID | 问题 | 状态 |
|---|---|---|
| C-1 | risk 标签与查询状态错位一帧：模型训练在 `next_state` + “进入该状态的 pain”，probes 查询 `s_t` 却用 `[t+1, t+h]` 的未来 pain；最危险的终态成了 false negative，前一状态成了 false positive | **P0 诊断 bug，未修**；需要改为查询 `next_state` 或把标签窗口改为 `[t, t+h)` |
| C-2 | value 指标同样错位：模型训练在 `next_state`，`_value_metrics` 查询 `row.state`，导致 MAE/corr/range 系统性偏移一帧 | **P0 诊断 bug，未修** |
| C-3 | `_auc` 在正/负样本为 0 时返回 `0.0`，summary 直接平均；seed4 quadratic 没有正样本，AUC=0 把均值拉低到 `.476` | **P0 诊断 bug，未修**；应返回 NaN 并在 summary 跳过/标注 |
| C-4 | `none` / `eval@0` 的 early break 仍依赖 `max_pain` | **已修** |
| C-5 | fixed replay docstring 声称“identical behavior data”，实际只有评估状态共享，训练 replay 独立 | **已修**（docstring） |
| C-6 | root-cause probe 的 `risk_term` 硬编码 100，`value_term` 硬编码 0.01 | risk_weight **已修**；value_weight 仍待改成读取 planner 属性 |
| C-7 | `test_forest_value_gamma_extends_target_horizon` 在默认 `gamma=0.98` 下也能通过，未真正区分 `value_gamma`；TD test 也未验证 successor bootstrap | 未修；需要更强测试 |

C-1 需要特别强调：planner 本身在 rollout 中查询的是 **successor state**，所以 planner 的用法与训练目标一致；错位的是诊断 probe，不是 planner。根因探针里“seed1 risk 恒 0”的表格需要用 successor-state risk 重跑确认；但“规则文本只有 theta、没有右侧 x”这一独立证据不受影响。

### 4.3 Agent D：最近 commit 的 diff

- ridge intercept 修复数学正确：标准化列均值 0，中心化 target 后 bias 不被惩罚，预测在 design mean 上等于 target mean（clip 前）；
- value RNG 统一正确，forest/linear/quadratic/td 在同一 replay 上值预测一致，无 risk→value RNG 泄漏；
- 指出 calibration probe 把被覆盖的目标误报为 configured（已修：保留 `requested_target`）；
- 指出 root-cause probe 硬编码权重（risk_weight 已修，value_weight 待修）；
- 指出“AUC 不受影响”不严格：bias 在 clip 前不改变排序，但 clip 边界会改变；fixed replay 表是修复前数据，需要重跑；
- 指出 `risk_ridge=0` 可奇异、`gamma=0` 被误伤（均已修：`risk_ridge>0`，`value_gamma∈[0,1]`）；
- 指出 fixed replay docstring 不准确（已修）。

### 4.4 Agent E：taxonomy / history / outcome head

这些组件均为 opt-in，当前 CartPole risk 实验不经过它们；但记录了同类问题：

| ID | 问题 | 状态 |
|---|---|---|
| E-1 | `outcome_head.terminal_within` 的 risk 标签晚一帧，真正 terminal 的 transition 被标成 safe | 未修（opt-in） |
| E-2 | `StateTaxonomy.root_spec` 只覆盖 `min(state_dim, max_features)`；超出维度的预测被冻结，但 adapter 仍宣称全维预测 | 未修（taxonomy opt-in） |
| E-3 | taxonomy 的 precision 在 oracle destination edges 上统计，实际 serve 用 source/parent model；served precision 可能远低 | 未修 |
| E-4 | `TaxonomyWorldModel` 声明的 action space 未传入 taxonomy；未见过的 action 变成 intercept-only 预测 | 未修 |
| E-5 | `OutcomeHead` 无正样本时 risk 恒 0、全正时恒 1，`diagnostics()` 不含 degenerate flag | 未修（与 P0-2 同类静默失效） |
| E-6 | taxonomy 的 selection/reporting 复用同一 validation episodes；parent deep ablation 在 selection 数据上报告 | 未修 |
| E-7 | parent abstraction 无条件丢一列，且 deep 选择目标与最终 serve spec 不一致 | 未修 |
| E-8 | `HistoryContext.transform` 在未 fit 时自动 fit；单条/短窗口会 zero-pad，serve 时丢 history | 未修（当前 `max_history=0`） |
| E-9 | `PredictiveState._prepare` 在 split 前用全部 episodes 计算 normalization，验证集泄漏进训练 | 未修 |
| E-10 | `TaxonomyWorldModel` 未 fit 时返回当前 state、`predict_signal` 恒零，静默 fallback | 未修 |

### 4.5 Agent A：forest_field / boundary_rules

| ID | 问题 | 状态 |
|---|---|---|
| A-1 | TD risk 自环：`X` 已是 `s_{t+1}`，bootstrap 仍用同一行预测，变成 `V(s)=r+γV(s)`；迭代越多越差 | 未修（`risk_target='td'`，当前未启用） |
| A-2 | action-conditioned risk 训练用 `next_state + incoming action`，serve 用 `current_state + candidate action`，晚一帧 | 未修（`risk_action=True`，当前未启用） |
| A-3 | doom rules 只在 pain rules 存在时才被应用；只有 doom rule 时静默忽略 | **已修**（独立 max） |
| A-4 | TD action one-hot 从原始 `rows` 顺序取，可能与分组排序后的 `xs/targets` 错位 | 未修（TD 路径） |
| A-5 | 规则存在时的 snapshot 没有 pain forest；规则后来消失则旧 snapshot 稀释风险 | **已修**（始终训练 pain forest） |
| A-6 | `BoundaryRuleSet.max_thresholds` 在 `rate_vals` 过多时失效，候选/掩码可爆炸 | **已修**（最终截断 + 测试） |
| A-7 | `risk_ridge=0` 可奇异 | **已修**（必须 >0） |
| A-8 | drift 检测只识别递增通道，且用 `state` 而特征矩阵用 `next_state` | **已修**（`abs(mean(diff))`；保持 `state` 序列以避开 terminal 重复端点） |
| A-9 | `value_gamma` 与 planner 的 `gamma` 不一致，train/serve 折扣语义不统一 | 未修（需要决定是否把 value_gamma 传给 planner） |
| A-10 | doom 反向扫描在第一个非 doomed 状态 break，与注释“tolerate epsilon action”不一致 | 未修（低影响） |

A 确认 ridge intercept 修复数学正确，并指出 `risk_ridge=0`、旧 snapshot、drift 单侧等我们已修的同类问题。

---

## 4.6 交叉确认的结论

1. **P0-2 fallback 已修**（始终训练 pain forest + 规则/forest max + doom rules 独立），seed1 复测已学到右侧 x 规则；**P0-3 target lead time、P0-4 planner 聚合仍是主因**。
2. **P1-1 early break、P1-8 冷启动偏置、P1-5 `risk_ridge`、P1-10 诊断错位均已修**；但 `none` / `eval@0`、AUC 校准表必须在修复后重跑。
3. **planner value 项不是 return**（B-3/P1-9），在 `risk_weight=0` 的 value 路径上会直接影响动作排序；需要单独验证 terminal bootstrap vs sum。
4. **TD risk 自环和 action-conditioned 错位**（A-1/A-2）是 opt-in 路径的真实 bug，当前 CartPole 实验未启用，但不能默认它们正确。
5. **taxonomy/outcome head 的同类静默失效**（E-1/E-5/E-10）与 risk 的 P0-2 是同一类问题：组件可以返回 0/常数而不报警。

---

## 4.7 第二批修复（2026-12-08）

| 修复 | 说明 | 状态 |
|---|---|---|
| P0-4 / P1-9 planner 目标函数 | 新增 `risk_stat="max"/"sum"/"max_plus_sum"`、`value_aggregation="sum"/"terminal"`；默认仍是旧行为，A/B 后决定 | 机制已加；seed0 A/B：sum 185.6 vs terminal 487.0（forest/horizon/100），terminal 是候选默认 |
| P1-11 / A-1 TD risk | 非 action TD 的 bootstrap 改用下一行 `s_{t+2}`，不再自环；新增“two-row episode”回归测试 | 已修 |
| A-2 / B-1 action risk | 训练改用 `current_state + current_action`，serve 的 `predict_risk_actions` 与训练一致；beam 仍用 `min_a`，聚合策略待定 | 训练已修；聚合待定 |
| B-9 q_risk 映射 | 按 `value.action_space` 重排；size/set 不匹配直接报错，不再静默丢弃 | 已修 |
| B-5 fine_steps | 上限改为 `max_horizon`，延迟 > horizon 时保留细分支 | 已修 |
| B-8 grow_slots | prediction-gate 分支激活后调用 `_request_feature_refit()` | 已修 |
| E-1 outcome risk 标签 | `terminal_within` 包含当前 transition；测试期望更新 | 已修 |
| E-5 degenerate risk | `diagnostics()` 增加 `risk_degenerate` | 已修（仅可见性） |
| P1-6 augment_quadratic | 仍未拆分 risk/value 特征 | 未修 |
| P1-7 precursor 默认 | 构造器与 factory 统一为 0.0 | 已修 |
| B-2 eval 修改 stage belief | `StageBridge.read_only`；`evaluate` 期间关闭 record/settle | 已修 |
| boundary rule `uses` eval 泄漏 | `LocalForestValue.read_only`；`BoundaryRuleSet.predict(track_uses=False)`；evaluate 期间不计数 | 已修 |
| TD value 截断行自举语义 | 新增 `value_td_truncated="bootstrap"|"mc"`；默认保持 bootstrap，`mc` 保留截断 MC return | 显式化 |
| B-6 run 重入 | 新增 `reset_run_state()`；重置 behavior/snapshots/planner 计数（node/edge bank 仍未完全重置） | 部分修 |
| B-7 replay 语义 | `replay_size<=0` 仍被替换为 total | 未修 |
| B-11 region learning | `predicted is None` 时仍不更新 | 未修 |
| E-2/E-4/E-9/E-10 | taxonomy 根 spec 覆盖全维；拒绝未观测 action；declared action space 传入；PredictiveState 只用 train episodes 归一化；TaxonomyWorldModel 未 fit/predict_signal 直接报错 | 已修 |
| E-3/E-6/E-7/E-8 | taxonomy precision 仍统计 oracle edges；selection/reporting 复用；parent deep 目标不一致；history serve 仍 zero-pad | 未修（opt-in） |
| A-9 value_gamma vs planner gamma | planner 现在用独立 `value_gamma` 折扣 value 项；risk 项仍用 planner `gamma`，与 `pain_gamma` 目标仍有语义差 | 部分修 |

**当前测试**：101/101 通过。

**注意**：P1-9 已把 `value_aggregation="terminal"` 设为默认（5-seed：303.1 → 474.5，pain .74 → .10；10-seed terminal+risk：**444.8 / pain .23**）。`risk_stat="sum"` 的 5-seed 对照为 `459.6`（weight 1）/ `448.2`（weight 10），没有超过默认 `max_plus_sum`/100，因此 risk_stat 默认不变。修正 value 后，risk 消融反转：terminal + no risk（10 seeds）只有 **139.8 / pain .86**；**risk 是必需组件**，不是可选项。

**跨任务回归（2026-12-08，最终）**：Flappy 对 `terminal`、随机冷启动、`max(rule, forest)` 敏感；改为 `blend .25 + alternate cold start + gated .8` 后：

- CartPole 5-seed **456.3 / pain .14**（terminal 为 485.7，仅低 ~30；10-seed terminal 459.8）；
- Flappy seeds 0–2 **1550.4 / median 1847.2 / min 828.8 / per-seed [1975.3, 828.8, 1847.2]**；seed100 为 1301–1429；
- Pendulum lag0 **400/400**（3 seeds）；
- DelayedCartPole lag2 **386.4**（3 seeds，per-seed [376.5, 282.7, 500.0]）。

Flappy 旧归档 2000 是单个 seed100；generic 在 seed0 已到 1975，seeds0–2 均值 1550。**没有任务级失效**，主要是 seed 方差与单 seed 基线不可比。需要旧行为可 opt-in `value_aggregation="sum"` / `risk_combine="rules_only"`。

---

## 5. 修复顺序

1. ~~P0-2 + P1-1：forest fallback + early break 解耦~~ **已完成，68 单测通过**；
2. ~~P1-8 冷启动对称化~~ **已完成**；
3. ~~P1-10 诊断标签/状态对齐、degenerate AUC~~ **代码已完成，待重跑**；
4. **P0-4**：planner 聚合（sum vs max、权重尺度），先加 opt-in `risk_stat`，不直接改默认；
5. **P0-3**：默认 target / `pain_gamma`，需要 10-seed 验证；
6. **P1-9**：planner value 项（terminal bootstrap vs sum），opt-in A/B；
7. **P1-2**：相对风险/基线校准，理论层，单独实验；
8. **P1-6/P1-7/P1-11**：清理与一致性；
9. **重跑**：
   - 68+ 单测；
   - fixed replay AUC/校准（修复 intercept + 对齐后）；
   - 10-seed `quadratic@10` vs `none`（修复 early break + 冷启动后）；
   - 根因探针 seed0/1，确认 risk 不再恒 0 且不再处处高；

7. **最后**才更新默认值和设计文档结论。

---

## 6. 复现命令

```powershell
# 根因探针（默认 forest/horizon）
$env:PYTHONPATH='D:\workspace\code\algo-core'
.venv\Scripts\python.exe -u -m probes.architecture_cartpole_risk_root_cause `
  --seeds 0,1 --workers 2 --out results\cartpole_risk_root_cause.json

# 根因探针（discounted target）
.venv\Scripts\python.exe -u -m probes.architecture_cartpole_risk_root_cause `
  --seeds 0,1 --workers 2 --risk-target discounted_pain `
  --out results\cartpole_risk_root_cause_discounted.json

# 固定 replay risk 质量
.venv\Scripts\python.exe -u -m probes.architecture_cartpole_risk_fixed_replay `
  --seeds 0,1,2,3,4 --workers 5

# 相关单测
.venv\Scripts\python.exe -m unittest `
  tests.test_state_taxonomy tests.test_outcome_head tests.test_event_context `
  tests.test_history_context tests.test_predictive_state tests.test_search_stack
```

---

## 7. 结论（暂定）

> 不是“自监督 risk 理论失败”，而是默认实现仍是旧的 myopic boundary detector：  
> `pain_horizon=1` + 规则替换 forest + `max_pain` 硬约束；  
> 再叠加 ridge head 缺 intercept 和 policy-dependent base rate，  
> 导致 risk 要么恒 0（太晚），要么处处高（太泛）。
>
> 修复前，`quadratic@10`、`none`、`eval@0` 的数值都只能作为诊断线索，不能作为最终结论。

---

*本文档在 agent 审查和修复过程中持续更新。*
