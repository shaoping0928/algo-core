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

AUC 不受影响（排序不变），但**绝对风险被系统性压低**。  
所有在此修复前得到的 `quadratic@10`、risk range、planner 权重结论都需要重跑。

**修复**

- target 中心化：`centered = targets - targets.mean()`；
- 保存 `_risk_bias`，预测时加回；
- 验证 `risk_ridge >= 0`。

**状态**：已修，测试通过，包含在 commit `10123ad`。

---

### P0-2 boundary rules 静默替换 pain forest，risk 可为精确 0（未修）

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

**状态**：未修，列为 P0 第一优先。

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

### P1-1 `risk_weight=0` 时 early break 仍依赖 `max_pain`（未修）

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

**状态**：未修，P1 优先。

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

**状态**：未修，P1 末位。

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

## 4. 审查 agent 状态

| Agent | 范围 | 状态 | 主要发现 |
|---|---|---|---|
| A | `forest_field.py` / `boundary_rules.py` | 运行中 | 待补 |
| B | `sequence_planner.py` / `loop.py` / `factory.py` | 运行中 | 待补 |
| C | CartPole risk/value probes + tests | 运行中 | 待补 |
| D | 最近 4 个 commit 的 diff | 运行中 | 待补 |
| E | taxonomy / history / predictive state / outcome head | 运行中 | 待补 |

agent 结果返回后，逐条验证并追加到本文档；不直接采纳未复现的结论。

---

## 5. 修复顺序

1. **P0-2 + P1-1**：forest fallback + early break 解耦（小改动，可立即测试）；
2. **P0-4**：planner 聚合（sum vs max、权重尺度），先加 opt-in `risk_stat`，不直接改默认；
3. **P0-3**：默认 target / `pain_gamma`，需要 10-seed 验证；
4. **P1-2**：相对风险/基线校准，理论层，单独实验；
5. **P1-5/6/7**：清理与一致性；
6. **重跑**：
   - 64+ 单测；
   - fixed replay AUC/校准（修复 intercept 后）；
   - 10-seed `quadratic@10` vs `none`（修复 early break 后）；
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
