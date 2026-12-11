# 预测失败记忆（Prediction Failure Memory）设计

> 状态：设计完成，待实施。  
> 日期：2026-12-11  
> 目标：把“失败记忆”从 episode 级终止疼痛，推进到 **transition / stage-transition 级预测失败**；保持任务无关、局次不敏感、自监督。  
> 当前基线：HEAD `35f4917`，forest + `--failure-replay-fraction 0.25`（50R 三 seed 均值 1926.4）。

---

## 1. 背景与问题

当前 `FailurePreservingReplay`（`core/arch/loop.py`）做的是：

- 按 episode 分组；
- 如果 episode 最后一步 `signal.pain > 0.5`，保留最后 32 条 transition；
- 失败池容量 25%，其余为 recent 池。

它有效，但局限明显：

1. **失败定义在 episode 级**，不是某一次 transition 的预测失败；
2. **只保留终止失败**，不保留“接近失败但未终止”的高误差样本；
3. **不区分哪个 head 错了**（world / value / risk / stage）；
4. **不记录为什么错**，无法指导补采样或模型修正；
5. 对没有 terminal pain 的任务退化为普通 recent replay；
6. 超容量时随机丢整个失败 episode，稀有失败模式可能整段丢失。

系统的主训练内容是状态转移，episode 只是容器。因此记忆单元也应该是 **transition / stage edge**，失败定义应该是 **预测与自监督目标不一致**，而不是“这一局死了”。

---

## 2. 设计原则

1. **任务无关**：不使用任务名、固定维度、人工风险标签。
2. **局次不敏感**：episode id 只用于上下文边界和去重，不作为成功/失败单位。
3. **自监督失败**：world next-state、value TD、risk calibration、stage transition 的预测误差。
4. **预测先于更新**：记录“当时用于行动的模型”的误差，不能用刚 fit 完的模型做 in-sample 评估。
5. **分层记忆**：按 head、按 stage edge 分层配额，避免单一区域垄断。
6. **低系数、多轮证据**：高误差记录要复查、衰减，不因单轮噪声永久保留。
7. **可回退**：V1 只影响 replay 采样，不改 planner；可随时切回 failure replay。

---

## 3. 失败定义

### 3.1 单位

- **transition failure**：某一条 `(s, a, s')` 上，一个或多个 head 的预测误差超过该 head 的鲁棒阈值。
- **stage-transition failure**：在 `(stage_from, action, stage_to)` 上，预测下一 stage / value / risk 与观测不一致。
- episode 仅用于：
  - 限制 context window 不跨局；
  - 去重 `(episode, step)`；
  - 计算需要 episode 终点的目标（如 terminal pain）。

### 3.2 误差 head

| head | 预测 | 目标/观测 | 误差 |
|---|---|---|---|
| `world` | `world.predict(s, a, h)` 的下一状态/观测 | 实际 `s'` / 观测 | 归一化 L2，或分维度 robust z-score |
| `value` | `V(s)` | `r + γV(s')`（TD）或 MC return | `abs(td_target - V(s))` |
| `risk` | `P(pain | s,a)` / horizon risk | 实际 pain / horizon 标签 | Brier / logloss / 校准误差 |
| `stage` | 下一 stage 分布/预测 | 实际 stage id | KL、top-1 mismatch、负 log-likelihood |

V1 建议先接：

- `world`：next-state error；
- `value`：TD error；
- `stage`：若 stage id 可用，接 mismatch；不可用则跳过。

`risk` 目标稀疏，放 V1.1/V2。

### 3.3 归一化

每个 head 维护一个 `RunningScale`：

```python
scale = 1.4826 * MAD(window)
score = abs(error - median) / (scale + eps)
```

- 使用滚动窗口（例如最近 2000 条）或衰减统计；
- 阈值默认 `score >= 2.5`（可配置）；
- 只在 `score` 超过阈值且样本支持足够时记为 failure；
- 不用固定任务阈值，保持任务无关。

### 3.4 复查与衰减

- 每条 failure record 记录 `model_version` 和 `observed_round`；
- 每隔 `recheck_interval` 轮，用当前模型重算一部分记录的 score；
- score 降到阈值以下 → 从 surprise 池淡出；
- 长期未被重访的 stage edge → 置信度按时间衰减。

---

## 4. 数据结构

### 4.1 `RunningScale`

```python
class RunningScale:
    """Robust median/MAD scale for one error head."""

    def update(self, value: float) -> None: ...
    def score(self, value: float) -> float: ...
    def median(self) -> float: ...
    def scale(self) -> float: ...
```

要求：

- 无 NaN/Inf；
- 窗口为空时返回中性 score；
- 可序列化，兼容旧 pickle（新字段用 `getattr` 默认）。

### 4.2 `FailureRecord`

```python
@dataclass
class FailureRecord:
    transition: StateTransition          # 或轻量引用/索引
    context_before: list[StateTransition]
    context_after: list[StateTransition]
    stage_from: int | None
    stage_to: int | None
    head: str                            # world / value / risk / stage
    raw_error: float
    score: float
    model_version: int
    observed_round: int
    attribution: str | None             # 例如 "world", "value", "stale_snapshot"
```

注意：

- `context_steps` 默认 4（前后各 4），可配置；
- context 不跨 episode；
- 存储优先用引用/轻量副本，避免 replay 内存翻倍；V1 可直接持有 transition 对象；
- 记录 `transition_key = (episode, step)` 用于去重。

### 4.3 `StageEdgeStats`

```python
@dataclass
class StageEdgeStats:
    count: int
    error_mean: float
    error_mad: float
    value_error_mean: float
    risk_error_mean: float
    stage_hit_rate: float
    last_seen_round: int
    confidence: float
```

- 按 `(stage_from, action, stage_to)` 聚合；
- 样本不足 `min_stage_count` 时置信度保持中性；
- 可用于采样配额；V2 再用于 planner 置信度。

### 4.4 `PredictionFailureMemory`

```python
class PredictionFailureMemory:
    def __init__(
        self,
        capacity: int,
        *,
        surprise_fraction: float = 0.25,
        context_steps: int = 4,
        error_threshold: float = 2.5,
        recheck_interval: int = 4,
        min_stage_count: int = 16,
        seed: int = 0,
    ) -> None: ...

    def observe(
        self,
        transitions: Sequence[StateTransition],
        system,
        round_index: int,
    ) -> None:
        """Compute pre-fit prediction errors and store surprising transitions."""

    def compose(self, recent_rows: Sequence[StateTransition]) -> list[StateTransition]:
        """Return recent rows plus surprise rows, deduplicated and capped."""

    def recheck(self, system, round_index: int) -> None: ...

    def stats(self) -> dict: ...
```

---

## 5. 记忆与采样

### 5.1 容量

```text
total replay = recent + surprise
surprise_fraction = 0.25（默认，可配置）
```

- `surprise` 按 `(head, stage_from)` 或 `(head, stage_edge)` 分层；
- 每个 stratum 至少保留 1 条，避免被大 stratum 淹没；
- 单 stratum 容量按比例 + 上限；
- 超出时优先保留：
  1. score 高；
  2. 与已有记录 state 距离远（简单多样性，可选）；
  3. 最近未重访的 stage edge。

### 5.2 观测时机

在每轮：

```text
rows = system.collect_round(500)
memory.observe(rows, system, round_index)   # 用当前 snapshot 预测，先于 fit
replay = memory.compose(recent_rows)
system.fit(replay)
memory.recheck(system, round_index)         # 可选，抽样复查
```

关键：`observe` 必须在 `fit` 之前，使用当时用于行动的 value/world/risk；否则误差会被新模型“吃掉”，失去失败信号。

### 5.3 与 recent / failure replay 的关系

三种模式可配置：

| 模式 | 组成 |
|---|---|
| `recent` | 只保留最新 |
| `failure` | 当前 `FailurePreservingReplay` |
| `prediction` | recent + prediction surprise |
| `hybrid` | failure 尾部 + prediction surprise + recent |

V1 先做 `prediction`，与 `failure` 做 A/B；`hybrid` 只在前两者都有增益时再试。

### 5.4 采样

- `compose` 返回去重后的列表；
- 训练时可以直接使用，或按 score 轻度加权（避免高误差样本完全垄断）；
- 高误差上下文要整段保留，避免只拿孤立 transition；
- 每次 fit 的 surprise 总量有上限，防止 replay 被少数失败模式占满。

---

## 6. 归因（为什么预测失败）

V1 只存 **head 归因**：哪个 head 的归一化误差最大。

V2 增加轻量归因：

1. **old/new snapshot**：旧 snapshot 预测更准 → 新模型遗忘/漂移；
2. **short/long history**：长 history 更准 → 缺少时序上下文；
3. **raw/stage abstraction**：同 stage 内误差大 → 状态抽象过粗；
4. **stage edge 稀有**：样本少 → 覆盖不足；
5. **world vs value/risk**：next-state 准但 value 错 → 价值头问题；反过来是世界模型问题。

存储为 `attribution` 字符串/枚举，供：

- replay 分层；
- stage-edge 置信度；
- slot growth / 状态细化的证据；
- 诊断报告。

---

## 7. 集成点

### 7.1 核心

- 新模块：`core/arch/prediction_memory.py`（建议）；
- `SystemConfig` 新字段（默认关闭，旧行为不变）：

```python
prediction_memory: bool = False
prediction_memory_fraction: float = 0.25
prediction_context_steps: int = 4
prediction_error_threshold: float = 2.5
prediction_recheck_interval: int = 4
prediction_min_stage_count: int = 16
```

- `System`/probe 训练循环：
  - `collect_round` 后 `observe`；
  - `compose` 后 `fit`；
  - 可选 `recheck`。

### 7.2 Probe

`probes/architecture_oscillation_50r.py` 新增：

```text
--prediction-memory on/off
--prediction-memory-fraction 0.25
--prediction-context-steps 4
--prediction-error-threshold 2.5
--prediction-recheck-interval 4
```

保留现有：

```text
--failure-replay-fraction
--value-model
--quality-gate
--min-streak
--td-refit-leaves
```

### 7.3 旧 pickle 兼容

- 所有新字段读取用 `getattr(default)`；
- 新类可独立序列化；
- 旧 checkpoint 只评估时不应触发新逻辑。

---

## 8. V1 范围（先做小）

V1 只做：

- transition-level `world` + `value` 误差；
- recent + surprise replay；
- head 归因；
- stage id 可选（有则分层，无则按 head）；
- 不改 planner、不改 value rules、不改 boost。

V1 不做：

- risk calibration 归因；
- stage-edge 置信度进入 planner；
- 复杂多样性聚类；
- 与 failure replay 的 hybrid（先 A/B）。

这样可以把变量控制到最小：**只验证“按预测误差保留 transition”是否比“按 episode 终止 pain 保留尾部”更好。**

---

## 9. 测试

新增 `tests/test_prediction_memory.py`：

1. `RunningScale` 的 median/MAD/score、无 NaN、空窗口；
2. 容量与分层：每个 head/stage 至少一条，超限不爆；
3. context window 不跨 episode；
4. 去重 `(episode, step)`；
5. 观察时机：`observe` 前后模型版本不同，记录使用旧版本；
6. 成功 episode 中的高 value 误差 transition 也能入池（证明不是 episode 级）；
7. 无 stage / 无 world 模型时不崩溃；
8. 确定性：同 seed 同输入，compose 顺序稳定；
9. 旧 pickle 缺新字段时 `getattr` 正常。

集成 smoke：

- 4 tasks × seed0 × 2 rounds，开启 prediction memory，确认训练/评测不崩溃；
- 与 failure replay 的 compose 不重复。

---

## 10. 实验计划与验收

### 基线

- HEAD `35f4917`；
- forest + `--failure-replay-fraction 0.25`；
- 50R 三 seed：mean 1926.4，min 1286.7，cap 0.74；
- s1 是瓶颈：1850.5 / 791 / 0.44。

### Phase 0：观测（不改行为）

- 在现有 4 task 训练中记录 transition-level 误差；
- 离线检查：高误差 transition 是否先于闭环跌落出现；
- 统计 head 分布、stage edge 覆盖、与 terminal failure 尾部重叠率。

### Phase 1：V1 A/B（20R）

矩阵：

| 配置 | replay |
|---|---|
| baseline | failure 0.25 |
| V1 | prediction memory 0.25 |
| V1b | prediction memory 0.35 |

3 seeds × 4 tasks，20R；指标：

- 闭环 mean/min/cap（按任务 cap 归一化）；
- held-out world/value error；
- surprise 池组成；
- 是否出现跨任务回退。

### Phase 2：50R

只有 V1 在 20R 不退化且 s1 改善，才跑 Flappy 3 seed × 50R；再看四任务 50R。

### 验收

- 四任务 20R：没有任何任务 mean/min/cap 显著低于 failure baseline；
- Flappy s1：mean 提升，min/cap 不降；
- surprise 池能覆盖至少两类 head，且不是 terminal failure 尾部的简单复制；
- 关闭 prediction memory 时行为与当前基线一致；
- 旧 checkpoint 可正常评估。

---

## 11. 风险与开放问题

1. **误差自指/噪声**：预测误差可能被模型自身噪声放大；必须用 pre-fit snapshot、鲁棒尺度、复查衰减。
2. **高误差≠有价值**：outlier 可能只是不可预测噪声；用分层配额和重复证据过滤。
3. **stage 不稳定**：taxonomy 未稳定时先做 transition-level，stage 可选。
4. **计算/内存开销**：observe 需要额外 forward；限制记录数、抽样复查。
5. **与 failure replay 重叠**：可能大量重复；用 key 去重，并统计重叠率。
6. **可复现性**：固定 seed、确定性 compose；不要在后台跑时改核心代码。
7. **不要退化成 episode 级**：代码审查时明确禁止用 episode return/终止 pain 作为唯一 failure 定义。

---

## 12. 实施清单

- [ ] 新建 `core/arch/prediction_memory.py`：RunningScale / FailureRecord / StageEdgeStats / PredictionFailureMemory
- [ ] `SystemConfig` 增加 opt-in 字段，默认关闭
- [ ] probe 增加 flags
- [ ] 训练循环接入 `observe → compose → fit → recheck`
- [ ] `tests/test_prediction_memory.py` 9 条单测
- [ ] 4 task × seed0 smoke
- [ ] 20R A/B：failure vs prediction
- [ ] 50R Flappy 3 seed（仅胜出者）
- [ ] 更新 `docs/perf-vs-logic-evaluation-2026-12-10.md` / `TODO.md`
- [ ] 提交使用 `HX370:` 前缀（若为本会话提交）

---

## 13. 参考

- `core/arch/loop.py`：`FailurePreservingReplay`、`SystemConfig`
- `core/arch/forest_field.py`：`LocalForestValue`、value/risk 预测
- `probes/architecture_oscillation_50r.py`：逐轮评测协议
- `docs/perf-vs-logic-evaluation-2026-12-10.md`：性能/逻辑评估结论
- `docs/association-recall-design.md`：共现/联想方向（提议 + 判断）
- `TODO.md`：FailurePreservingReplay 的 50R 结果与根因诊断
