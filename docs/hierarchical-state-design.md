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

---

## 2. 当前进度

截至提交 `77f2a31`，本地 `main` 领先 origin 29 个提交。默认栈未接新组件。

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

- 43/43 相关测试通过（predictive state、history、event、outcome、search stack）；
- 默认栈不变；
- push 仍被网络阻塞，本地 `ahead 29`。

---

## 3. 与目标设计的差距

当前组件仍是 flat compressor + flat outcome head，和目标层级设计有四个差距：

1. **没有真正的 parent/child taxonomy**
   - 现在只有全局压缩状态，没有“父约束更少、子约束更多”的节点。

2. **没有逐节点静态特征提取**
   - 现在是全局 feature/projection；没有 child 局部表层/少数深层、parent 再抽象的机制。

3. **没有 per-edge 小而精转移**
   - 现在是全局 ridge/logistic；没有每条 edge 独立的小模型、precision/support 门控。

4. **没有 parent 深层特征**
   - 现在父层没有“从多个 child 稳定特征继续深挖”的能力；特征维度也没有按节点自适应。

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

### P0：taxonomy 数据模型 + precision 审计

- 在 Flappy 的 5D 充分状态上，定义通用 child 约束候选（变化点/相位/对齐等，但特征本身通用）；
- 为每条 child→child 转移拟合小的局部模型；
- 输出 per-edge precision/support；
- 与 flat `PredictiveState` 对比；
- 验收：per-edge 高精度 edge 占比、support 分布、是否出现明确的可拆分结构。

### P1：precision-first 拆分/合并

- 低精度 edge 拆分 child；
- 高精度、共享特征的 child 合并/抽象成 parent；
- 对比拆分前后的 per-edge precision 和全局误差；
- 验收：拆分后目标 edge precision 提升，且 support 足够。

### P2：parent 静态特征再提取

- parent 从 child 稳定特征中提取共性；
- 允许新增深层特征；
- 做 parent 深层特征 ablation；
- 验收：parent 转移精度/覆盖率优于“只用 child 特征”的基线。

### P3：value/risk 与闭环

- value/risk 按节点/edge 训练或条件化；
- 多步 lookahead 替代 greedy one-step；
- 只在闭环 A/B 不劣于 baseline 时接 planner；
- 默认仍不接线。

---

## 6. 当前未决与风险

- stage transition 链长仍不足，h>=4 统计支撑弱；
- child 约束的通用发现方式还未定；
- parent 深层特征容易过拟合，需要 support/ablation；
- 自监督反馈在稀疏任务上信息不足；
- 闭环 greedy 已证明“离线 value 好 ≠ 控制好”；
- 默认栈不能因实验机制被污染。

---

## 7. 结论

当前已经完成：

- 界限清理与基础转移精度复核；
- 通用状态压缩、history/event 消融；
- 自监督 value/risk（quadratic 已跨任务优于 mean）；
- 长程状态与闭环诊断。

下一阶段的主线不是继续加 flat head，而是：

> **建立 precision-first 的 parent/child 状态 taxonomy：每个 child 转移小而精；parent 从多个 child 的稳定特征中再抽象、继续深挖；特征维度与层级由 precision/support 决定，而不是由固定降维目标决定。**

这与默认栈保持隔离；任何 planner 接线都必须等 taxonomy、value/risk 和闭环 A/B 同时通过。

---

## 8. 代码落点与接口

第一版不要改默认栈，先做只读/离线组件。

### 8.1 文件规划

```text
core/arch/state_taxonomy.py
  StateNode            节点：约束、父/子、特征提取器、边
  EdgeModel            单条 edge 的局部模型
  StateTaxonomy        构建、拆分、合并、诊断
  PrecisionReport      per-edge precision/support

probes/architecture_state_taxonomy.py
  合成 switching system + Flappy + 对比 flat PredictiveState

tests/test_state_taxonomy.py
  约束边界、per-edge precision、拆分/合并、无任务 token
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

@dataclass
class EdgeModel:
    src: int
    dst: int
    feature_spec: FeatureSpec
    model: object
    precision: float
    support: int
    residual_summary: dict

class StateTaxonomy:
    def fit(self, states, actions, episodes, events=None, feedback=None): ...
    def assign(self, states) -> np.ndarray: ...
    def predict(self, state, action): ...
    def split(self, node_id, constraint): ...
    def merge(self, node_ids): ...
    def diagnostics(self) -> dict: ...
```

约束先用通用形式：

```text
Constraint(feature, op, threshold)
op ∈ {"<=", ">="}
```

feature 可以是低层维、通用派生特征、或父节点稳定特征；不能是任务语义 token。

### 8.3 与现有组件的职责边界

| 组件 | 在层级系统中的职责 |
|---|---|
| `PredictiveState` | 可作为低层充分状态压缩器/edge 的 fallback；不是 taxonomy 本身 |
| `HistoryContext` | 当 child/edge 输入非 Markov 时的可选输入 |
| `EventContext` | 当事件提供状态外信息时的可选 edge 输入 |
| `OutcomeHead` | 节点/edge 级 value/risk；先离线，后闭环 |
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
5. 只有 ablation 证明 deep features 有增益时才保留。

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
   - child 必须满足 parent；不能出现跨父约束的样本。
4. 源码守卫：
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
- 拆分后加权 precision 提升 ≥ `min_gain`（建议 0.02–0.05）；
- parent deep feature ablation 有稳定增益；
- 两任务都不退化；
- 默认栈仍未接线；
- 闭环 A/B 通过后才允许 planner opt-in。

---

## 11. 近期提交计划

按可独立 review 的小步走：

1. **Commit 1：数据模型 + precision 审计**
   - `core/arch/state_taxonomy.py` 的 dataclass/API；
   - 只读 probe：在合成系统和 Flappy 上输出 per-edge precision/support；
   - 不实现拆分。

2. **Commit 2：precision-first 拆分**
   - 通用 `Constraint` 生成；
   - split gain/support 门控；
   - 合成 switching system 测试；
   - 对比 flat 模型。

3. **Commit 3：父节点特征抽象**
   - stable child features；
   - parent deep features；
   - ablation；
   - 验证“父不是子的简单子集”。

4. **Commit 4：Flappy/第二任务 smoke + 文档**
   - 同一 API 跨任务；
   - 失败边界和 support 报告；
   - 不接 planner。

5. **Commit 5（仅当门槛通过）：opt-in planner A/B**
   - 多步 lookahead / value/risk；
   - 同 seed 闭环对照；
   - 默认仍关闭。

---

## 12. 反模式（明确不要做）

- 不要假设 parent 是 child 的特征子集；
- 不要用固定维度/固定层数；
- 不要用全局 NMSE 代替 per-edge precision；
- 不要把低 support edge 混进平均指标；
- 不要用任务特定 token 生成约束；
- 不要在 taxonomy 未稳定前接 planner；
- 不要用一次 split 的结果选机制。
