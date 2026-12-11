# 联想 / 共现方向设计（Association & Recall）

> 状态：设计记录，待实施。  
> 日期：2026-12-11  
> 关联文档：`docs/prediction-failure-memory-design.md`（预测失败记忆）

---

## 1. 本质目的

共现不是为了“记住谁和谁一起出现过”，而是为了让**孤立的特征/节点通过经验获得联想能力**：

```text
当前只观测到少量节点/特征
→ 通过历史共现，激活一组相关的节点/阶段/动作
→ 快速生成候选（提议）
→ 用支持度、置信度、风险做初筛（判断）
→ 再交给慢速搜索/forest/planner 做精细评估
```

也就是说，共现记忆应该承担两个角色：

1. **提议（proposal）**：在完整搜索之前，快速给出“可能相关的节点/阶段/动作/缺失特征”；
2. **判断（judgment）**：给候选一个经验性的可信度/风险/合理性分数，用于早筛、排序或否决。

它不是 episode 记忆，也不是简单的 replay 统计；它是**经验形成的关联先验**。

---

## 2. 与 transition / prediction failure 的关系

| 机制 | 回答的问题 |
|---|---|
| `transition/action` 边 | 下一步会去哪？ |
| 共现 association | 谁和谁通常一起出现/一起变化？ |
| 预测失败记忆 | 这次预测为什么错？哪里缺少证据？ |
| 联想检索 | 当前线索能激活哪些相关节点/阶段/候选？ |

三者关系：

```text
transition：时间推进
association：同一时刻/邻域的关联
prediction failure：关联或转移预测出错时的归因
associative recall：用关联先验快速提议和判断
```

**association 是联想的基础，但只有 association 边还不够；必须有检索/扩散/提议/判断。**

---

## 3. 旧代码参考

旧代码里已经有一套较完整的实现：

### 3.1 Jaccard 共现强度

`core/legacy/modules/static_graph_strengths.py::learn_static_strengths`

- 输入：每个 state 的 active node 集合；
- 统计 pair 共现；
- `strength = cooccurrence / (count_a + count_b - cooccurrence)`；
- `min_support` / `min_association` 过滤；
- 结果作为只读 overlay，不改运行时 graph。

### 3.2 扩散激活 / 静态闭包

`core/legacy/modules/static_transition.py::endogenous_transition`

- 从 active seeds 出发；
- 只走 association / membership / derivation；
- **明确不走 transition 边**；
- `max_steps`、`decay`、`min_strength` 控制扩散；
- 返回每个节点的激活强度。

### 3.3 联想式价值

`core/legacy/substrate_nodes.py::_association_value_table`

- 对每个节点，统计其后 `window` 帧内出现的后继节点；
- 用后继的 alive/quality 做加权价值；
- `association_values` / `association_support`；
- `association_value_batch` 作为 `value_readout="association"`。

这套旧实现说明：联想可以同时服务**表示、提议和价值判断**，不只是图统计。

---

## 4. 当前代码现状

`core/arch/edges.py` 已有：

- `association`：对称共现，非因果；
- `transition` / `action`：有向时间转移；
- `derivation` / `membership`。

但当前只到“记录”：

- `observe_state_transition` 只对**同一步内发生变化的 node**建立 association；
- 权重是 `support/(support+1)`，没有 Jaccard；
- `FeatureGraph.from_edge_bank` 把 association 变成 shadow composition，planner 不遍历；
- 没有多跳扩散；
- 没有 association value readout；
- 没有 cue→检索→提议/判断 API。

---

## 5. 设计原则

1. **任务无关**：不依赖任务名、固定维度、人工风险标签。
2. **局次不敏感**：episode 只用于上下文边界，不作为关联单位。
3. **对称非因果**：association 只表示共现，不表示时间方向；方向和动作留给 transition/action。
4. **经验可累积**：support、Jaccard/PMI、时间衰减、不确定性。
5. **可提议也可判断**：不仅返回关联节点，还要返回可信度/风险/支持度。
6. **分层**：node → region → stage；联想可以跨层，但必须显式标注层。
7. **可回退**：先只读/特征，验证有效后再影响 planner。

---

## 6. 数据结构与 API

### 6.1 `AssociationEdge`

```python
@dataclass
class AssociationEdge:
    source: int
    target: int
    kind: str                  # node / region / stage
    support: int
    strength: float            # Jaccard / PMI / conditional prob
    uncertainty: float
    last_seen: int
    context: dict              # stage/region/action/outcome stats
```

- 对称：source/target 排序；
- `strength` 必须做基础频率归一化，避免高频节点支配；
- `uncertainty` 由 support/recency 决定；
- 可带 outcome 统计（pain/dopamine）做风险联想。

### 6.2 `AssociationBank`

```python
class AssociationBank:
    def observe_active_set(self, nodes, *, stage=None, region=None,
                           round_index=0, outcome=None): ...
    def associate(self, cue_nodes, *, depth=2, decay=0.5,
                  top_k=16, min_strength=0.05): ...
    def propose(self, cue_nodes, *, kind="node", top_k=8): ...
    def judge(self, cue_nodes, candidate, *, kind="node") -> dict: ...
```

`associate` 返回：

```text
[(node_id, activation, support, uncertainty, path)]
```

`propose` 返回候选及其分数；`judge` 返回：

```text
plausibility, confidence, support, risk, uncertainty
```

### 6.3 共现采集

不是只看“变化的节点”，而是：

- 同一状态中共同 active 的 node/region/stage；
- 时间窗内（±k 步）共同出现；
- 同一 stage edge 上的共现；
- 共变（co-change）作为其中一种，但不是唯一；
- 成功/失败上下文作为 outcome 统计，不作为唯一失败标签。

---

## 7. 提议（Proposal）

联想应该能快速给出候选，降低搜索成本：

- 缺失特征：当前观测不完整时，激活可能相关的节点；
- 候选阶段：当前 stage 可能进入哪些 stage；
- 候选动作：关联的 action/edge 给出动作先验；
- 候选轨迹/分支：给 planner 提供种子，而不是从零 beam；
- replay/探索优先级：关联弱/覆盖低的区域优先补样本。

提议的输出必须带：

- `support` / `confidence`；
- `uncertainty`；
- 关联路径/来源（可解释）；
- 风险/outcome 统计（可选）。

---

## 8. 判断（Judgment）

联想不仅提议，还要做快速判断：

- 候选是否“像”当前上下文（association plausibility）；
- 支持度是否足够（support/uncertainty）；
- 关联是否只在高频节点上成立（Jaccard/PMI 归一化后仍强？）；
- 是否与风险/失败 outcome 关联；
- 是否需要交给慢速模型做最终判断。

判断结果可用于：

- planner 早筛/排序；
- 低置信度时提高风险权重；
- 否决明显不合理的候选；
- 触发预测失败记忆/补采样。

---

## 9. 与预测失败记忆的结合

```text
transition 预测失败
→ 检查该 transition 的 cue nodes 的 association 覆盖
→ 若关联缺失/矛盾：记录 missing_association
→ 召回相关节点/阶段，补 context
→ 进入 surprise replay / world/value 训练
→ 下一轮重新评估关联强度
```

这能回答“为什么预测失败”：

- 是 world model 错？
- 是 value/risk 错？
- 还是当前 cue 没有关联到正确的上下文/阶段？

association 提供“应该关联到谁”，prediction failure 提供“这次关联/预测是否失败”。

---

## 10. 分层联想

三层可以逐步做：

1. **node 级**：当前 factor 节点共现；
2. **region 级**：同一区域/邻域的节点共现；
3. **stage 级**：stage 节点/阶段转移的共现。

注意：

- node/region 关联用于表示补全和局部提议；
- stage 关联用于分层转移提议；
- 不要用 stage 关联替代 transition；两者语义不同。

---

## 11. 实验计划

### Phase 0：只读审计

- 从现有 4 task 训练中记录 active sets / regions / stages；
- 统计 Jaccard 共现、support、频率分布；
- 检查：高关联节点是否真的能预测下一步 active 节点/stage；
- 与 terminal failure replay 尾部对比覆盖。

### Phase 1：联想检索离线评估

- 给定 cue（当前 active nodes），`associate` 返回 top-k；
- 指标：missing node recall/precision、stage proposal accuracy、候选排序；
- 不改变训练/行为。

### Phase 2：作为特征/提议

- 将联想激活作为 world/value/risk 的额外特征；
- 或作为 planner 候选种子；
- 3 seeds × 4 tasks × 20R，检查 no-regression。

### Phase 3：判断/门控

- 用 association confidence 做候选早筛/风险加权；
- 与 prediction failure memory 联动；
- 50R Flappy + 四任务回归。

### 验收

- 离线：top-k 联想能显著提高缺失节点/stage 的召回；
- 闭环：四任务无回退，Flappy s1 有改善；
- 关联特征不是简单重复 transition/action 边；
- 关闭联想时行为与当前基线一致。

---

## 12. 风险与开放问题

1. **共现 ≠ 因果**：不要用 association 替代 transition/action。
2. **高频节点支配**：必须 Jaccard/PMI/条件概率归一化。
3. **支持度阈值**：太低会引入噪声，太高会漏掉稀有但有用的关联。
4. **时间衰减**：旧关联可能失效，需要 recency/decay。
5. **跨任务**：每个 run 的 association bank 独立；不要跨任务共享未验证的关联。
6. **过拟合**：联想特征要 held-out 验证，不能只看训练集。
7. **stage 不稳定**：stage 关联要等 taxonomy 相对稳定后再接。
8. **计算成本**：扩散 depth/top-k 要受限，避免 planner 爆炸。

---

## 13. 实施清单

- [ ] `AssociationEdge` / `AssociationBank`（或扩展 `EdgeBank`）
- [ ] active set / region / stage 共现采集
- [ ] Jaccard/PMI 权重 + support/uncertainty/decay
- [ ] `associate` / `propose` / `judge` API
- [ ] 只读审计探针
- [ ] 离线 top-k 评估
- [ ] 特征/提议接入（opt-in）
- [ ] 与 prediction failure memory 联动
- [ ] 3 seeds × 4 tasks × 20R
- [ ] 50R Flappy + 四任务回归
- [ ] 文档与 `HX370:` 提交

---

## 14. 参考

- `core/legacy/modules/static_graph_strengths.py`：Jaccard 共现
- `core/legacy/modules/static_transition.py`：扩散闭包
- `core/legacy/substrate_nodes.py`：association value
- `core/arch/edges.py`：当前 typed edge bank
- `docs/prediction-failure-memory-design.md`：预测失败记忆
