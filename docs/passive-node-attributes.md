# 分层节点属性与被动反馈层（首版尝试）

本轮把“节点出现状态后被动预测，并把不同属性挂到节点旁边；真实反馈高频比对”做成独立、默认关闭的一层。核心状态 `φ`、输入节点和原有控制路径保持不变。

**预测值不另造预测器**：`prediction` 属性直接使用 V2 已有的预测能力（`RidgeWorldModel` 的世界预测或规则修正后的预测，也支持注入其他 V2 预测器）。被动层只负责触发、属性分层、冻结和反馈结算。

## 1. 分层结构

实现已迁入统一自身接口包 [core/self_interface/passive.py](../core/self_interface/passive.py)；旧 `core/arch/passive_attributes.py` 保留兼容重导出。

```text
核心节点图（NodeBank / State.vector）
        │ 状态出现、共现变化
        ▼
NodeAttributeGraph（按 node_id + kind 分层）
  cooccur          近期共变强度
  association      与当前活跃邻居的有符号关联
  memory           最近记忆状态召回的下一节点值（联想属性）
  memory_match     最近状态相似度（0..1）
  prediction       V2 预测器给出的下一节点值
  prediction_error 上一步真实反馈得到的节点 MAE
  memory_error     记忆联想预测的真实反馈 MAE
  confidence       1 / (1 + 平滑预测误差)
        │
真实下一步状态
        ▼
PassiveAttributeField.settle
  逐节点比较 V2 prediction / memory / persistence 与真实值
  更新误差、置信度、共现/关联、短期记忆
```

- 核心节点 `Node` 不增加字段；属性放在独立的 `NodeAttributeGraph`，通过 `node_id` 和属性类型访问。
- 每个 `PassiveAttribute` 带 `node_id / kind / value / source / clock / pending / count`，预测发出后 `pending=True`，收到真实反馈后结算为 `pending=False`。
- 每个属性的值可以是标量（共现、关联、相似度、误差、置信度）或节点同维向量（记忆值、预测值）。
- `PassiveAttributeField` 的记忆、共现矩阵、误差 EMA 和反馈记录都有容量上限，不含任务 ID 或任务专用分支。
- `memory` 是从已结算历史中做的最近状态联想召回，不是另一个训练出来的预测器；`prediction` 始终来自 V2 预测栈。

## 2. 时序与接入

```python
from core.arch import PassiveAttributeConfig, build_search_system

system = build_search_system(
    env_factory,
    config,
    passive_attributes=PassiveAttributeConfig(
        memory_capacity=64,
    ),
)
```

默认 `passive_attributes=None`，不改变旧路径。

每次 `System.collect_round` 的真实外部步骤：

1. 在 `env.step(action)` 前，用冻结的当前核心状态和本步 V2 预测结果调用 `PassiveAttributeField.issue(state, prediction=v2_prediction)`；若上层的 `predicted` 为空，则直接调用 `self.world.predict(state, action, history)`。
2. `issue` 发布当前节点的共现、关联、记忆、预测、置信度属性，并保存一条待结算预测。
3. 环境返回真实下一步状态后，用真实核心状态调用 `settle(next_state)`；比较 `prediction`、`memory` 和保持当前值的 persistence 基线。
4. 把高频比较摘要写入该步 `row.info["passive_attributes"]`，完整逐节点误差在字段对象和 `feedback` 环形记录中。
5. 下一步的 `issue` 才能看到上一步的反馈结果，保持一步因果边界；`issue` 未结算前再次调用会报错。
6. `System.reset_run_state()` 重置被动层；`System._evaluate` 目前不写入被动证据，保持冻结评测边界。

不改变核心状态，也不授予动作权限：被动预测只是属性层里的影子状态，后续是否被统一模型/控制读取需要单独接线和验证。

## 3. 多样任务探针

新增 [passive_attributes_probe.py](../probes/passive_attributes_probe.py)：

```powershell
.\.venv\Scripts\python.exe -B -m probes.passive_attributes_probe
```

每个任务先用 64 步训练 V2 自己的世界预测器，再清空被动层、运行 96 步测试。和同任务关闭被动层的参考运行核对动作、观测、下一观测完全一致（`reference_actions_match=True` 全部任务）。结果保存在 `results/passive_attributes/probe.json`。

| 任务 | 节点数 | 每步比对次数 | V2 prediction MAE | memory MAE | persistence MAE | 相对持久化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `alternating` | 1 | 96 | 0.0000 | 0.0000 | 1.0000 | +1.0000 |
| `period3` | 1 | 96 | 0.6821 | 0.0000 | 1.3438 | +0.6616 |
| `period4` | 1 | 96 | 0.8524 | 0.0000 | 1.3438 | +0.4914 |
| `two_channel` | 2 | 192 | 0.2715 | 0.0000 | 1.1797 | +0.9082 |
| `delayed_bit` | 1 | 96 | 0.4931 | 0.3438 | 0.5000 | +0.0069 |
| `random_bits` | 1 | 96 | 0.5155 | 0.4844 | 0.5469 | +0.0314 |
| `ramp` | 1 | 96 | 0.0000 | 0.0000 | 0.3333 | +0.3333 |
| `coupled_pair` | 3 | 288 | 0.1534 | 0.0000 | 0.8333 | +0.6799 |

`coupled_pair` 的最终属性快照（预测器类型为 `RidgeWorldModel`）：

```text
cooccur:          node1=0.4151, node2=0.2002
association:      node1=-0.4151, node2=-0.0221
memory_match:     1.0
memory:           node0=[0.0], node1=[1.0], node2=[1.0]
prediction:       node0=[0.0], node1=[1.0], node2=[0.4563]
prediction_error: node0=0.0, node1=0.0, node2=0.5437
memory_error:     node0=0.0, node1=0.0, node2=0.0
confidence:       node0=1.0, node1=1.0, node2=0.6795
```

## 4. 质量审计

[passive_attributes_quality.py](../probes/passive_attributes_quality.py) 直接训练 V2 的 `RidgeWorldModel`，每步用 V2 预测发被动属性，5 个种子、每个任务 warmup 160 步、测试 160 步：

```powershell
.\.venv\Scripts\python.exe -B -m probes.passive_attributes_quality
```

| 任务 | V2 prediction MAE | memory MAE | persistence MAE | skill vs persistence | 改善步占比 | 平均 confidence | confidence/error 相关 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `alternating` | 0.0000 | 0.0125 | 1.0000 | +1.000 | 1.000 | 0.983 | -0.024 |
| `period3` | 0.6677 | 0.0250 | 1.3313 | +0.498 | 0.831 | 0.598 | **+0.567** |
| `noisy_alternating` | 0.2595 | 0.2825 | 0.7563 | +0.656 | 0.756 | 0.789 | +0.025 |
| `random_bits` | 0.5002 | 0.5025 | 0.5250 | +0.046 | 0.525 | 0.662 | +0.009 |
| `biased_bits` | 0.3260 | 0.2625 | 0.3200 | **-0.019** | 0.320 | 0.749 | +0.083 |
| `sticky_bits` | 0.4761 | 0.4863 | 0.6100 | +0.217 | 0.610 | 0.673 | +0.034 |
| `random_walk` | 0.1960 | 0.2567 | 0.1781 | **-0.100** | 0.465 | 0.828 | -0.068 |
| `coupled` | 0.1667 | 0.0146 | 0.8333 | +0.800 | 1.000 | 0.876 | +0.020 |

结论需要区分“预测质量”和“属性可靠性”：

- 在确定性可学习任务上，V2 `RidgeWorldModel` 本身预测质量高，被动层能稳定记录并比较；对周期 2 / coupled 接近完美，对周期 3 等非线性序列依赖 V2 预测器本身的线性限制。
- 在随机/偏置/随机游走任务上，V2 预测没有稳定超过 persistence（`biased_bits` -1.9%，`random_walk` -10.0%），说明不能把这个原型说成通用预测器；它只是诚实记录了 V2 预测的好坏。
- `confidence` 目前**不能作为可靠信号**：随机任务上平均仍有 0.66–0.83，且部分任务 confidence/error 相关为正（例如 `period3` +0.567），不是校准后的概率置信度。
- `memory` 是最近状态召回，不是独立预测器；在重复状态但不同下一值的情境中（随机/偏置/游走）可能不优于 persistence，`memory_match=1.0` 也不代表下一值确定。
- 反馈频率已经满足要求：每个真实步骤都进行了节点级比较；还没有做的是“按可靠性和预算决定哪些属性值得发布/读取”。

## 5. 机制判断与边界

**已经验证：**

- 节点状态确实会自动触发一层被动属性计算；不需要显式选择“开始预测”；
- 共现、关联、记忆、预测、误差、置信度按类型分开保存，不混入核心 `φ`；
- 每个真实步骤都会把上一条预测与实际下一状态比较，而不仅是控制使用时才比较；
- `prediction` 确实来自 V2 的 `RidgeWorldModel` 预测，不再另建 delta/最近邻预测器；
- 被动层开启与否，外部动作、观测序列完全一致，没有篡改控制路径。

**尚未解决：**

- `confidence` 需要按节点尺度和近期基线相对误差校准，当前只是误差 EMA 的倒数；
- 当前每个真实步都会对所有活跃节点计算，尚未按触发强度、误差或预算做稀疏触发；
- 需要给 `memory` 增加多个近邻的一致性和歧义判断，不能把 `memory_match` 当成预测可信度；
- 尚未把经过反馈验证的属性层接入 `UnifiedSelfModel` 或动作决策，也没有在冻结评测路径中做只读 issue/settle 对照；
- 与已有 V4 `PassiveField` 仍是两套入口：V4 管表达式端口的被动试算，这套管 V2 核心节点图的分层属性。
