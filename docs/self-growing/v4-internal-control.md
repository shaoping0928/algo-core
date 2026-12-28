# V4 内部规则如何获得决策权

本轮围绕一次预测展开，检查系统能否感知自己的计算、提出替代计算，并从后续事实中学习哪些计算值得继续使用。

## 运行接口

```python
from core.self_growing.v4 import PassiveConfig, UnifiedSelfGrowingAgent

ag = UnifiedSelfGrowingAgent(
    ["x"], enable_self_meta=True, passive_config=PassiveConfig(), seed=0,
)
f = ag.predict([0.25])
print(f.formal_preds, f.review)
ag.settle(f, 0.5)
r = ag.kernel.regulation
print(r.counts, r.last)
print(ag.graph.experience.latest("y"))
```

开启 `enable_self_meta` 时，新的流式学习器默认创建一个非递归[内部学习器](../../core/self_growing/v4/regulation.py)，使用相同的 Tape、节点图、影子验证和生命周期。可显式设 `enable_regulation=False` 做消融。被动响应由 `PassiveConfig` 单独开启。旧检查点没有内部学习器时按原配置恢复，避免加载过程悄悄改变行为。

## 一次预测到下一次决策

1. [内核](../../core/self_growing/v4/kernel.py)在事实到达前锁定正式、影子、被动和内部计算。每步最多复核一个保留、唤醒或记忆读取机会。休眠规则仅私下执行无状态计算。一次计算失败后，下个已结算事件仍能轮到其他规则。
2. 观测包括规则的使用量、收益、成本、记忆距离和近期被动响应。控制中的动作分差、候选数、搜索成本等要等原事件结算后，才可以通过后续事件的历史摘要读取。输入权限对派生依赖、休眠唤醒和正式使用都有效。
3. `reuse` 学习同一事实下对照损失减去候选损失及计算代价。预测端口按绝对误差或 Brier 损失结算。内部程序须已巩固，且在该种操作上累积的预测误差低于预测零收益的误差，才能影响控制。使用记忆时可以退回原规则，唤醒还需该休眠节点自身取得正收益。
4. `study` 对真正发出的提议独立保留预测，后续按候选身份结算实测收益和研究成本。新增[同起点配对研究](v4-paired-study.md)将实际改选权交给经过后续验证的单项效用差。关闭 `enable_paired_study` 时仍按原路径比较两份绝对收益预估，只有已巩固的预测支持变体更好且收益为正才会改变方案。
5. `reuse` 反馈远多于 `study`。内部图在固定总容量内优先移除样本最多的端口中最早的单标签记录，避免慢反馈在凑齐拟合样本前被冲掉。外部时序图维持原先的时间窗口。
6. [经历树](../../core/self_growing/v4/experience.py)按端口独立推进。相邻等长块合并，保留目标、残差和内部信号的统计摘要。`latest(port)` 读各层最近完成的块，`children(port, block)` 查子块，`graph.recall_frame(step)` 查原始帧。明细过期返回 `None`。控制回放通过 `origin_step` 指向实际决策，终止与截断分别处理。这里的树按数量汇总，未实现按语义自动分段。

## 哪些限制仍由程序提供

| 边界 | 当前做法 |
| --- | --- |
| 事实和计算 | 外部结果及可观测的内部操作结果提供标签。模拟可以提出计算，不能把未采取的外部动作当做已知回报。 |
| 初始化与安全 | 固定原子、可用操作、预算上限、输入权限、计算成本、验证和容量限制。无学习证据时沿用原有调度和唤醒逻辑。 |
| 自主调整 | 选择何时保留、唤醒、放弃记忆覆盖和采用研究计划变体。现有冷启动调度仍有手工阈值、探索策略和优先级。搜索时域与外部动作集合也由配置提供。 |
| 因果顺序 | `preview` 不推进。`advance` 只推进时钟和临时状态并收取计算成本，不给新信用。`allow_edits=False` 保留事实学习并停止新增提议。延迟收据适用于无情景记忆的无状态预测。 |

## 验证入口

```powershell
$env:PYTHONHASHSEED = '0'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& ..\.venv-ft\Scripts\python.exe -B -m unittest discover -s tests -t . -p 'test_self_growing_v4*.py'
& ..\.venv-ft\Scripts\python.exe -B -m unittest tests.test_reaction_terminal_probe tests.test_self_growing_reaction
& ..\.venv-ft\Scripts\python.exe -B -m probes.self_growing.v4_internal_control --workers 12 --seeds 10 11
```

重点回归见[内部学习](../../tests/test_self_growing_v4_regulation.py)、[控制轨迹](../../tests/test_self_growing_v4_control_paths.py)、[反馈时钟](../../tests/test_self_growing_v4_feedback_clock.py)和[表达式复用](../../tests/test_self_growing_v4_expression_replay.py)。真实任务见[验证脚本](../../probes/self_growing/v4_real_tasks_validation.py)。R1 对同分取期望并区分命中与召回。R2 去除重复样本。R3 测试已有预测的置信度校准。R4 子进程接收调用者的学习基座快照。

## 机制复核

- **收益归属**。受控测试给每次提议相同的调度奖励，独立提供随一个操作开关改变的验证收益。90 条研究收益与 720 条普通复核交错到达，窗口总容量为 128。内部图学出 `2 * focus_tail - 1`，主动改选 18 次。这里的收益函数为测试注入，只证明系统能把验证结果转化为后续选择。
- **自然切换**。两路连续输入，三个阶段各 90 步，目标从乘积切换到绝对值，再切回乘积。种子 0 和 11 的内部图各复核 214 次，均未获得改选权。开启后预测误差保持不变，计费成本分别从 26.84 升至 49.65、从 22.27 升至 43.37。短流中内部计算有实际成本。
- **倒立摆**。`lag=2`，种子 0，训练 30 局，随后冻结 5 局。排查中，缺少 `dx0` 使每个动作都返回相同均值。把它误判为无法控制会封禁 `12.7 * sq(s2) - 2.43 * s0 + 0.089`。修正后，第 9 局末这条规则从休眠恢复。搜索平局处理仍以可观测的动作差异为依据，限制风险和价值表达式的输入则需要已有转移支持。该配置的冻结均值从回归时的 50 帧恢复到 151 帧。这是一个固定种子的回归检查。

## 真实任务配对结果

[配对脚本](../../probes/self_growing/v4_internal_control.py)在同样的基座快照、训练样本和种子 10、11 上，保持 `enable_self_meta=True`，只切换 `enable_regulation`。每格是两次结果的平均值，方向为关闭 → 开启。表中第三列与第四列分别加载已有学习基座和额外开启被动响应。

| 验证项 | 冷启动 | 学习基座 | 学习基座加被动响应 |
| --- | ---: | ---: | ---: |
| 检索 MRR@10，越高越好 | 0.25235 → 0.22225 | 0.18675 → 0.18675 | 0.23605 → 0.16055 |
| 混合运算 MAE，越低越好 | 15.9342 → 13.90575 | 23.2866 → 23.2866 | 35.05505 → 35.05505 |
| 中文预测校准 Brier，越低越好 | 0.19725 → 0.16230 | 0.13160 → 0.13160 | 0.13295 → 0.13030 |

在学习基座加被动响应下，检索退化和校准改善都集中于种子 10。该种子的检索 MRR@10 从 0.3292 降至 0.1782，种子 11 两侧均为 0.1429。只有两个种子，无法判断总体收益。

上述 18 条开启内部控制的训练流共记录 1,430 次有学习依据的保留评审、710 次有学习依据的召回评审和 74 次实际唤醒。共 420 次研究收益结算，实际改选研究方案为 0，已学会的记忆读取干预也为 0。不能把评审次数解释为决策收益，也不能把受控测试的改选次数算到真实任务里。逐种子记录、基座和源码摘要在 `results/self_growing/v4_internal_control_paired.json`。

控制侧另以 3 局训练和 2 局冻结检查山地车与飞行任务。冻结期间训练计数、端口证据和经历树均未增加。山地车两局均未达标，飞行两局均为 27 帧、零通过。此检查仅验证接线，未复跑完整 R4。
