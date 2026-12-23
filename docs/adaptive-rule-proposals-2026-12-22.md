# 把规则提议优先留给误差大、信用低的预测

2026-12-22，接续[已验证规则的退役与恢复实验](operator-retirement-audit-2026-12-22.md)。

后续实验把判断细化到[同一规则在不同输入区域的准确性与信用](regional-rule-proposals-2026-12-22.md)。本文保留整窗设置作为对照。

**先判断现有预测是否还需要改进，再决定是否展开一次完整搜索。** 稳定阶段允许少提议，发现反例时按原周期恢复。训练仍然逐步核对真实结果。此次改动已接入通用单目标残差搜索和多坐标世界模型，显式启用。未改变离散规划、指针搜索或控制授权门槛。

## 如何分配预算

[AdaptiveProposalConfig](../core/arch/discovery_budget.py) 的默认实验设置如下。所有判定只使用实际反馈前发出的预测和随后结算的损失。

| 观察条件 | 处理方式 |
| --- | --- |
| 已经完全预测正确，原有搜索没有待解决的误差 | 沿用原行为 |
| 最近一个完整窗口始终由同一条仍活跃的规则胜出，背景版本相同，至少 8 次有效观察 | 继续检查准确性和信用 |
| 严格优于背景的次数占比至少 90%，累计损失不超过背景的 10%，最近一个搜索周期内没有带误差的持平或失利 | 每 4 个常规周期复查一次，其他周期跳过大规模搜索 |
| 首次学习、胜者切换、背景重拟合、低信用、误差过大或有近期反例 | 原周期完整搜索，仍受原有可用容量约束 |

这里的准确性以同一批事实上的相对损失衡量。10% 是损失比阈值，不能解释为分类正确率。信用衡量规则相对背景赢了多少次。两者缺一不可。对同一输出有多个轮流获胜的规则时，暂时保留完整探索。

[残差搜索](../core/arch/residual_search.py)与[属性搜索](../core/arch/property_memory.py)共用这一判定。降频期间，已签发的候选和已经预约的快筛继续试用，现有规则的积分、退役、归档和算子资格照常更新。重复查询搜索资格不消耗证据。

[多坐标世界模型](../core/arch/world_rules.py)可以把同一步省下的普通试用名额分给仍需探索的坐标，每个接收方最多多一个名额。有多个接收方时，优先考虑上次获得额外名额最早的坐标。没有合格候选时允许空置，不跨步累积，不降低验证门槛。控制策略仍需单独审核。

## 合成配对实验

[探针](../probes/adaptive_proposal_probe.py)使用 2201–2216 共 16 个种子。每轮窗口 12 步，常规搜索间隔 12 步，最多提议 3 条规则。目标从带小噪声的 `x0+x1` 切换为 `x3−x2`。对照两组逐样本输入、噪声和目标相同。下表的两项额外对照都从第一阶段的检查点独立分支。

| 阶段 | 固定搜索次数 | 自适应搜索次数 | 正式候选数，固定 → 自适应 |
| --- | ---: | ---: | ---: |
| 初学 36 步 | 48 | 48 | 144 → 144 |
| 稳定 120 步 | 160 | 48 | 480 → 144 |
| 规律切换后 60 步 | 80 | 48 | 240 → 144 |
| 再稳定 96 步 | 128 | 32 | 384 → 96 |
| 低信用对照 72 步 | 96 | 96 | 288 → 288 |
| 高误差对照 72 步 | 96 | 96 | 288 → 288 |

两个稳定阶段的搜索次数由 288 降至 80，减少 **72.22%**。整条主训练流由 416 降至 176，减少 57.69%。每个种子各阶段的在线 MSE 与原组相同。16 个种子中，两组都在切换后的第 12 步进行首次搜索，第 48 步首次达到连续一个窗口的累计损失不超过背景 1% 的恢复标准。搜索次数的降幅不能直接换算为运行时间的降幅。

低信用组预测很准，但只有 66.7% 的事实严格优于背景。高误差组有 97.1% 的事实胜过背景，但累计损失比仍为 18.68%。两组都没有降频。单目标实验只检验降频，多目标名额分配由世界模型实验和[混合目标测试](../tests/test_adaptive_proposals.py)覆盖。

## 原控制任务复测

沿用上轮已开启学习算子的两个任务，种子 22101–22103，各 4 轮、每轮 384 步。

| 任务 | 原完整搜索 → 新完整搜索 | 省下的搜索 | 额外分配名额 | 提议总数 | 晋升事件 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MountainCar | 226 → 224 | 2 | 2 | 629 → 625 | 39 → 39 |
| Flappy | 352 → 352 | 0 | 0 | 13 → 13 | 0 → 0 |

两次降频发生在 MountainCar 的种子 22101。两个坐标各让出一次搜索，也各获得过一个额外名额。训练事件与部分内部规则编号出现变化，18 个检查点的实际评估轨迹摘要和回报全部一致。Flappy 尚未形成足够稳定的预测。控制任务没有显示回报提升，现阶段不宜把合成任务的节省比例外推到真实控制。

## 使用与复现

```python
from core.arch import AdaptiveProposalConfig, ResidualRuleSearch, build_search_system

policy = AdaptiveProposalConfig()
learner = ResidualRuleSearch(proposal_config=policy)
# 多坐标系统沿用调用方现有的环境工厂和配置
system = build_search_system(factory, config, residual_rules=True, world_rule_proposals=policy)
```

使用 `AdaptiveProposalConfig(redistribute=False)` 可以单独测试降频。省略配置保持原搜索行为。

```powershell
.\.venv\Scripts\python.exe -B -m probes.adaptive_proposal_probe --seeds 16
foreach ($seed in 22101,22102,22103) {
    .\.venv\Scripts\python.exe -B -m probes.rule_trajectory_audit --tasks MountainCar Flappy --rounds 4 --seed $seed --transition-operators --adaptive-proposals
}
.\.venv\Scripts\python.exe -B -m unittest tests.test_adaptive_proposals tests.test_adaptive_proposal_probe
```

本地 `results/transition_operators/adaptive.json` 保存分种子数据，`adaptive_control<seed>.json` 记录各坐标预算。固定对照采用同目录的 `control<seed>.json`，可按[原控制实验](learned-transition-operators-2026-12-22.md#复现)重建。
