# V4 只给最终反馈时的组合与复用

## 验收问题

上一轮需要先教 A，再教 B。这轮用一个输出端口，直接给 B 的最终标量。系统从原有原子算子、输入和历史中决定如何计算。A 仅供实验结束后核对。基线为本轮工作区中的 `ActivityConfig()`，已包含残差、乘法关联和相似候选去重，不能沿用[上一轮](v4-capability-validation.md)的 0/12。

```python
from core.self_growing.v4 import ActivityConfig, UnifiedSelfGrowingAgent

agent = UnifiedSelfGrowingAgent(
    [f"x{i}" for i in range(6)], ("y",),
    activity_config=ActivityConfig(independent_growth=True, adaptive_history=True),
)
```

两个新选项默认都关闭。以下所有实验都先预测再给真实反馈。冻结评测不学习，前后断言学习器序列化内容一致。

## 一次生长的路径

1. [活动区](../../core/self_growing/v4/activity.py)为候选子式保留规范化表达式、激活、试算投入与验证信用。它可以单独重算子式。正式预测仍执行整条编译好的 Tape，子式没有独立输出权。
2. [双向搜索](../../core/self_growing/v4/growth.py)从目标一侧提出形如 `y ≈ offset + gain × 未知量` 的条件。加减改变偏移，乘法改变倍率。前向一侧提供已有计算及其幅度和平方。在输出空间批量算匹配误差，避免直接除以接近零的输入。搜索没有任务名、变量角色或中间标签。
3. 最多用拟合片内 32 行筛选。匹配的路径由内到外逐项正向试算，和原有提议共用单次正式试算上限。只有拟合胜者接触留出片，随后仍需独立的新样本验证。信用沿实际晋升的计算路径分摊，单个子式的贡献仍是估计量。连续没有确认收益时，分配给反向匹配的次数减少，保留重试机会。
4. 另一个输出可以读取有正信用的暂存子式。若暂存已遗忘，还能从当前可读、近期使用有正净收益且已巩固的无状态规则中取出子式。仅带入表达式，在新样本上重算，遵守新端口的来源限制。新规则必须重新验证。

## 同一个输出，只教最终关系

[单端口对照](../../probes/self_growing/v4_independent_growth.py)分别跑开发种子 171–182 和复核种子 311–322，按种子打乱输入列。两臂各用相同 340 条反馈，只切换 `independent_growth`。同分布与外推各 128 个新输入。训练范围为 [−1.5, 1.5]，外推时每个输入的绝对值在 [1.5, 2.0]。两个集合的平均绝对误差都低于 0.05 才通过。

| 关系 | 开发组，基线 → 新版 | 复核组，基线 → 新版 | 平均账本成本，基线 → 新版 |
|---|---:|---:|---:|
| B = ((a × b)² + d) × c + e | 4 → 12 | 1 → 12 | 52.57 → 8.90 |
| abs(a − b) × (c + d) + e | 0 → 12 | 0 → 12 | 58.76 → 13.06 |
| a × b | 12 → 12 | 12 → 12 | 3.03 → 3.03 |
| 纯噪声，曾有误晋升的种子数 | 0 → 0 | 2 → 1 | 39.99 → 44.23 |

种子 171 在第 110 次反馈晋升 `n29 = add(mul(add(sq(mul(x5,x0)),x4),x3),x1)`。24 组都实际使用了平方乘积。其中 14 组把 A = (a × b)² + d 写进了公式。在冻结后只将 A 的计算结果按样本循环错开一位，1,792 次预测全部改变，选中节点没有切换，MAE 从 0 升到约 1.05。另 10 组没有显式 A，能用分配律展开等形式解出同一关系。

每次最多 72 次额外正向试算，矩阵匹配有额外开销。B 上活动区正向试算总数从 61,567 降到 9,186，同时新增 3,964,752 对匹配。账本按前向试算、上下文和特征向量计费，匹配对数另外记录，不代表两组计算量相同。噪声下新版账本成本约高 10.6%，最终没有活跃的噪声规则。

## 一个子式能否用于新任务

[复用实验](../../probes/self_growing/v4_operand_reuse.py)先教 B，在第 96 和第 340 步各自复制检查点，再用第二个输出学 `abs((a × b)² + d) + f`，每次 170 个新反馈和 128 个同分布留出样本。两臂都能使用整个正式图，只切换能否访问原端口的内部子式。两个检查点来自同一批 24 个模型，不能合计成 48 个独立模型。

| 原任务已学步数 | 关闭内部访问 | 开放内部访问 | 其中新种子 331–342，关闭 → 开放 |
|---|---:|---:|---:|
| 96 | 3/24 | 20/24 | 0/12 → 10/12 |
| 340 | 3/24 | 19/24 | 0/12 → 10/12 |

种子 331 的旧规则是 `((x4 × x3)² + x2) × x5 + x0`。新规则用 `abs((x4 × x3)² + x2) + x1`，留出 MAE 为 0。关闭子式访问时只学出近似关系，MAE 为 0.220。此实验测的是允许访问的净效果，无法把每次调用与从头重新发现完全分开。

## 区分环境切换与较难的输入

[经历选择](../../core/self_growing/v4/fit_history.py)只影响编辑器的拟合视图。按输出端口取已结算样本，在前 70% 中比较相邻两组各 16 次残差，允许每组一次异常。只有误差持续分离，且新片段的平均绝对误差已不优于用该片段的中位数作常量预测，才让编辑器从候选变化点开始拟合。保留全部原始经历、在线信用和休眠唤醒机制。

[切换实验](../../probes/self_growing/v4_fit_history_probe.py)在同一输出上依次学习 A、无关关系、A，种子 211–218 和 411–418。没有给切换信号。每段 170 条，记录首次连续 10 次绝对误差低于 0.05 的起始步。

| 配置 | 新关系 | 回到 A | 新关系留出通过 |
|---|---:|---:|---:|
| 本轮基线 | 130.88 | 6.38 | 16/16 |
| 仅自动分段 | 70.19 | 6.81 | 16/16 |
| 仅双向组合 | 126.50 | 7.19 | 16/16 |
| 两项都开 | 71.06 | 6.63 | 16/16 |

满 128 帧时需要约 55 条新反馈才有足够证据回溯到切换点。两项都开时，回到 A 的 2,048 次留出预测中有 1,920 次使用原节点。稳定 A 和纯噪声均未触发切分。

## 真实行动的检验

[E6 控制实验](../../probes/self_growing/v4_control_capability.py)每个训练种子配 12 个相同的新初态，每局上限 120 帧。初版只看残差升高就切分，原环境在种子 0–5 从 120 降到 103.78 帧。部分高残差来自进入不同初态。加上常量预测对照后，再用以下两批种子冻结评测。

| 训练种子 | 原物理，基线 → 双开 | 翻转后训练 20 局，基线 → 双开 | 不给反馈立即切回旧物理，基线 → 双开 |
|---|---:|---:|---:|
| 0–5 | 120 → 120 | 107.10 → 120 | 8.36 → 3.46 |
| 6–11 | 120 → 120 | 91.11 → 99.14 | 5.26 → 8.36 |

后六个种子翻转后，动作作用方向从 54/72 提高到 59/72。这是小规模环境测试。直接切回旧物理仍会迅速失败。初态没有提供方向变化信号，无法据此判断旧能力是否已经删除。现阶段还没有验证开放文本和更深、多层隐藏条件的泛化能力。

## 复现

在仓库根目录运行。各脚本将逐种子结果写入 `results/self_growing/capability/`。

```powershell
$py = '..\.venv-ft\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONHASHSEED = '0'
$out = 'results/self_growing/capability'
foreach ($suite in 'dev','check') {
    foreach ($arm in 'base','growth') {
        & $py -B probes/self_growing/v4_independent_growth.py --suite $suite --arms $arm --output "$out/independent_${suite}_${arm}.json"
    }
}
& $py -B probes/self_growing/v4_operand_reuse.py --seeds (311..322 + 331..342)
& $py -B probes/self_growing/v4_fit_history_probe.py --seeds (211..218 + 411..418) --output "$out/fit_history_guard.json"
& $py -B probes/self_growing/v4_control_capability.py --seeds (0..5) --output "$out/control_e6_current.json"
& $py -B probes/self_growing/v4_control_capability.py --seeds (6..11) --output "$out/control_check_base.json"
& $py -B probes/self_growing/v4_control_capability.py --growth --adaptive --seeds (0..11) --output "$out/control_final_both.json"
& $py -B -m unittest discover -s tests -p 'test_self_growing_v4*.py'
```
