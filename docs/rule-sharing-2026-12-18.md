# 旧规则怎样迁移到新目标

2026-12-18 · 接续[本地规则档案与算子复测](rule-operator-recall-2026-12-18.md)。

**结论**　同一世界模型的数值输出之间已经可以借用表达式。原规则离开所有短期池后，也能从经历树里找回。合成实验能复现完整的迁移过程。控制任务上尚无稳定的收益，保留为默认关闭的实验选项。

## 从一条实际轨迹看

[经历树探针](../probes/rule_tree_recall.py)给每个坐标一个档案名额，树只保留最近 8 帧在内存。每个样本独立成局。两组都记录事实，只有一组允许发现时反查经历。以种子 401 为例。

1. 坐标 0 从真实样本学到 `(x0+x1)*x2`。目标切换后它失效，最后一次入选在绝对帧 176，当步增益约 −8.83。另一条已验证的 `copy(x3)` 随后挤掉档案中的旧式。
2. 576 个事实后，所有坐标的活动规则和暂存操作数都已经清空。新目标在坐标 1。第 32 个新事实结算后，系统从冷帧 176 取回旧式，把其中的 `x2` 换为 `x3`，再用当前 `x2` 减去结果。新候选为 `x2-(x0+x1)*x3`，初始试算信用为零。
3. 第 33–64、65–96 步分别验证。第 96 步结束才晋升，第 97 步首次作为影子预测胜出，对应帧 672，预测与事实同为约 −0.502205。用原坐标、规则 ID、版本可以反查这次使用。

16 个种子各留出 128 个新样本。训练 96 步或 192 步后，允许查树的组均精确命中 2048/2048，只用单槽档案的组均为 0/2048。计入等待验证的全部 192 步，平均在线 MSE 从 0.88860 降至 0.81902，降低 7.83%。1536 次派生式选用均能反查原始版本。这里有意制造了档案压力，不能用这个比例估算常规控制收益。

## 共享的边界

- 用 `build_search_system(..., residual_rules=True, world_rule_sharing=True)` 开启，自动启用经历树和独立控制审核。范围限于同一银行、同一输入布局的连续目标。搜索代码不检查任务名、坐标含义或奖励。
- [世界规则](../core/arch/world_rules.py)在结算前保存已选中版本的完整公式、输入宽度、签发步与晋升版本。所有坐标结算完成后才建立一次共享快照。本步新晋升的规则从下一步起可见。仿真分支、冻结评估和取消的动作都没有事实信用。
- [共享池](../core/arch/rule_sharing.py)交替取最近晋升的公式和较早的树记录，跳过本地已有、正在试算及冷却的公式。每个目标至多取 `2 × width` 条，默认 12。排序以近期使用和当前残差为依据。尚未实现按上下文相似度遍历整个历史库。借来的 `baseline` 始终绑定当前目标自己的背景预测。
- [反向索引](../core/arch/rule_history.py)用 `(coord, rule_id, version)` 区分版本。`rule_frames(..., as_source=True)` 给出直接派生的使用帧。`recent_rule_uses` 在去重和限额之前按绝对帧、签发时间及已知版本过滤。JSON 恢复时从经历重建索引。没有完整公式和时间的旧记录只保留审计用途。索引内存随命中数增长，每条带公式的命中通常有一个 8 字节地址和一个 8 字节时间，另计来源地址及容器开销。
- [搜索器](../core/arch/residual_search.py)先排好本地候选。共享最多占用一个原有名额，保护本地首位、已入选的本地召回和单独预留的条件重试名额。常规名额已满时，外来公式需要在发现窗内平均优于首位，且对末位逐条不差。发现窗不计入验证。仍须用接下来的两个真实窗口独立通过验证，期间重拟合会使这次借用失效。控制权另按跨局审核决定。

## 为什么要保护本地提议

[跨坐标探针](../probes/rule_coordinate_transfer.py)打乱输入列和目标顺序，每种条件用 16 个种子。首版只按发现窗均值竞争。在延迟控制的种子 7301 上，第 128 步一条借用挤掉普通本地候选，自己没有晋升。保留本地候选时，它在第 192 步晋升，后续又被召回并组合为条件式。只看借用本身的某一步得失会漏掉整条后续路径。

| 策略 | 合成组合、换槽组合、仿射校准各自在第 96 步后精确命中数 | 40 组控制轨迹中的跨坐标提议 / 晋升 |
| --- | --- | --- |
| 关闭共享 | 0 / 0 / 0 | 0 / 0 |
| 直接按均值竞争 | 2048 / 2048 / 2048 | 147 / 7 |
| 只填空位 | 0 / 0 / 0 | 1 / 0 |
| 当前保护方案 | 2048 / 2048 / 2048 | 1 / 0 |

当前方案在带干扰源时仍能达到同样的合成命中数。直接重复原式时各组都会独立学会。纯噪声下没有跨坐标晋升。每种条件的精确阈值为绝对误差小于 `1e-9`。

[同轨回放](../probes/rule_upgrade_audit.py)固定实际动作、背景预测、重拟合边界和真实后继，共 42,690 步。这里只比较本地档案和跨坐标档案。首版让 DelayedCartPole 的 MSE 从 9.96568e−7 升到 1.00073e−6。Flappy 的 MSE 仅下降 1.47e−10。当前保护方案下，四个任务逐种子与关闭共享时相同。两个单输出任务没有跨坐标来源。

[完整训练及控制复核](../probes/rule_control_audit.py)接入了经历树。四个任务各训练 5 个模型，逐种子的审核决定和 16 个留出世界回报都与本地方案一致。唯一通过审核的模型也没有使用借来的规则，不能把回报变化计为共享的贡献。

## 被挡下的公式是否值得再试

[独立回放](../probes/rule_deferred_audit.py)只读取发现时冻结的表达式，跟踪随后两个窗口和额外 32 步。它不改变本地队列、信用或动作。每轮最多记录一条均值优于末位但被保护条件挡下的公式。

| 任务 | 延后记录 | 不同来源与绑定 | 完整双窗 | 达到验证条件 | 同时平均胜过全部本地候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DelayedCartPole | 89 | 45 | 80 | 5 | 4 |
| Flappy | 30 | 20 | 28 | 1 | 0 |

同一绑定有 10 次验证窗口重叠。通过条件的 6 次里，只有 5 次还有同一背景下完整的第三窗，其中 3 次继续优于实际预测。两次得到保护后真正晋升的本地末位都在种子 7301，两次竞争的外来公式都没有通过后续验证。离线满足条件不等同于正式晋升，尤其不能推断改变后续规则谱系后的净收益。

### 新种子复核

固定上述方案，另录 DelayedCartPole 和 Flappy 各 5 个种子，共 10,661 步。所有模型都没有正式发出跨坐标试算，逐种子 MSE 仍与本地方案一致。DelayedCartPole 延后 45 次，涉及 24 组绑定，39 次有完整双窗。其中 3 次达到验证条件且平均优于同批全部本地候选。继续看 32 步，种子 12301 的两次仍有益，12701 的一次转负。Flappy 没有均值超过本地末位的延后记录。

**下一步**　优先验证能否把这条离线检查变成有界的旁路试算。保持本地三个名额不变，单独预算一条冻结公式，在后续真实轨迹上同期比较。需要同时记录额外成本、本地规则后代是否仍在、换背景后的表现以及独立控制审核。当前版本仅记录延后事件，未赋予它信用或控制权。

## 复测

报告保存在 `results/feedback_integrity/rule_context/`。前三种策略的历史实验见 `coordinate_transfer.json`、`coordinate_v2.json` 和 `share_v1.json`、`share_v2.json`，当前版本报告见 `coordinate_v3.json`、`share_v3.json`、`tree_recall_final.json`、`deferred_final.json`、`shared_control_final.json`。以下命令用新文件名复测当前版本。历史同轨检查需要前一轮保留的 `upgrade_base` 和 `upgrade_batch.json`。

```powershell
$py = '..\.venv-ft\Scripts\python.exe'
$out = 'results/feedback_integrity/rule_context'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py -B -m unittest tests.test_world_rule_sharing tests.test_rule_history_index
& $py -B -m probes.rule_coordinate_transfer --out "$out/coordinate_check.json"
& $py -B -m probes.rule_tree_recall --out "$out/tree_check.json"
& $py -B -m probes.rule_upgrade_audit --share --check-local "$out/upgrade_batch.json" --out "$out/share_check.json"
& $py -B -m probes.rule_deferred_audit --out "$out/deferred_check.json"
& $py -B -m probes.rule_control_audit --share --out "$out/control_check.json"
```

新种子结果为 `share_unseen.json` 与 `deferred_unseen.json`。没有原始回放时，以下命令也可独立运行。每次录制选用新目录，避免覆盖事实。

```powershell
$fresh = @('--seeds', 12101, 12301, 12501, 12701, 12901, '--tasks', 'DelayedCartPole', 'Flappy',
           '--directory', "$out/facts_$(Get-Date -Format yyyyMMdd_HHmmss)")
& $py -B -m probes.rule_upgrade_audit --record @fresh
& $py -B -m probes.rule_upgrade_audit --share @fresh --out "$out/share_new_check.json"
& $py -B -m probes.rule_deferred_audit @fresh --out "$out/deferred_new_check.json"
```
