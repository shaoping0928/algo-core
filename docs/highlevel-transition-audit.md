# 高层状态转移学习初探（2026-12-07）

这份审计按“高层是低层特征的凝练、且不依赖低层 context”的设计来做，不再用 success/lift 作为选择目标。

## 1. 模型

- 低层：Flappy 的 6 维观测；
- 阶段段：由 `StageBridge` 的 admitted cuts 切分；
- 高层状态：段内低层特征的均值（context-free condensation）；
- 高层动作：段内 flap rate（动作摘要）；
- 转移模型：

```text
s_h' ≈ T_h(s_h, a_h)
```

- 线性 ridge，训练/测试按 episode 划分，训练 196 个 transition，测试 92 个；
- 指标：`nmse`（按训练方差归一化的 MSE）、MAE、feature stability、omitted-feature leakage；
- 负对照：打乱 next state 后 full nmse。

## 2. 数据

```text
behavior: random 25% + scripted flap
frames: 12000
episodes: 151
admitted: done, pain, regime_enter, regime_exit
transitions: 288
train/test: 196 / 92
```

## 3. 结果

### 3.1 full 模型

```text
full 6 dims: nmse=0.2272, mae=0.0413
no action:   nmse=0.2853
shuffled:    nmse=0.9531
```

动作摘要带来约 `0.058` 的 nmse 改善，负对照接近 1，说明转移模型确实学到了结构。

### 3.2 子集压缩

| 子集 | 维度 | self nmse | full nmse | leakage (max |corr|) | stability |
|---|---:|---:|---:|---:|---:|
| `[3,4,5]` | 3 | 0.153 | 0.331 | 0.321 | 0.254 |
| `[1,3,4,5]` | 4 | 0.232 | 0.263 | 0.266 | 0.293 |
| `[0,3,4,5]` | 4 | 0.188 | 0.284 | 0.079 | 0.279 |
| `[0,1,3,4,5]` | 5 | 0.241 | **0.2272** | **0.046** | 0.307 |
| `[0,1,2,3,5]` | 5 | 0.241 | **0.2272** | 0.046 | 0.307 |
| full `[0,1,2,3,4,5]` | 6 | 0.241 | 0.2272 | — | — |

关键：

- **5 维可以完全替代 6 维**：`[0,1,3,4,5]` 的 full nmse 与 full 模型相同（0.2272），leakage 只有 0.046；
- **4 维不够**：最好的 4 维 `[1,3,4,5]` full nmse 0.263，且 omitted dim0 的 leakage 0.266；
- **3 维明显不够**：full nmse 0.331，leakage 0.321；
- 当前 6 维 low-level mean 中，2 和 4 基本重复，所以真正可去掉的只有 1 维。

## 4. 结论

1. **高层转移本身是可学的**：full nmse 0.227，打乱目标 0.953，action 有增益；
2. **当前“段均值”特征的压缩性很弱**：只能从 6 维压到 5 维，4 维就损失明显；
3. **“确定的低维高层状态”还没有出现**：5 维子集是统计上充分的，但不像一个强凝练；
4. 问题不在 success/lift，而在低层特征本身缺少可压缩结构。

## 5. 通用特征库 + 前向选择

维数不预设。对每个 segment 计算 universal 特征（任意 segment 都有定义）：

- `mean_d`：段均值；
- `std_d`：段内标准差；
- `delta_d`：段末减段首；
- `range_d`：段内 max-min；
- `diff_i_j`：两个维度的均值差。

共 39 个候选。按 episode 分 train/val/test（167/60/61），在 val 上做 greedy forward selection，test 只做最终评估。

选择过程：

```text
dim 1  mean_0      val .645  test .675
dim 2  diff_0_4    val .441  test .453
dim 3  mean_5      val .339  test .371
dim 4  range_1     val .268  test .306
dim 5  diff_1_3    val .219  test .225
dim 6  delta_3     val .186  test .196
dim 7  delta_1     val .171  test .182
dim 8  delta_2     val .155  test .159
dim 9  diff_1_4    val .146  test .151
dim 10 std_1       val .145  test .1482
dim 11 diff_0_5    val .145  test .1483
```

对照：

- action-only：test `0.873`；
- full 39 维库：test `0.1479`；
- shuffled target：test `1.0001`。

## 6. 解释

- 加入 std/delta/range/跨维差后，高层转移误差从 mean-only 的 `0.227` 降到 `0.148`；
- 10 维已经接近 39 维全库，之后基本饱和；
- 所以“相关特征”大致在 **8–10 维**，不是固定的 3–5 维；
- 选出的特征是混合的：`mean/diff/range/delta/std`，不是原始坐标子集；
- omitted `range_5/std_5` 等仍有约 `0.269` 的 residual correlation，说明还有上下文没被完全吸收；
- 当前瓶颈仍是**低层特征提取/压缩**，而不是转移模型本身。

## 7. 下一步

- 用更小的前缀（8–10 维）作为高层状态候选；
- 分 target/视角做特征选择，而不是只做一个全局 6 维目标；
- 加入更多 universal 段特征，降低 residual leakage；
- 在高层转移误差稳定且 leakage 可接受之前，不接 value/planner 默认栈。

## 8. Per-view 特征选择

把每个低层 target 维当成一个“视角”，分别做同样的 universal 特征选择：

| view | 维数 | test nmse | full-bank | action-only | leakage |
|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 0.099 | 0.097 | 1.264 | 0.320 |
| 1 | 6 | **0.501** | 0.491 | 0.679 | 0.244 |
| 2 | 7 | 0.058 | 0.058 | 0.614 | 0.227 |
| 3 | 9 | 0.087 | 0.087 | 0.924 | 0.329 |
| 4 | 7 | 0.058 | 0.058 | 0.614 | 0.227 |
| 5 | 8 | 0.044 | 0.044 | 0.879 | 0.334 |

选出的特征不同，例如：

- view 0：`mean_0, delta_3, delta_1, mean_1, range_1, range_0, diff_3_5, delta_4`
- view 1：`range_1, diff_0_1, delta_1, diff_0_2, delta_2, std_1`
- view 2/4：`mean_4, std_2, mean_0, delta_1, delta_2, diff_3_5, range_1`
- view 5：`mean_5, delta_3, delta_1, diff_1_5, range_1, diff_0_4, std_0, std_1`

观察：

- 维数不是固定的：每个视角 6–9 维；
- 不同视角选出的特征明显不同，符合“按视角抽取”；
- view 1 的转移误差 0.501 远高于其他视角（0.04–0.10），说明当前 universal 段特征不足以描述这个视角；
- view 2 和 view 4 完全重复，低层存在冗余；
- residual leakage 仍有 0.227–0.334，说明当前高层状态没有完全吸收 omitted context。

结论：

> “按视角选特征”是可行的，而且维数自然落在 6–9。
>
> 但当前特征库对 view 1 不够，对多数视角仍有明显 context leakage。
> 下一步应增加时序/lag 特征、跨段特征或非线性项，优先解决 view 1 和 leakage，而不是固定维数。

## 9. 加入时序特征后的 per-view 结果

在 39 维特征库上增加 slope、mean_abs、diff_std、mean_diff、diff_range，得到 69 维 universal bank，重复 per-view 选择：

| view | 维数 | test nmse | 上一版 | leakage |
|---:|---:|---:|---:|---:|
| 0 | 11 | 0.0865 | 0.099 | 0.344 |
| 1 | 17 | **0.4278** | 0.501 | 0.303 |
| 2 | 7 | 0.0580 | 0.058 | 0.223 |
| 3 | 15 | 0.0779 | 0.087 | 0.337 |
| 4 | 7 | 0.0580 | 0.058 | 0.223 |
| 5 | 9 | 0.0380 | 0.044 | 0.306 |

观察：

- 时序特征让 view0/3/5 变好；
- view1 从 0.501 降到 0.428，但仍然显著最难，需要 17 维；
- 维数变成 7–17，进一步说明“视角决定维数”；
- leakage 没有明显下降（0.21–0.34），说明增加时序特征并不自动吸收 omitted context；
- view2/4 完全重复，低层冗余仍然存在。

结论：

> 时序特征有增益，但 view 1 不是靠加更多段统计特征能解决的。
>
> 当前瓶颈更像“这个视角需要隐藏状态/非线性 dynamics”，而不是“特征维数不够”。

## 10. 完整 held-out 评估

在同样 288 transitions（167 train / 60 val / 61 test）上补：

- 统一 test 口径的 action-only baseline；
- one-step nmse；
- 两步 feature-space rollout nmse；
- 高斯 NLL、z-score std、90% coverage；
- 独立的 return-to-go value head（与 transition 误差分开）。

| view | 维数 | one-step | action-only | rollout2 | zstd | coverage90 | value nmse | value mean-baseline |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11 | 0.0865 | 0.9488 | 0.5240 | 1.04 | 0.92 | 0.657 | 0.842 |
| 1 | 17 | **0.4278** | 0.7652 | 0.5746 | 1.02 | 0.92 | 0.646 | 0.842 |
| 2 | 7 | 0.0580 | 0.5062 | 0.2958 | 0.99 | 0.92 | 0.674 | 0.842 |
| 3 | 15 | 0.0779 | 1.1616 | 0.4591 | 1.06 | 0.89 | 0.644 | 0.842 |
| 4 | 7 | 0.0580 | 0.5062 | 0.2958 | 0.99 | 0.92 | 0.674 | 0.842 |
| 5 | 9 | 0.0380 | 1.0545 | 0.3910 | 1.03 | 0.85 | 0.651 | 0.842 |

解释：

- one-step 对多数视角很好，view1 仍明显困难；
- action-only 统一 test 后仍为 0.51–1.16，说明高层状态特征有实质增益；
- 两步 rollout 误差 0.30–0.57，明显高于 one-step，多步累积是下一瓶颈；
- 用 val 残差估 sigma 后，zstd 0.99–1.06、coverage 0.85–0.92；view5 coverage 0.85、view3 0.89，整体比之前的 train 自估更可信；
- value head 只从均值基线 0.842 降到 0.64–0.67，提升有限。

关键结论：

> 转移预测好，不等于 rollout 好，也不等于 value 判断好。
>
> 这三个目标必须分别学习、分别评估。

## 11. 下一步

1. 在训练里加入 multi-step rollout loss，而不是只做 one-step 监督；
2. value head 使用独立的 return/credit 目标，不与 transition nmse 混用；
3. view 1 需要 hidden state 或非线性 dynamics；
4. planner 接线继续暂停，直到 rollout 和 value 都有稳定收益。

## 12. 共享状态基 vs per-view 特征集

前面的 per-view 选择每个视角一套特征。这里改为选一个 **shared basis**：所有视角共用同一组 universal 特征，目标是最小化所有 view 的平均 one-step 误差。

shared basis 选到 13 维：

```text
mean_0, diff_0_4, mean_5, diff_1_3, range_1,
delta_3, delta_1, delta_2, diff_1_4,
diff_range_1, mean_diff_1, mean_abs_5, diff_0_5
```

| 指标 | shared 13D | per-view | full 69D |
|---|---:|---:|---:|
| 全体 one-step | 0.1312 | — | 0.1247 |
| view0 | 0.0917 | 0.0865 | — |
| view1 | 0.4533 | 0.4278 | — |
| view2 | 0.0575 | 0.0580 | — |
| view3 | 0.0852 | 0.0779 | — |
| view4 | 0.0575 | 0.0580 | — |
| view5 | 0.0419 | 0.0380 | — |
| rollout2 | 0.3902 | 0.2958–0.5746 | — |
| value nmse | 0.6339 | 0.644–0.674 | — |

观察：

- shared basis 13 维与 full 69 维的全体 one-step 只差 `0.0065`；
- 对每个 view，shared 比 per-view 只差 `0.003–0.025`；
- shared rollout2 `0.3902` 比多数 per-view rollout 更好（view2/4 除外，它们是重复的简单 view）；
- shared value `0.6339` 略好于 per-view value `0.644–0.674`；
- view1 仍然是最难的，shared `0.4533`。

结论：

> **一个共享的 13 维高层状态是可行的，不需要每个视角各自一套特征。**
>
> 代价是每个 view 的 one-step 略差，但 rollout/value 更统一、更好。
>
> 当前剩余瓶颈是 view1 的可预测性、派生特征的闭合性，以及 value 仍然偏弱。

## 13. 闭合状态基试验

用“one-step + λ × reconstruction”选择闭合基（λ=0.5），与 shared 13D、full 69D 比较：

| 变体 | 维数 | one-step | reconstruction | rollout2 | value nmse |
|---|---:|---:|---:|---:|---:|
| shared | 13 | 0.1327 | 0.0288 | **0.3859** | **0.6339** |
| closed | 21 | **0.1273** | **0.0026** | 0.3939 | 0.6581 |
| full | 69 | 0.1248 | 0.0019 | 0.3930 | 0.6611 |

closed 基选到 21 维；它的 one-step 和 reconstruction 都优于 shared，但：

- rollout2 没有改善（0.3939 vs 0.3859）；
- value 反而略差（0.6581 vs 0.6339）；
- full 69 维的 one-step/reconstruction 最好，但 rollout/value 也不优于 shared。

结论：

> **闭合性不是当前 rollout/value 的主要瓶颈。**
>
> 把重建误差从 0.0288 降到 0.0026，并没有让多步或 value 变好。
>
> 共享 13 维目前是最平衡的状态基。

这说明瓶颈更可能在：

1. 多步 dynamics 本身（误差累积、训练目标只有 one-step）；
2. view1 的隐藏状态/部分可观测；
3. value 需要独立的学习目标；
4. 高层动作 `a_h` 仍只是 flap rate，不是真正的宏动作。

## 14. 机制实现诊断：stage / duration / history / nonlinearity / 时间稳定性

### 14.1 stage identity 与 duration

| 模型 | nmse | view1 |
|---|---:|---:|
| global | 0.1316 | 0.4444 |
| + source-stage one-hot | 0.1244 | 0.4057 |
| + duration | 0.1321 | 0.4540 |
| + stage + duration | 0.1222 | 0.4106 |
| per-stage | 0.1220 | 0.4205 |

- stage 混合有一点影响（约 0.007–0.010 nmse）；
- duration 没有帮助；
- per-stage 受小样本限制（regime_exit 只有 12 train / 6 test）。

### 14.2 一段 history

| 模型 | nmse | view1 |
|---|---:|---:|
| current | 0.1316 | 0.4444 |
| + previous segment basis | 0.1344 | 0.4656 |

一段历史没有帮助，view1 反而更差。

### 14.3 非线性

| 模型 | features | train | test | view1 |
|---|---:|---:|---:|---:|
| linear | 14 | 0.1696 | **0.1316** | **0.4444** |
| quadratic | 105 | 0.1296 | 0.1402 | 0.5124 |

quadratic 明显过拟合；在这个数据量下，“非线性”不是答案。

### 14.4 每个 view 的时间稳定性

| view | target std | within std | between std | noise ratio | autocorr | persistence nmse | best corr |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.138 | 0.039 | 0.100 | 0.39 | 0.75 | 1.17 | 0.84 |
| 1 | 0.069 | 0.058 | 0.140 | 0.42 | **-0.19** | **9.78** | 0.55 |
| 2 | 0.158 | 0.035 | 0.122 | 0.28 | 0.88 | 0.63 | 0.88 |
| 3 | 0.149 | 0.039 | 0.122 | 0.32 | 0.80 | 1.00 | 0.86 |
| 4 | 0.158 | 0.035 | 0.122 | 0.28 | 0.88 | 0.63 | 0.88 |
| 5 | 0.215 | 0.039 | 0.194 | 0.20 | 0.93 | 0.48 | 0.94 |

关键：

- view1 的 autocorr 是 **-0.19**，persistence nmse 是 **9.78**；
- 其他 view：autocorr `0.75–0.93`，persistence `0.48–1.17`；
- view1 的 target std 只有 0.069，within std 0.058，说明它更像快变/振荡量，而不是段均值慢状态；
- 当前实现把所有 view 都当成“段均值慢变量”来建模，这正是不理想的地方。

结论：

> **高层特征准入缺少时间稳定性判据。**
>
> view1 不应该和慢变量一样进入同一个段均值状态；它要么被排除，要么用 phase/oscillator/更高时间分辨率单独建模。
>
> 这也解释了为什么加 history、stage、duration、quadratic 都不能救 view1。

## 15. Hybrid discrete-stage + continuous-feature 模型

当前实现把所有 stage transition 混在一个连续回归里。这里显式拆成：

1. **stage classifier**：从当前 basis/action/source stage 预测 destination stage；
2. **continuous head**：用 basis + action + destination stage one-hot 预测下一特征。

结果：

```text
stage classifier accuracy = 0.951
majority baseline          = 0.557
```

| 模型 | nmse | view0 | view1 | view2 | view3 | view4 | view5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| global | 0.1316 | 0.1044 | 0.4444 | 0.0524 | 0.0930 | 0.0524 | 0.0430 |
| predicted destination | **0.1250** | 0.0938 | 0.4354 | 0.0495 | 0.0831 | 0.0495 | 0.0386 |
| oracle destination | **0.1035** | 0.0733 | 0.3620 | 0.0451 | 0.0653 | 0.0451 | 0.0301 |

结论：

- 离散 stage transition 本身高度可预测（95.1%）；
- 显式加入 destination stage 后，连续预测从 `0.1316` 降到 `0.1250`；
- oracle destination 可到 `0.1035`，说明 predicted 与 oracle 的差距主要来自 5% 的 stage 误分类，以及连续头还没有按 stage 对分别建模；
- view1 即使 oracle destination 仍是 `0.362`，说明它还有 fast/oscillatory 残差，需要单独状态。

因此正确的机制实现应是：

```text
discrete stage transition (classifier)
  + continuous feature update conditioned on destination stage
  + fast-view separate state
```

而不是一个全局连续回归。

## 16. Stage-conditioned 连续头

在 hybrid 基础上试 per-stage 连续头（小样本 stage 自动回退 global）：

| 模型 | nmse | view0 | view1 | view2 | view3 | view4 | view5 | heads |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| global | 0.1316 | 0.1044 | 0.4444 | 0.0524 | 0.0930 | 0.0524 | 0.0430 | — |
| predicted dst one-hot | 0.1250 | 0.0938 | 0.4354 | 0.0495 | 0.0831 | 0.0495 | 0.0386 | — |
| oracle dst one-hot | 0.1035 | 0.0733 | 0.3620 | 0.0451 | 0.0653 | 0.0451 | 0.0301 | — |
| **predicted dst head** | **0.1180** | 0.0843 | 0.4126 | 0.0523 | 0.0724 | 0.0523 | 0.0343 | regime_enter, regime_exit |
| oracle dst head | **0.0923** | 0.0614 | 0.3223 | 0.0450 | 0.0551 | 0.0450 | 0.0250 | regime_enter, regime_exit |
| **source head** | **0.1163** | 0.0883 | 0.3875 | 0.0542 | 0.0770 | 0.0542 | 0.0365 | regime_enter, start |
| soft stage | 0.1903 | 0.1408 | 0.6667 | 0.0741 | 0.1277 | 0.0741 | 0.0583 | — |

关键：

- per-destination head 比 one-hot 条件化更好：`0.1250 → 0.1180`；
- **source head `0.1163` 是目前最好的可部署变体**，因为 source stage 在决策时已知；
- oracle destination head 到 `0.0923`，说明 destination stage 预测和连续头还有上限；
- soft stage 变差，原因是 train 用真 one-hot、test 用预测分布，分布不一致；
- view1 在 source head 下 `0.3875`，oracle destination 下 `0.3223`，仍然明显高于其他 view。

结论：

> 连续特征更新应至少按 source stage 分头。
>
> destination stage 作为离散转移预测仍然有价值，但不应直接把 soft 概率喂给连续头。
>
> view1 仍需要单独的 fast state。

## 17. Fast view 分离

shared basis 只用慢 view（0,2,3,4,5）选择，排除 view1：

| basis | 维数 | global nmse | source head nmse | view1 |
|---|---:|---:|---:|---:|
| all views | 13 | 0.1316 | 0.1163 | 0.3875 |
| slow views only | 12 | 0.1286 | 0.1170 | 0.3958 |

- slow views only 让 view0/view3 略好；
- 整体 source head 反而略差；
- view1 没有自动变好（单独模型 AR(2)/delta 也只到 0.43–0.49）。

结论：fast view 分离本身收益很小；view1 需要不同表示，而不是仅仅从 shared basis 中移除。

## 18. Stage mixture-of-experts

每个 destination stage 一个连续 head，按 classifier 概率加权：

| 模型 | nmse | view1 |
|---|---:|---:|
| global | 0.1316 | 0.4444 |
| hard predicted dst head | **0.1180** | 0.4126 |
| oracle dst head | **0.0923** | 0.3223 |
| mixture t=0.5 | 0.1192 | 0.4190 |
| mixture t=1.0 | 0.1377 | 0.4991 |
| mixture t=2.0 | 0.1516 | 0.5598 |

soft mixture 没有优于 hard argmax。原因：

- classifier 概率不够校准；
- 连续 head 训练在 true stage 上；
- 加权混合会把错误 stage 的预测带进来。

结论：destination stage 用 hard argmax 或 source head 更稳，不采纳 soft mixture。

## 19. 当前最优可部署形态

```text
source-stage-conditioned continuous head
  + destination-stage classifier for discrete forecast only
  + view1 separate fast state
```

数值上：

- source head `0.1163`；
- hard predicted destination head `0.1180`；
- oracle destination `0.0923` 是上限参考，不是可部署结果。

下一步：

1. 用 source head 做 multi-step rollout；
2. view1 用 phase/oscillator 或更高时间分辨率单独建模；
3. value 在 source-conditioned state 上独立学习；
4. 不采纳 soft mixture，也不继续只做特征扩展。

## 20. Source-head multi-step rollout

用 source heads 预测 next basis，再 decode 到 next means：

| 模型 | one-step | rollout predicted | rollout teacher |
|---|---:|---:|---:|
| global | 0.1339 | 0.3757 | 0.3757 |
| source head | **0.1176** | 0.4240 | 0.3665 |

观察：

- source head 把 one-step 从 `0.1339` 降到 `0.1176`；
- 但 **predicted-stage rollout 反而变差**（0.4240）；
- teacher-forced stage rollout 0.3665，只比 global 略好；
- view1 的 rollout 误差仍在 `1.2–1.4`，主导整体；
- 排除 view1 的慢 view 平均 rollout：global 约 `0.193`，source teacher 约 `0.197`，没有实质提升。

结论：

> one-step 分头会过拟合；多步 rollout 需要显式 multi-step loss 和 stage 不确定性处理。
>
> 不能把 one-step 的 source-head 收益直接当成多步收益。

下一步应：

1. 训练 multi-step loss（stage + feature）；
2. 对 stage 预测保留分布/beam，而不是 argmax；
3. view1 单独 fast state；
4. value 独立。

## 21. Top-k stage beam rollout

在 source-head 两步 rollout 上，把 argmax stage 换成 top-k 概率分支：

| mode | nmse | per_dim |
|---|---:|---|
| argmax | 0.4240 | [0.3215, 1.3711, 0.2205, 0.2802, 0.2205, 0.1301] |
| top2 | 0.4829 | [0.3708, 1.6969, 0.2013, 0.2796, 0.2013, 0.1477] |
| top3 | 0.5049 | [0.3787, 1.5463, 0.2816, 0.3702, 0.2816, 0.1710] |
| teacher stage | **0.3665** | [0.3216, 1.2162, 0.1961, 0.1567, 0.1961, 0.1123] |

结论：

- top-k/概率加权没有帮助，反而更差；
- 错误 stage 分支的连续预测会把误差带进来；
- teacher stage 仍然最好，说明 stage 预测误差是真实瓶颈；
- view1 仍然主导 rollout 误差。

所以：

> 不能靠 soft/top-k beam 绕过 stage 错误。
>
> 需要更好的 stage transition 学习（多步/校准），以及 view1 的 fast state。
>
> 当前不应把 stage beam 当作 rollout 的解决方案。

## 22. 界限质量与最基础转移精度复核

前面的结论都建立在 admitted cuts 切出的 288 条 transition 上。这里先回到最基础的问题：这些界限是否真的切出了稳定状态，以及最基础的 `s_h -> s_h'` 到底有多准。

诊断代码：

- `probes/architecture_highlevel_boundary_quality.py`
- `probes/architecture_highlevel_basic_accuracy.py`
- `probes/architecture_highlevel_boundary_cleanup.py`

全部只读，不改默认栈。

### 22.1 界限与数据量

```text
frames=12000, episodes=508
segments=1322, accepted=788
cuts=835 (regime_enter 652, regime_exit 183)
transitions=288, non-skipped=268
episodes with transitions=151
segment length: mean 9.6, median 4, p90 23, max 76
segment length <=2: 31.5%; <=5: 57.6%
cut gap <=1: 5.6%; <=2: 31.5%; <=3: 44.1%; <=5: 57.6%
opposite-signal reversal within 2 steps: 10.7%
cuts per episode: 1 个 343 局, 2 个 18 局, 3 个 113 局, 4 个 13 局, 5 个 13 局
```

关键不是“288 条 transition”，而是：

- 只有 `151 / 508` 局产生了 transition；
- `20 / 288` 条 transition 跨过了一个被丢弃的短段（skipped）；
- 约三分之一 segment 只有 1–2 步，超过一半不超过 5 步；
- 10.7% 的 cut 在 2 步内被反向信号撤销。

当前 `min_separation` 是“状态变化幅度阈值”，不是“两次 cut 之间的最小时间间隔”；在线检测没有 refractory/debounce。

### 22.2 界限对比与段内稳定性

1 步变化（按每维平均步长归一化）：

| 指标 | cut | non-cut | ratio |
|---|---:|---:|---:|
| 1 步变化（每维归一化） | 2.25 | 1.00 | **2.25** |
| 3 步窗均值变化 | 3.12 | 2.65 | 1.18 |
| 5 步窗均值变化 | 2.88 | 2.51 | 1.15 |

按 view 看 1 步 ratio：view1 为 `4.88`，view0/3/5 约 `2.20`，view2/4 为 `1.00`。cut 确实对应一个更大的单步跳变，但把窗口拉到 3–5 步后，非界限位置的状态变化几乎一样大。

相邻段均值差（Cohen's d，按段内 std 归一化）：

| 对比 | mean abs d | 说明 |
|---|---:|---|
| 相邻段（boundary） | 3.35 | 跨界 |
| 段内前后半段 | 2.64 | 同一段内部 |
| 段内奇偶交替 | 0.22 | 高频噪声 |
| 非相邻段 | 6.93 | 时间更远 |

边界只比“同一段前后半段”的差异大 27%。段内不是稳定值，而是持续漂移：

| view | linear R² | drift fraction | 段内 autocorr |
|---:|---:|---:|---:|
| 0 | 0.78 | 0.50 | 0.92 |
| 1 | 0.57 | 0.42 | 0.70 |
| 2 | 1.00 | 0.57 | 1.00 |
| 3 | 0.78 | 0.50 | 0.92 |
| 4 | 1.00 | 0.57 | 1.00 |
| 5 | 0.78 | 0.50 | 0.92 |

view2/4 是严格线性移动通道；view0/3/5 也以线性漂移为主。段均值因此同时编码了“状态”和“段长/相位”，不是稳定的 stage state。view1 的段间 autocorr 为 `-0.53`，仍然是最特殊的快变量。

段均值本身的估计噪声不大：ICC 为 `0.81`（view1）和 `0.99+`（其他 view），noise ratio 为 `0.19`（view1）和 `<0.012`（其他）。所以问题不是“均值估不准”，而是“段内不平稳 / 表示选错”。

界限复现性（用 70% episode 重新 fit StageBridge，再在同一 replay 上检测）：

| tolerance | F1 | signal match |
|---|---:|---:|
| 0 步 | 0.753 | 0.994 |
| 1 步 | 0.882 | 0.991 |
| 2 步 | **0.897 ± 0.121** | 0.989 |
| 5 步 | 0.911 | 0.990 |

5 次重拟合里 4 次阈值在 `0.248–0.264`，1 次漂到 `0.411`（F1@2 降到 `0.655`）。界限大体可复现，但阈值选择并不稳。

### 22.3 最基础转移精度（raw 6D 段均值）

10 个 episode split，train 60% / val 20% / test 20%，NMSE 按 train target variance 归一化：

| 模型 | nmse | std | view1 |
|---|---:|---:|---:|
| train mean | 1.0624 | 0.1528 | 1.17 |
| persistence | 2.3623 | 0.2113 | 10.30 |
| action only | 0.9168 | 0.1378 | 0.90 |
| state | 0.3071 | 0.0852 | 0.85 |
| state + action | **0.2806** | 0.0770 | 0.74 |
| state + source stage | 0.2583 | 0.0750 | 0.69 |
| state + action + source stage | 0.2454 | 0.0726 | 0.67 |
| + oracle destination | 0.2157 | 0.0580 | 0.51 |
| sampling-noise reference | 0.0134 | 0.0010 | — |

配对增益：

- action：`-0.0265 ± 0.0116`，10/10 split 改善；
- source stage（在 action 之上）：`-0.0352 ± 0.0137`，10/10；
- oracle destination（在 source stage 之上）：`-0.0297 ± 0.0197`，10/10。

但排除 20 条 skipped transition 后，`state + action + source stage` 与 `+ oracle destination` 完全相等（都是 `0.21935`）。也就是说，oracle destination 的增益全部来自那 20 条“跳过短段”的样本，而不是稳定的 destination 效应。

### 22.4 最基础转移精度（universal basis，逐 split 重选）

每个 split 在 train/val 上重新做共享特征选择，再在 test 上评估；不是固定用 seed 0 的 13 维：

| 模型 | nmse | std | view1 |
|---|---:|---:|---:|
| basis | 0.1933 | 0.0669 | 0.70 |
| basis + action | **0.1820** | 0.0667 | 0.63 |
| basis + action + source stage | **0.1714** | 0.0641 | 0.58 |
| + oracle destination | 0.1481 | 0.0509 | 0.49 |
| raw state + action | 0.2806 | 0.0770 | 0.74 |

配对增益：

- action：`-0.0113 ± 0.0025`，10/10；
- source stage：`-0.0106 ± 0.0063`，9/10；
- oracle destination：`-0.0233 ± 0.0147`，10/10。

重要修正：

- 逐 split 选出的 basis 维数是 `11–19`，不是一个稳定的 13 维；
- 之前单次 split 的 `0.1316` 比 10-split 均值 `0.1820` 低约 `0.75σ`，属于偏乐观的抽样；
- 因此后续机制收益如果只有 `0.01` 量级，不能仅凭单次 split 判断。

window 分段（20 步）的 `basis + action` 为 `0.3039 ± 0.1001`；随机边界（保持每局 cut 数）raw `state + action` 为 `0.2144 ± 0.0343`，但它平均有 `700.75` 条 transition，且 horizon 分布不同，不能直接和 288 条 cuts 排名。可以确认的是：cuts 并没有在“最基础一步预测”上明显优于任意分段。

### 22.5 离散 stage 的基线修正

正确的 destination 转移矩阵：

```text
start          -> regime_enter 132
start          -> regime_exit   19   (全部是 skipped transition)
regime_enter   -> regime_exit  113
regime_exit    -> regime_enter  23
regime_exit    -> regime_exit    1   (skipped)
```

对比：

| 预测方式 | accuracy |
|---|---:|
| global majority | 0.557 |
| **per-source majority** | **0.931** |
| 简单交替规则 | 0.931 |
| 10-split 分类器（raw 6D） | 0.9317 ± 0.0246 |
| 非 skipped 的 per-source 规则 | 1.000 |

所以之前 `0.951 vs 0.557` 的对比用的是全局 majority；正确的 source-conditional 基线已经是 `0.931`。在 268/288 条非 skipped 样本上，destination 完全由 source 决定：

```text
start -> regime_enter
regime_enter -> regime_exit
regime_exit -> regime_enter
```

stage 分类器基本是在学这张确定映射表，而不是一个丰富的 stage transition。`oracle destination` 之所以还有增益，是因为它主要在那 20 条 skipped/ambiguous 样本上提供了 source 之外的信息。

### 22.6 最小界限清理试验

只做离线 refractory：如果上一条 cut 距离当前 cut 小于 `gap` 步，就丢弃当前 cut。

| gap | cuts | transitions | 段长 <=2 | state | +action | +stage |
|---:|---:|---:|---:|---:|---:|---:|
| 0（原始） | 835 | 288 | 31.5% | 0.3071 | 0.2806 | 0.2454 |
| **2** | 792 | 292 | 27.7% | **0.2461** | **0.2254** | **0.1923** |
| 3 | 752 | 252 | 23.1% | 0.3288 | 0.2930 | 0.2671 |
| 5 | 695 | 195 | 25.0% | 0.3729 | 0.3264 | 0.3076 |
| 8 | 615 | 115 | 28.3% | 0.4958 | 0.4911 | 0.4821 |

只有“禁止连续两步各切一次”（gap=2）明显改善，而且 std 从 `0.0770` 降到 `0.0405`；更激进的合并会破坏真实短 regime，误差反而上升。

这说明：

> consecutive-step cut chatter 是真实且可廉价修复的误差源；
>
> 但 2–3 步的短 regime 也可能是真实结构，不能靠统一最小段长粗暴合并。

### 22.7 结论

1. **界限层是当前第一个需要修的地方**：段太短、连续反向 cut 多、段内非平稳；288 条 transition 并不等于 288 个干净独立样本。
2. **最基础精度应记为**：raw 6D 段均值 `0.2806`（+action），universal basis 逐 split 重选 `0.1820`（+action）；不是单次 split 的 `0.1316`。
3. **stage 分类的高准确率主要是基线问题**：正确 per-source 基线 `0.931`，分类器 `0.932`；非 skipped 样本的 destination 是确定的。不要把 `0.951 vs 0.557` 当成学到的 stage transition。
4. **oracle destination 的增益集中在 20 条 skipped 样本**；在 raw 6D 的非 skipped 样本上，它和 source stage 条件完全等价（都是 `0.21935`）。不要把 oracle gap 当成可部署的 headroom。
5. **source head `0.1163` vs predicted dst head `0.1180` 的 0.0017 差异在噪声范围内**；后续必须用配对多 split 评估，不能用单次 split 选机制。
6. **下一步优先做 opt-in 的连续 cut refractory（gap=2）**，然后在干净界限上重测 13D/source rollout/beam；同时把 per-source majority 作为 stage 基线，view1 继续单独建模。

## 23. Opt-in cut refractory（gap=2）实现与验证

按第 22 节的结论，给 `StageBridge` 增加 opt-in 的 cut refractory：

```python
StageBridge(min_cut_gap=2)
```

- `min_cut_gap=1` 是默认值，保持历史行为；
- `min_cut_gap=2` 表示两次 non-terminal cut 之间至少间隔 2 个 step，即禁止连续两步各切一次；
- terminal signal（`done` / `pain`）不经过 gate，始终通过；
- 在线 `observe_step`、fit 时的 trajectory/memory、macro edge 构建使用同一个 gate；
- `SystemConfig.stage_min_cut_gap`（默认 1）可通过 `build_search_system` 传入，默认栈不变。

实现位置：`core/arch/stage_bridge.py`、`core/arch/factory.py`、`core/arch/loop.py`。

### 23.1 实际 StageBridge 结果

用同一 replay，分别 fit `min_cut_gap=1` 和 `min_cut_gap=2`：

| 指标 | gap=1（默认） | gap=2 |
|---|---:|---:|
| cuts | 835 | 793 |
| segments | 1322 | 1280 |
| transitions | 288 | 292 |
| memory segments | 1321 | 1279 |
| 段长 <=2 | 31.5% | 27.7% |
| state | 0.3071 | **0.2461** |
| +action | 0.2806 | **0.2254** |
| +source stage | 0.2454 | **0.1923** |

两条路径一致：

- `_segments` canonical transition 数也是 `288 / 292`，与诊断路径完全一致；
- 实际 gate 得到 `793` cuts，离线过滤是 `792`，差异来自 terminal/admitted 处理顺序，可忽略；
- fit 后的 `memory.segments` 从 `1321` 降到 `1279`，说明 memory 也使用了同一个 gate。

测试：

- `tests.test_search_stack`：26/26 通过；
- `tests.test_stage_memory` + `tests.test_stage_feedback`：16/16 通过。

### 23.2 结论

> gap=2 的收益在真实 StageBridge 路径上复现：raw `state + action` 从 `0.2806` 降到 `0.2254`，`+source stage` 从 `0.2454` 降到 `0.1923`，std 也降到约 `0.04`。

但这只是界限清理，不是新 stage 机制；默认行为仍是 `min_cut_gap=1`，需要显式开启。

### 23.3 gap=2 上的 13D / rollout / beam

在 `min_cut_gap=2` 上重跑逐 split 特征选择：

| 模型 | gap=1 | gap=2 |
|---|---:|---:|
| basis | 0.1933 ± 0.0669 | **0.1401 ± 0.0322** |
| basis + action | 0.1820 ± 0.0667 | **0.1305 ± 0.0325** |
| basis + action + source stage | 0.1714 ± 0.0641 | **0.1246 ± 0.0304** |
| + oracle destination | 0.1481 ± 0.0509 | **0.1218 ± 0.0309** |
| raw state + action | 0.2806 ± 0.0770 | **0.2254 ± 0.0405** |

view1 从 `0.635` 降到 `0.394`；basis 维数仍不固定（`11–23`，平均约 `17.5`）。

source rollout / beam：

| 模型 | gap=2 one-step | rollout predicted | rollout teacher |
|---|---:|---:|---:|
| global | 0.0804 | **0.2933** | 0.2933 |
| source head | **0.0771** | 0.3441 | 0.3441 |

```text
beam gap=2: argmax 0.3441, top2 0.4401, top3 0.3926, teacher 0.3441
```

解释：

- gap=2 让 one-step 和 rollout 都显著变好（global rollout `0.3757→0.2933`）；
- source head 仍然 one-step 更好、rollout 更差（`0.3441` vs global `0.2933`），所以“one-step 分头收益不迁移到多步”不是 stage 预测错误造成的；
- gap=2 下 stage 分类器 test accuracy `0.983`，且没有 skipped transition；oracle destination 相对 source stage 的增益几乎消失（`0.1887` vs `0.1923`）；
- top-k beam 仍然更差，不能解决 source-head rollout 的问题。

剩余 stage 标签里还有少量 `regime_enter → regime_enter`（6 条），来自“exit cut 被 gate 后再次 enter”的重复同 stage 边界；后续可以考虑把“不改变当前 stage label 的 cut”也作为非转移处理，但这是下一步。

## 24. 宏观长程诊断：先确认有没有长程数据

`probes/architecture_highlevel_long_horizon.py` 只做诊断，不训练新机制。它先回答一个更基本的问题：当前数据里到底有多少条长转移链？

固定 horizon 与 endpoint 模型都使用 teacher action/stage 序列（或 horizon 内的平均动作），所以它们是诊断上界/条件预测，不是“无动作”预测器。

### 24.1 链长支撑

gap=2，292 条 transition，155 个有 transition 的 episode：

```text
transitions per episode:
  1 条: 45 局
  2 条: 88 局
  3 条: 17 局
  4 条: 5 局
  5+ 条: 0 局
```

固定 horizon 的样本数：

| horizon | 样本数 | 平均 test 样本 |
|---:|---:|---:|
| 1 | 292 | 58.3 |
| 2 | 137 | 27.3 |
| 3 | 27 | 5.2 |
| 4 | 5 | 1.2 |
| 5+ | 0 | 0 |

这是当前最重要的宏观事实：

> 每个 episode 最多只有 4 次 stage transition。
>
> h=3 只有 27 个样本，h=4 只有 5 个，h>=5 不存在。
> 因此“长程 stage 转移准确率”目前没有统计上可用的测试集。

### 24.2 固定 horizon 误差

raw 6D 段均值，train/test 按 episode 划分，10 个 split：

| horizon | 模型 | nmse | delta nmse | cosine | sign acc |
|---:|---|---:|---:|---:|---:|
| 1 | direct | **0.1923** | 0.5377 | 0.970 | 0.979 |
| 1 | rollout | **0.1923** | 0.5377 | 0.970 | 0.979 |
| 1 | mean | 0.9566 | 4.0092 | 0.559 | 0.828 |
| 2 | direct | 0.4363 | 0.7377 | 0.961 | 0.969 |
| 2 | rollout | **0.4222** | **0.7200** | 0.963 | 0.973 |
| 2 | mean | 0.9988 | 2.0483 | 0.828 | 0.929 |
| 3 | direct | 1.3419 | 1.4233 | 0.919 | 0.957 |
| 3 | rollout | **0.6870** | **0.9417** | 0.969 | 1.000 |
| 3 | mean | 1.2628 | 1.8221 | 0.887 | 0.946 |

观察：

- h=1 → h=2，绝对 NMSE 从 `0.192` 升到 `0.422`，delta NMSE 从 `0.538` 升到 `0.720`；
- h=2 的 iterative rollout 仍略优于 direct h-step 模型；
- h=3 的 rollout `0.687` 看似更好，但只有 27 个总样本、平均 5.2 个 test 样本，std 约 `0.49`，不能作为机制结论；
- “方向”指标（cosine/sign）在所有模型上都很高，连 mean baseline 也有 `0.83–0.89`，因为通道本身有稳定漂移；方向准确不等于长程状态准确。

### 24.3 episode endpoint 预测

从每个中间 stage 预测 episode 最后一个 stage 均值：

| 剩余 transition | 模型 | nmse | delta nmse | cosine | sign acc |
|---:|---|---:|---:|---:|---:|
| 1 | rollout | **0.2367** | 0.2578 | 0.973 | 0.985 |
| 2 | rollout | **0.3780** | 0.5445 | 0.963 | 0.975 |
| 3+ | direct macro | **0.5224** | **0.8303** | 0.968 | 1.000 |
| 3+ | rollout | 0.6215 | 1.1346 | 0.969 | 1.000 |
| 3+ | mean | 1.3212 | 2.4139 | 0.862 | 0.957 |
| all | rollout | 0.3287 | 0.4513 | 0.969 | 0.983 |
| all | direct macro | 0.3401 | 0.4344 | 0.967 | 0.983 |

- 剩余 1–2 次 transition 时，iterative rollout 仍最好；
- 剩余 >=3 次时，带 horizon 特征的 direct macro head 优于 rollout（`0.522` vs `0.622`），但只有 27 个样本，std 约 `0.35`；
- endpoint 的 mean baseline 仍明显差于学习模型，说明终点不是简单回归到均值；但绝对误差也很大。

相对 mean baseline 的技能（`1 - model_nmse / mean_nmse`）：

| horizon / endpoint | skill |
|---|---:|
| h=1 | 0.80 |
| h=2 | 0.58 |
| h=3 | 0.46 |
| endpoint r=1 | 0.76 |
| endpoint r=2 | 0.58 |
| endpoint r>=3，direct | 0.61 |
| endpoint r>=3，rollout | 0.53 |

技能随 horizon 下降，但到 h=3/endpoint r>=3 仍高于 mean baseline；问题是这些长 horizon 桶只有 27 个样本，不能据此选机制。

### 24.4 结论

1. **当前没有长程数据**：最多 4 次 transition，h>=5 为空；h=3 只有 27 个样本。任何 h>=3 的“长程准确率”都只能算 anecdote。
2. **h=1→2 误差大致翻倍**：绝对 NMSE `0.192→0.422`，delta NMSE `0.538→0.720`；多步 compounding 是真实存在的。
3. **方向容易、幅度难**：cosine/sign 几乎都在 `0.96+`，但绝对/delta NMSE 仍高；不要用方向指标代替长程精度。
4. **iterative rollout 在 h<=2 仍然有竞争力**；direct macro head 只在 endpoint r>=3 的 27 个样本上略好，证据不足。
5. **下一步不是继续调 long-horizon 模型，而是先造长链数据**：更多 frames、更长 episode、或改变 behavior policy 提高 transition 数；在此之前 h>=3 的机制选择不可信。

## 25. Flappy 长程状态审计：低层有内容，高层表示把它丢了

`probes/architecture_flappy_long_state.py` 换一个角度看同一个问题：不经过 stage 切分，直接用完整 6D 观测学习 Flappy 的 long-horizon dynamics，检查“到底有没有可学的长程状态”。

### 25.1 低层：long-horizon dynamics 几乎完全可学

线性一步模型：

```text
x_{t+1} = A x_t + B a_t + c
```

在 12000 帧、508 episodes、按 episode 划分的 10 个 split 上，用 teacher action 做开环 rollout：

| horizon | support（总/平均 test） | persistence | mean | direct h-step | rollout |
|---:|---:|---:|---:|---:|---:|
| 1 | 45813 / 4581 | 0.0339 | 1.0018 | 0.0000 | **0.0000** |
| 5 | 37653 / 3765 | 0.4258 | 1.0009 | 0.0077 | **0.0000** |
| 10 | 28271 / 2827 | 0.8250 | 0.9934 | 0.0568 | **0.0000** |
| 20 | 17534 / 1753 | 1.7973 | 0.9998 | 0.2510 | **0.000001** |
| 40 | 5820 / 582 | 6.8035 | 1.0650 | 0.3161 | **0.000007** |

在 Flappy 中，完整 6D 观测 + 动作已经足够让线性模型把 h=40 的 rollout 做到几乎为零误差。这说明：

- long-horizon dynamics 本身是可学的；
- 当前 stage 数据“没有长链”，不是环境没有长程结构，而是 stage 切分把长程信息切碎/平均掉了；
- 这个结论依赖 Flappy 的确定性/线性物理，不能直接外推到所有任务，但它明确说明 Flappy 的长程瓶颈在表示，不在数据量。

学习到的 A 的特征值包含 `1.0`（管道匀速移动）和 `0.998/1.002`（y/vy 振荡）；B 的动作项主要改变 `y, vy, dy, next_dy`，不改变 `dx`。这与 Flappy 物理一致。

### 25.2 动作时序是长程信息的一部分

单次 flap 的 impulse response（从平均 test state 出发，一步 flap 后全 0）：

| step | Δy | Δvy | Δdy |
|---:|---:|---:|---:|
| 1 | +0.02 | +0.20 | -0.02 |
| 5 | +0.10 | +0.20 | -0.10 |
| 10 | +0.20 | +0.20 | -0.20 |
| 20 | +0.40 | +0.20 | -0.40 |

flap 对 vy 的影响不会快速衰减，而是通过 `y += vy` 持续累积到 20+ 步。所以 long-horizon action effect 是真实存在的，但 **动作发生的时机** 很关键。

对照：如果只用 horizon 内的平均动作（当前 high-level 的 flap rate 做法）做 direct h-step 预测，h=20 的 NMSE 是 `0.251`，h=40 是 `0.316`，而保留逐步 teacher action 的 rollout 接近 0。也就是说，**平均动作摘要丢掉了长程控制所需的时间信息**。

### 25.3 哪些状态维真正承载长程信息

h=20 direct 模型，逐个去掉一维输入：

| 去掉的 view | NMSE | Δ vs full |
|---:|---:|---:|
| full | 0.2402 | — |
| view0（y） | 0.2533 | +0.0130 |
| view1（vy） | 0.3786 | **+0.1384** |
| view2（dx） | 0.2402 | 0.0000 |
| view3（dy） | 0.2580 | +0.0178 |
| view4（next_dx） | 0.2402 | 0.0000 |
| view5（next_dy） | 0.3077 | +0.0675 |

关键：

- **view1（vy）是长程状态的核心**，去掉它误差增加最多；
- view5（下一根管子的相对高度）次之；
- view2/4（管道水平位置）在这一步长下完全冗余；
- view0/3 也有贡献，但小于 vy/next_dy。

这修正了之前“view1 是 fast noise，应该排除”的过强结论：

> view1 的**段均值**确实不适合作为慢状态，但 view1 的**动态特征**（delta/slope/std/range）是长程控制的核心。
>
> 不能把 view1 整个丢掉，应该把它作为 fast control state 单独建模。

### 25.4 高层模型实际选了什么

gap=2 下逐 split 共享特征选择的高频项：

```text
mean_diff_1, delta_1, delta_3, std_1, range_1, slope_1,
diff_1_5, delta_2, mean_0, mean_abs_1, ...
```

view1 的派生特征占据主导，说明高层模型并不是没学到长程相关内容；它确实把 vy 的变化/斜率/幅度选进来了。问题在于：

- 这些特征仍被压成 **segment 级摘要**；
- 动作被压成 **segment 平均 flap rate**；
- 段均值和段长/相位耦合，长程 rollout 仍会累积误差。

### 25.5 线性压缩：5D 足够保留长程 dynamics

在 train episodes 上做 PCA，再用 latent 空间的一步线性模型 + teacher action 做 rollout，decode 回 6D：

| latent dim | h=1 | h=20 | h=40 |
|---:|---:|---:|---:|
| 2 | 0.2308 | 1.4736 | 17.9216 |
| 3 | 0.1087 | 0.1321 | 0.2503 |
| 4 | 0.0247 | 0.0387 | 0.0870 |
| **5** | **0.000000** | **0.000001** | **0.000007** |
| 6 | 0.000000 | 0.000001 | 0.000007 |

Flappy 的 6D 观测里第 6 个奇异值为 0（view2/4 完全冗余），所以**5D 已经足够**；4D 开始明显损失，3D 基本不够。

这说明“高层状态”不一定要是 stage mean；一个 5D 的线性凝聚就能保留 h=40 的 dynamics。关键不是维数，而是**压缩目标是否保留 long-horizon predictive sufficiency**。

### 25.6 stage 层学到了什么

在同一 replay 上 fit `StageBridge(min_cut_gap=2)`：

```text
stage edges = 4
stages = 1
factors = 0
```

学到的 edge 只有：

```text
start        -> regime_enter  factor 6   threshold  0.239  support 500
regime_enter -> regime_exit   factor 11  threshold -0.269  support 145
regime_enter -> regime_enter  factor 1   threshold  0.152  support 24
regime_exit  -> regime_enter  factor 11  threshold -0.269  support 103
```

所有 edge 的 `success_prob=1.0`，没有 validated factor。这说明 stage 层实际学到的只是**局部 regime 阈值**，不是一个长程状态；它不能替代 vy/管道几何。

### 25.7 结论

1. **Flappy 的长程状态存在且可学**：完整 6D 观测的线性模型在 h=40 上几乎零误差；一个 5D 线性凝聚也能保持 h=40。
2. **关键内容是连续物理状态**：`y, vy, dy, next_dy`，尤其是 vy；不是 stage identity。
3. **stage 切分和段均值丢掉了长程信息**：段平均 + flap rate 把动作时序和 vy 相位压掉，导致 high-level rollout 误差大。
4. **view1 不能整体排除**：它的段均值是坏状态，但它的动态特征是核心控制状态。
5. **stage 层目前只学到局部 regime 阈值**，没有长程内容；应继续作为事件/信用诊断，而不是长程状态预测的核心。

这给出下一阶段更明确的方向：

> 不要再试图用 stage mean 预测 stage mean。
>
> 应该学习一个**保留 y/vy/管道相对几何和动作时序的压缩状态**，stage 只作为事件上下文。
>
> Flappy 的长程预测本身不是瓶颈，瓶颈是高层表示是否 Markov-sufficient。

## 26. 通用 PredictiveState 组件

第 25 节的 Flappy 结果只是证据，不是组件设计目标。为避免任务偏袒，新增的是通用组件：

```text
core/arch/predictive_state.py
```

接口只接收通用数组：

```python
model.fit(states, actions, episodes)
z = model.encode(states)
x = model.decode(z)
x_next = model.rollout(state, action_sequence)
```

组件内部没有 `flappy`、`pipe`、`y/vy`、view 编号或固定维数：

- `states` 是任意低维观测流；
- `actions` 是离散或连续动作（1D 离散自动 one-hot，1D 连续保留一列）；
- 投影模式有 `pca` 和 `predictive` 两种，均为通用线性方法；
- 维数和模式由 **held-out multi-horizon rollout error** 选择，不手工指定；
- 最终在 train+val 上重拟合，test 不参与选择；
- 默认栈不接线，需要显式调用。

“Flappy 选到 5D、view1 重要”是数据给出的结果，不是组件里的常量。

### 26.0 自监督口径

组件及后续的 value/risk/event 层都必须是自监督的：训练目标只能来自流数据和世界模型自身的反馈，不能有人工标注。这里的“反馈”分两种情况：

- 如果环境流里带有 `dopamine/pain/done` 等标量反馈，它们是**观测信号**，不是人工标签；return-to-go 和 terminal risk 可以由这些信号自动生成；
- 如果严格只有世界模型自身的预测误差/不确定性，那么 value/risk 必须使用内在目标，例如预测误差、surprise、未来不确定性、可控性或世界模型预测的终止概率；不能偷偷引入人工 reward label。

history、event context、risk 和 value 都不改变这一点：history 是过去观测/动作，event 是自监督变化点/cut，risk/value 是自生成目标。

### 26.1 跨任务 smoke test

同一个组件、同一套配置，应用到四个不同数据源：

| 数据源 | 观测维 | 动作数 | 选中的 mode/dim | h=20 model NMSE | h=20 persistence |
|---|---:|---:|---|---:|---:|
| synthetic linear | 6 | 2 | pca / 3 | 0.0081 | 25.71 |
| Flappy | 6 | 2 | pca / 5 | <1e-6 | 1.95 |
| CartPole (lag=0) | 5 | 2 | predictive / 5 | 0.0003 | 1.89 |
| MountainCar (lag=0) | 3 | 3 | pca / 3 | 0.0003 | 1.60 |

- 四个任务的选中维数不同（3/5/5/3），说明组件不是把 Flappy 的 5D 写死；
- synthetic 的 ground-truth latent 是 3D，组件选中 3D；
- Flappy 的 6D 有两维冗余，组件选中 5D；
- CartPole/MountainCar 是随机策略 smoke test，不是调参结果；它们的短 horizon 线性近似已经足够，但不能据此宣称所有任务都线性可解。

### 26.2 边界与下一步

当前组件是 **linear Markov compressor**：

- 假设输入状态已经包含足够信息（lag=0 / 完全观测）；
- 对延迟动作、部分观测或强非线性任务，需要调用方先提供通用 history/feature 向量，或后续加入非线性 encoder；
- 它只解决“压缩状态是否保留 multi-horizon prediction”，不解决 value/credit/planner。

因此接线顺序应为：

```text
低层观测
  -> PredictiveState（通用压缩，维数/模式由验证选择）
  -> 可选 stage/event context
  -> multi-horizon transition / value
  -> planner
```

在接线前至少还要验证：

1. delayed action / partial observation 下，history 输入是否足够；
2. 压缩状态是否保留 terminal risk 和 return-to-go 信息；
3. 在第二个真实任务上，压缩状态是否不退化；
4. 默认栈保持 `stage_search=False`，PredictiveState 只作为 opt-in 组件。

## 27. 通用 history/context 层

当前 `PredictiveState` 假设输入是 Markov 的：`z_t` 包含决定下一状态的全部信息。delayed action 和 partial observation 会破坏这个假设，所以新增了通用 history/context 层，而不是给某个任务加专用特征。

### 27.1 组件

- `core/arch/history_context.py`
  - 用通用 lag 集构造 `current + past states + past actions`；
  - 严格按 episode 边界取历史，不跨 episode；
  - 边界用 zero/edge padding；
  - 没有任务名、没有固定 lag。

- `core/arch/contextual_predictive_state.py`
  - 自动尝试多种 history 配置；
  - 用 held-out multi-horizon rollout error 选择；
  - 分数接近时偏好更短 history，避免给完全可观测任务增加无谓复杂度；
  - 选定后在 train+val 上重拟合，test 不参与选择。

两者都只接收 `states/actions/episodes`，是纯自监督输入适配层。

### 27.2 跨任务 smoke test

| 数据源 | Markov h20 | 固定 history h20 | 自动选择 | auto h20 |
|---|---:|---:|---|---:|
| Flappy（完全可观测） | **0.0000** | 0.1768 | `[]`（不选 history） | **0.0000** |
| DelayedCartPole lag=2 | 2.3092 | 0.1471 | `[1,2]` | **0.0036** |
| PartialCartPole（隐藏速度） | 1.3040 | 1.4941 | `[1,2,3,4]` | 1.4941 |

短 horizon（h=1/5/10）：

| 数据源 | Markov | 自动 history |
|---|---:|---:|
| DelayedCartPole | 0.1426 / 0.3985 / 0.9297 | **0.0010 / 0.0013 / 0.0017** |
| PartialCartPole | 0.5795 / 0.6706 / 0.8068 | **0.0061 / 0.0433 / 0.1987** |

关键观察：

- **Flappy 不需要 history**：固定加 history 会从 0 退化到 0.177；自动选择 `[]` 避免了这种任务偏袒式地“总是加历史”。
- **DelayedCartPole 必须加 history**：自动选 `[1,2]`，h20 从 `2.31` 降到 `0.0036`。
- **PartialCartPole 的短 horizon 大幅改善**，但 h20 仍从 `1.30` 变成 `1.49`。说明 history 帮助推断隐藏状态，但长程 rollout 仍然会累积误差；不能只看 h=1–10。
- 固定 history `[1,2,3,4]` 在 Flappy 上退化，说明 history 长度/是否使用必须由验证选择，不能默认开启。

### 27.3 结论与下一步

> history/context 层解决了“输入是否 Markov”的问题，但它是 opt-in、数据驱动选择，不是全局默认。

当前状态：

- `PredictiveState` + `HistoryContext` + `ContextualPredictiveState`：8/8 相关测试通过；
- 默认栈不变；
- 仍未实现：自监督 value/risk、可选 event context、planner 接线。

下一步优先做自监督 value/risk 头：目标只来自流反馈/世界模型反馈，不使用人工标签；之后再考虑 event context 和闭环接线。

## 28. 自监督 value / risk 头

新增 `core/arch/outcome_head.py`，只使用流反馈，不使用人工标签：

```text
return-to-go_t = Σ γ^k · feedback_{t+k}
terminal_risk_t(h) = P(terminal in next h steps | z_t)
```

- `feedback` 是观测流里的标量/向量通道；
- `terminal` 是观测到的 `done/pain` 等终止信号；
- 如果没有标量反馈，调用方必须提供内在反馈通道（例如 prediction error/surprise），组件不会凭空发明 reward；
- value 用 ridge，risk 用带 L2 的 logistic regression。

### 28.1 跨任务 smoke test

| 数据源 | value nmse | mean baseline | corr | risk AUC h1/h5/h10/h20 |
|---|---:|---:|---:|---|
| Flappy | **0.5166** | 1.0000 | 0.696 | 0.943 / 0.933 / 0.883 / 0.786 |
| CartPole (lag=0) | 1.0465 | 1.0000 | 0.232 | 0.712 / 0.674 / 0.635 / 0.517 |
| MountainCar (lag=0) | 0.0000 | 0.0000 | 0.000 | 0.964 / 0.983 / 0.987 / 0.987 |

解释：

- Flappy 上 value/risk 都有明显信号：value 比均值基线好约一半，h1 risk AUC `0.943`；
- CartPole 随机策略下 value 还没有优于均值，risk 只有 h1 有中等信号，h20 接近随机；
- MountainCar 的 `dopamine` 在随机策略下几乎恒为 0，value target 退化为 0，只有 terminal risk 有时间结构；这暴露了“反馈通道本身信息不足”的问题，不是 value head 的错。

### 28.2 结论

> value/risk 头已经是自监督的，但还不能作为 planner 的通用打分器。

当前判断：

- Flappy 上可以继续验证 value-guided rollout；
- CartPole/MountainCar 上需要：
  - 更有信息量的内在反馈/世界模型反馈；
  - 在压缩状态 `z` 上而不是原始观测上拟合；
  - history/context 或非线性 value head；
- planner 继续不接线，直到 value/risk 在第二个真实任务上稳定优于 mean baseline 且校准合理。

测试：`tests.test_outcome_head` 4/4 通过。

## 29. 可选 event/context 层

新增 `core/arch/event_context.py`，用于把通用事件通道变成可选上下文：

- 事件由调用方通过自监督方式发现（prediction-error 峰值、change point、cut 等）；
- 组件本身不知道事件语义；
- 支持 current event、time since event、event×state、event×action 交互；
- 不默认启用。

### 29.1 正负对照

正对照：episode 级 regime 事件，事件在整个 episode 保持不变。负对照：Flappy 的 stage cut 事件，事件由当前状态推导得到。

| 数据源 | markov h20 | event h20 |
|---|---:|---:|
| synthetic episode-regime | 1.1148 | **0.0021** |
| Flappy stage cuts | **0.0000** | 0.3974 |

短 horizon：

| 数据源 | markov h1/h5/h10 | event h1/h5/h10 |
|---|---|---|
| synthetic | 0.0031 / 0.0834 / 0.3172 | **0.0001 / 0.0016 / 0.0023** |
| Flappy | **0 / 0 / 0** | 0.0842 / 0.1218 / 0.1797 |

解释：

- 当事件携带**当前状态之外的 regime 信息**时，event context 大幅改善 multi-horizon prediction；
- Flappy 的 stage cut 只是当前状态的函数，没有新增信息；强行加入会扩大特征空间并退化；
- 因此 event/stage context 必须是**可选、可消融、由验证选择**的，不能默认硬编码。

### 29.2 自动 event 消融

`ContextualPredictiveState` 现在同时尝试：

- 无 history / 有 history；
- 无 event / 有 event；
- 用 held-out multi-horizon error 选择，长 horizon 按 horizon 加权；
- 分数接近时偏好更短 history、无 event。

选择结果：

| 数据源 | 自动选择 | h20 |
|---|---|---:|
| synthetic episode-regime | `strides=[]`, `events=True` | **0.0021** |
| Flappy stage cuts | `strides=[]`, `events=False` | **0.0000** |

也就是：

- synthetic 上 event context 确实被自动选中；
- Flappy 上 stage cut event 被自动拒绝，不会把 0 退化到 0.397。

### 29.3 结论

> event context 的价值取决于事件是否提供状态之外的额外信息。
>
> 当前 stage cut 在 Flappy 上没有提供这种信息，所以自动消融会拒绝它。

当前行为：

1. event context 是 opt-in 候选，不是固定拼接；
2. 只有验证集 multi-horizon 收益足够时才采纳；
3. planner 继续不接线；
4. value/risk 仍需要跨任务改进。

测试：`tests.test_event_context` 4/4 通过。

## 30. 压缩状态上的 value / risk

`probes/architecture_state_outcome_cross_task.py` 比较同一个自监督 `OutcomeHead` 接在原始状态和 `ContextualPredictiveState` 压缩状态上的结果。

| 数据源 | chosen strides / dim | value raw | value latent | mean baseline | risk h1 raw/latent |
|---|---|---:|---:|---:|---:|
| Flappy | `[]` / 5 | 0.5166 | 0.5166 | 1.0000 | 0.943 / 0.944 |
| CartPole | `[]` / 5 | 1.0465 | 1.0465 | 1.0000 | 0.712 / 0.712 |
| DelayedCartPole lag=2 | `[1,2]` / 10 | 0.8763 | **0.8635** | 1.0000 | 0.776 / 0.767 |
| PartialCartPole | `[1,2,4]` / 10 | 1.0438 | 1.0330 | 1.0000 | 0.706 / 0.684 |

观察：

- Flappy 压缩状态没有损失，value/risk 与 raw 基本一致；
- CartPole 压缩状态仍是完整 5D，value 仍然不如 mean baseline，risk 只有 h1 有中等信号；
- DelayedCartPole 的 history 状态让 value 略好（`0.8763→0.8635`），但 risk 没有同步改善；
- PartialCartPole 的 history 状态让 value 略好（`1.0438→1.0330`），但仍差于 mean baseline，risk 反而略差。

结论：

> 单靠“压缩状态 + history”不能把 value/risk 变成跨任务可用；
>
> 瓶颈更可能在反馈信号本身、value 头的非线性/校准，而不是状态压缩。

因此 planner 继续不接线。下一步应优先：

1. 给 CartPole/MountainCar 设计**自监督内在反馈**（prediction error/surprise/uncertainty/controllability），而不是只依赖稀疏的 `dopamine/pain`；
2. 在压缩状态上试非线性 value/risk 头；
3. 只有 value/risk 在第二个真实任务上稳定超过 mean baseline，再做 planner 闭环 A/B。

### 30.1 非线性 value/risk（quadratic）

`OutcomeHead` 增加通用 `feature_mode="quadratic"`（平方项 + 交叉项），不引入任务特征。10 个 episode split：

| 数据源 | value linear | value quadratic | mean | risk h1 quad | risk h20 quad |
|---|---:|---:|---:|---:|---:|
| Flappy | 0.5288 ± 0.0800 | **0.4766 ± 0.0937** | 1.0000 | 0.952 | 0.837 |
| CartPole | 0.9428 ± 0.0647 | **0.6511 ± 0.0374** | 1.0000 | 0.953 | 0.579 |
| DelayedCartPole lag=2 | 0.9513 ± 0.1592 | **0.7034 ± 0.1160** | 1.0000 | 0.952 | 0.608 |
| PartialCartPole | 0.9311 ± 0.0590 | **0.7281 ± 0.0467** | 1.0000 | 0.925 | 0.562 |

关键：

- quadratic value 在四个数据源上都稳定优于 linear 和 mean baseline；
- risk AUC 在 h1/h5/h10 明显提高，h20 仍有 `0.56–0.84`；
- 这说明之前 value 弱很大一部分是**函数形式/校准**问题，不是状态压缩或反馈完全不可用；
- 但这是离线多 split，仍不是闭环控制证据。

因此 planner 状态从“离线 value 不通过”变成“可以做 opt-in 闭环 A/B，但默认不接”。
