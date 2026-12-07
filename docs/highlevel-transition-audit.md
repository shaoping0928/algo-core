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

## 5. 下一步

- 在段特征里加入 std、delta、跨维关系（差/比），再重复子集搜索；
- 目标是找到 2–3 维、leakage 低、full nmse 接近 full 模型的高层状态；
- 如果加入这些特征后仍然只能压到 5 维，说明当前低层观测本身不适合做强层次抽象，需要先改进低层特征提取；
- 在高层转移误差稳定之前，不把 stage 价值/动作接入默认栈。
