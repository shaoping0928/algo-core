# Stage 功能审计（2026-12-07）

审计对象是 `core/arch/stage_bridge.py` 及其在 `SequenceSearchPlanner` 中的接线。
目的不是继续调参，而是回答：**当前 stage 功能在数量、质量、采纳和准确率上处于什么水平，是否已经具备进入动作选择的条件。**

## 1. 口径

- 环境：Flappy，`lag=3`，`cap=2000`；
- 训练：2000 帧，4 rounds，`h=8`，`beam=64`，`seed=0`；
- 评估：seeds 200–204，共 5 局；
- 探针：`probes/architecture_stage_audit.py`；
- 原始结果：`results/stage_audit_{mode}.json`。

模式：

| 模式 | 说明 |
|---|---|
| `off` | 不启用 StageBridge |
| `gated` | support/confidence/动作可行性门控，无 persistence |
| `active` | gated + validated-demand persistence，`use_regime=False` |
| `tiebreak` | active + stage tie-break，`margin=0.01` |
| `veto` | active + stage veto（只在有候选满足已验证因子时限制候选） |

## 2. 总表

| 模式 | mean frames | capped | admitted | stage edges | factors | validated | settlements | unwired | 到达精度 | value MAE | value bias | bonus 非零率 | 动作改变率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `off` | **2000.0** | **5/5** | — | — | — | — | — | — | — | — | — | 0% | 0% |
| `gated` | **2000.0** | **5/5** | 4 | 3 | 1 | 0 | 1 | 80 | 0.00 | 1.00 | -1.00 | 0% | 0% |
| `active` | 200.0 | 0/5 | 4 | 3 | 4 | 1 | 7 | 87 | 0.429 | 1.00 | +1.00 | 36.5% | 3.30% |
| `tiebreak` | 200.0 | 0/5 | 4 | 3 | 3 | 1 | 5 | 91 | 0.600 | 1.00 | +1.00 | 38.9% | 3.86% |
| `veto` | 72.6 | 0/5 | 4 | 3 | 3 | 1 | 9 | 77 | 0.778 | 1.00 | +1.00 | 29.2% | 0.88% |

`admitted` 恒为 `{done, pain, regime_enter, regime_exit}`，候选 cuts 为 7。
所有已学 stage edge 的 `success_prob` 都是 1.0，edge support 均值 24–38。

## 3. 数量：结构存在，但非常稀疏

- 4 个 admitted 关键信号；
- 7 个候选 cut；
- 3 条 stage edge；
- 1–4 个 factor belief；
- 只有 1 个 validated factor（`support≥2` 且 `credit>0`）；
- settlements 只有 1（gated）到 9（veto）；
- 同期 `unwired` 有 77–91 次。

也就是说，大部分阶段机会并没有形成可用的 factor 接线；真正结算的样本是极少数。

## 4. 质量：可用的结构少，校准弱

- 所有 stage edge 的 `success_prob=1.0`，没有区分度；
- factor credit 在 active/tiebreak 中均值接近 0 或为负；
- 只有 1 个 factor 通过 validated 门控；
- stage value 只有 1–7 次更新，MAE 恒为 1.0；
- `gated` 的 value bias 是 `-1.0`，active/tiebreak/veto 是 `+1.0`，说明方向在少量样本上不稳定；
- `stage_arrival_precision` 从 0（gated）到 0.43–0.78（active/tiebreak/veto），样本量很小。

## 5. 采纳：门控能挡住，但一旦采纳就高杠杆

- `gated`：0 validated factor，bonus 非零率 0%，动作改变率 0%，性能 2000；
- `active/tiebreak/veto`：1 个 validated factor，bonus 非零率 29–39%，动作改变率仅 **0.88%–3.86%**；
- 但性能从 2000 掉到 200（active/tiebreak）或 72.6（veto）。

这说明 stage 的采纳数量不大，但每次采纳的决策影响很大；当前 factor 不是一个可靠的因果杠杆。

## 6. 准确率：阶段到达和 value 预测都不足

- 到达精度：gated 0.00；active 0.429；tiebreak 0.600；veto 0.778；
- factor missing 仍占 settled goal 的 29%（active）到 57%（gated）；
- value MAE 全部为 1.0，且只有个位数更新；
- 由于样本少，到达精度和 value bias 都不稳定，不能支撑“阶段价值可用于动作排序”的结论。

## 7. 结论与定位

当前 stage 功能的准确定位应是：

> **实验性的阶段状态/信用层 + 诊断工具；不是可用的动作打分器。**

证据：

1. 结构数量很少，只有 1 个 validated factor；
2. 大多数阶段机会没有形成 wiring；
3. stage value 校准不足，到达精度不稳定；
4. 任何非零的动作影响（加性、tie-break、veto）都会破坏 Flappy；
5. 只有完全不让 stage 影响动作，才恢复到 2000/5。

因此默认继续保持 `stage_search=False`。下一步应做只读的因子动作因果审计（action-conditioned effect、反事实分组、负对照），在找到真正可作用的因子之前，不再把 stage 接入动作选择。
