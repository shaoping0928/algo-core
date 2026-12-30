# V4 最新代码 Flappy 5000 帧训练测试

2026-12-30

## 协议

测试对象是 `core/self_growing/v4` 的最新控制入口
`UnifiedControlAgent`，不使用 V2 的 `System.fit`。

- 训练数据：真实 Flappy 环境中由 agent 自己执行的 **5000 帧**
- 动作选择：agent 的 `run_episode(train=True)`；包含标准冷启动探索
- 反馈：环境返回的 `pain` / `dopamine`，通过 `predict → settle` 闭环写入
- 配置：`horizon=5, lag=0, max_rollout_seqs=32, cold_start_steps=80`
- 环境：`Flappy(seed=0, max_t=500)`，每局上限 500 帧
- 评测：训练结束保存的冻结 clone，在 8 个独立 held-out 世界
  `seed=9100..9107` 上 `train=False` 评测

对照：

- `self_meta`：`enable_self_meta=True`
- `fixed_default`：`enable_self_meta=False`

## 结果

| 指标 | self_meta | fixed_default |
|---|---:|---:|
| 训练帧数 | 5000 | 5000 |
| 训练局数 | 81 | 63 |
| 训练动作分布 | 0: 4524 / 1: 476 | 0: 4544 / 1: 456 |
| 训练模式 | explore 471 / system2 1823 / system1 2706 | explore 502 / system2 832 / system1 3666 |
| 1000 帧 checkpoints | steps 142.0 / pipes 0.875 | steps 27.0 / pipes 0.0 |
| 2500 帧 checkpoints | steps 25.0 / pipes 0.0 | steps 132.0 / pipes 0.75 |
| 5000 帧最终评测 | **steps 152.125 / pipes 1.0** | **steps 106.5 / pipes 0.5** |
| 最终中位 steps | 72.0 | 112.0 |
| 最终最大 steps | 472 | 155 |
| 最终最大 pipes | 5 | 1 |
| 最终 s1_ratio | 0.0 | 1.0 |
| 耗时 | 175.0s | 15.8s |

`self_meta` 最终 8 个评测世界：

- steps: `72, 72, 233, 72, 72, 72, 152, 472`
- pipes: `0, 0, 2, 0, 0, 0, 1, 5`

## 结论

最新 V4 代码在 5000 帧自操控真实反馈训练后，Flappy 仍然明显未达到
500 帧上限：`self_meta` 平均 152.1 帧、平均 1.0 个管道，`fixed_default`
平均 106.5 帧、平均 0.5 个管道。

`self_meta` 相比固定默认版本在平均存活与最大值上都更高，但训练中途
（2500 帧）出现明显回落，最终评估也仍有 5/8 个世界只存活 72 帧，说明
当前 V4 最新控制路径在这类延迟物理控制任务上还不稳定，不能把该结果
当作已解决 Flappy 的证据。图谱中出现的是 `dx` 动力学规则和少量记忆案例，
没有形成有效的 `pain` 终止风险规则或反射策略（`self_meta` 最终
`a_reflex=0`，`pain=0`）。

## 复现

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B -m probes.self_growing.v4_flappy_5000 `
  --arms self_meta --seed 0 --frames 5000 --worlds 8 `
  --out results/self_growing/v4_flappy_5000_self_meta.json
.\.venv\Scripts\python.exe -B -m probes.self_growing.v4_flappy_5000 `
  --arms fixed_default --seed 0 --frames 5000 --worlds 8 `
  --out results/self_growing/v4_flappy_5000_fixed_default.json
```
