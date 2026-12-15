# 文本/代码与简单对话场景学习诊断（2026-12-14）

> **复核更正**　[修复后复测](#retest)取代第 9 节的旧对话、召回和 kNN 结论。旧记录保留用于追溯。代码 NLL 降低 27.7%、中文降低 8.6% 和 NLL 门控稳定触发的结论均已撤回。

> 约束：本阶段不改核心结构，只从数据组织、训练顺序、replay、tokenizer 和读出探针诊断。
> 目标：先用文本/代码这类结构化材料验证符号模型，再从婴幼儿式短句/简单对话出发，观察系统是否形成可用的简单对话能力，并定位失败模式。

## 0. 文本/代码探索（前置实验）

### 0.1 Markdown smoke

原始 Markdown：

```text
70 个文件，1,148,717 字符
vocab 512，train 200k 字符
```

去掉代码块、表格、链接后得到约 434k 字符的中文正文。

| 语料 | NLL（三窗平均） | Top-1 | Top-8 |
|---|---:|---:|---:|
| 原始 Markdown | 3.00 | 35.1% | 约 68% |
| 清洗后的 Markdown 正文 | 3.53 | 29.1% | 59.6% |

原始 Markdown 的续写会退化成：

```text
| 119 |
| **008 | | 0.90 | 0.60.011 |
| 18 | 0.7 | *12 |
```

清洗后仍然会出现数字、日期、术语碎片，不能形成连贯段落。

结论：

- Markdown 表格/代码会主导生成；
- 技术文档不是自然语言质量评估语料；
- 只能作为流程 smoke。

### 0.2 代码字符级

语料：仓库 `.py` 文件，约 8.7M 字符。

| 训练量 | 语料 | NLL | Top-1 | Top-8 |
|---:|---|---:|---:|---:|
| 200k 字符 | 全部 `.py` | 1.93 | 50.1% | 81.6% |
| 1M 字符 | `core/arch` | 1.35 | 64.3% | 90.6% |

代码的下一字符指标明显好于自然语言/Markdown。

但自由续写仍然不是可执行代码：

```python
               combel = False,
                                                   for (lase V * position o - node episodes.in regions.
```

主要问题：

- 标识符拼错；
- 缩进/空格长串；
- 括号不闭合；
- 局部语法像代码，整体不可执行。

结论：

- 代码局部可预测性高，适合验证架构；
- 字符级生成仍缺少语法级结构。

### 0.3 代码 token 级（Plan A）

用一个保留空白/缩进、注释、字符串、标识符和运算符的 tokenizer：

```text
core/arch/*.py
290,250 tokens
train 200,000 tokens
vocab 512
hidden 128
epochs 2
conditional
```

指标：

| 表示 | NLL | Top-1 | Top-8 |
|---|---:|---:|---:|
| 字符级 200k 字符 | 1.93 | 50.1% | 81.6% |
| **token 级 200k tokens** | **1.66** | **60.0%** | **87.2%** |

注意：两者不是完全公平对比，token 级 200k 覆盖的源字符更多。

生成明显更像代码：

```python
gpu = np.asarray(
)
if config.ndim > 2 or 0:
    n = 0
config: = np.array(len(states), dtype=float)
if histories is not None:
        gpu.ndarray = np.asarray(states, dtype=np.float32),
    )
```

但有效性仍然很低：

```text
ast.parse 成功：0 / 8
tokenize 成功： 1 / 8
```

结论：

- tokenizer 是必要的输入表示改造；
- 它改善了局部代码结构，但没有解决长程语法；
- 代码实验的价值是验证“同一模型可以吃 token 序列”，而不是宣称代码生成能力。

## 1. 课程设计

固定小词表（43 个 token），词级 token，短句和明确轮次。

| 级别 | 内容 | 示例 |
|---|---|---|
| L0 | 轮次/问候/告别 | `A : hi . B : hi . A : bye . B : bye .` |
| L1 | 姓名单槽 | `A : what is your name ? B : my name is sam .` |
| L2 | 感受单槽 | `A : how are you ? B : i am fine .` |
| L3 | 喜好/是否 | `A : do you like red ? B : yes , i like red .` |
| L4 | 混合短对话 | 姓名 + 感受 + 喜好 + 告别，3–5 轮 |

词表只包含：speaker 标记、标点、姓名、颜色、动物、感受、`what/how/do/like/yes/no` 等基础词。

## 2. 训练设置

```text
模型：SymbolWorldModel / NodeBank / NodeCircuitField / EdgeBank
hidden_dim：128
batch_size：64
传播：conditional
设备：CPU
```

基础训练：

```text
课程 L0–L4
+ 20% replay
```

之后可追加：

```text
额外 mixed L4/L5 数据
或新意图专精 + replay
```

## 3. 主实验结果

### 3.1 直接学 L4 vs 课程 + replay

| 训练方式 | L1 | L2 | L3 | L4 |
|---|---:|---:|---:|---:|
| 直接 L4 | 53.3% | 86.4% | 52.6% | 91.2% |
| 课程无 replay | 73.3% | 86.4% | 68.4% | 91.2% |
| 课程 + 20% replay | **80.0%** | **90.9%** | **89.5%** | **93.0%** |

### 3.2 单轮回答

| 训练方式 | 姓名 | 感受 | 喜好 |
|---|---:|---:|---:|
| 直接 L4 | 100% | 0% | 100% |
| 课程无 replay | 100% | 0% | 80% |
| 课程 + 20% replay | **100%** | **100%** | 72.5% |

直接学复杂对话会：

- 在复杂模板内很强；
- 但简单意图缺失；
- 课程 + replay 覆盖面更好。

### 3.3 Replay 比例（受控词级课程）

| replay | L2 Top-1 | L3 Top-1 | L4 Top-1 | L4 NLL |
|---:|---:|---:|---:|---:|
| 0% | 1.8% | 13.3% | 47.4% | 0.924 |
| 12.5% | 46.0% | 36.1% | 48.1% | 0.943 |
| 25% | 46.3% | 35.5% | 47.7% | 0.964 |
| 50% | 46.4% | 41.1% | 47.5% | 0.970 |

结论：

- 0% replay 出现灾难性遗忘；
- 12.5%–25% 能显著保留旧级；
- 更多 replay 不会提高最终 L4，但能改善旧级保留；
- 纯课程顺序没有比直接训练带来明显正向迁移。

### 3.4 交错学习 vs 顺序课程

| 方式 | L2 | L3 | L4 |
|---|---:|---:|---:|
| 直接 L4 | 0% | 13.5% | 48.3% |
| 顺序无 replay | 1.8% | 13.3% | 47.4% |
| 顺序 + 12.5% replay | 46.0% | 36.1% | 48.1% |
| 全部交错 | 45.7% | 40.7% | 46.3% |

结论：

- 交错学习旧能力保留更好，但最终任务略低；
- 顺序 + replay 在最终任务上最好；
- 纯顺序课程不可取。

### 3.5 容量扫描

| hidden | L3 | L4 |
|---:|---:|---:|
| 32 | 34.7% | 47.0% |
| 64 | 35.5% | 47.7% |
| 128 | 36.5% | 47.5% |

容量 32→128 几乎没有提升最终任务，说明当前瓶颈不是参数数量，而是数据组织/表示结构。

## 4. 简单对话：mixed 数据量扫描

课程 + 20% replay 后，额外加入 L5 mixed 数据：

| 额外 mixed | preference | context | gate pass |
|---:|---:|---:|---:|
| 0（基线） | 54.0% | 56.2% | 0/5 |
| 2k | 37.8% | 54.5% | 0/5 |
| 4k | 66.5% | 76.0% | 1/5 |
| 8k | 79.0% | 83.8% | 1/5 |
| 16k | 97.8% | 99.7% | 4/5 |
| 24k | **100%** | **100%** | **5/5** |
| 32k | 100% | 100% | 5/5 |

5 seeds：7 / 17 / 27 / 37 / 47。

gate：

```text
name / feeling / preference / context >= 90%
```

结论：

- 2k 反而比基线差：少量新数据会干扰旧模板；
- 16k 是拐点；
- 24k 在 5/5 seed 上稳定；
- 32k 无额外收益。

推荐：

```text
课程 + 20% replay + 24k mixed L5
```

## 5. 增量意图

### 5.1 新意图单独训练会冲掉旧意图

新增 `what do you like?`：

| 训练 | name | feeling | preference | 新意图 | context |
|---|---:|---:|---:|---:|---:|
| 基线 | 100% | 100% | 100% | 0% | 100% |
| new 2k/8k | 0% | 0% | 0% | 100% | 0% |
| new 8k + old mixed 8k | 100% | 0% | 15.8% | 100% | 100% |
| new 8k + balanced replay 8k | 100% | 100% | 58.3% | 100% | 88.7% |

### 5.2 joint training 也只能部分缓解

| 意图 | seed | name | feeling | preference | 新意图 | context |
|---|---:|---:|---:|---:|---:|---:|
| what | 7 | 100% | 100% | 53% | 100% | 65% |
| what | 17 | 100% | 100% | 33% | 100% | 23% |
| sad | 7 | 100% | 100% | 68% | 100% | 90% |
| sad | 17 | 100% | 100% | 65% | 100% | 56% |

说明不是单纯“没 replay”：共享参数下仍存在意图冲突。

### 5.3 低冲突意图可以成功增量

`are you sad?` + 8k balanced replay：

| 指标 | 结果 |
|---|---:|
| name | 100% |
| feeling | 100% |
| preference | 92.1% |
| 新意图 | 100% |
| context | 91.2% |

`what do you like?` 和 `do you like X?` 共享 `like` 和回答结构，冲突更大。

### 5.4 replay 必须覆盖旧 prompt 形式

只用 L5 mixed replay 时，feeling 会掉到 0%，因为 L5 mixed 里没有：

```text
A : how are you ?
B : i am fine .
```

加入 per-intent prompt bank 后，feeling 恢复。

### 5.5 问法变体不是免费的

| replay 类型 | preference canonical | preference variant |
|---|---:|---:|
| canonical replay | 93.3% | 64.2% |
| variant replay | 45.0% | 79.2% |
| balanced prompt bank | 40.0% | 70.8% |

说明模型在具体问法分布之间重新分配概率，而不是稳定保留“意图”。

## 6. 场景绑定诊断

### 6.1 同问题、不同前文

任务：

```text
A : i like red .
B : good .
A : what do you like ?
B : i like red .
```

蓝/绿同理。最终问题完全相同，答案依赖前文颜色。

seed 17：

| epochs | 行为 red/blue/green | hidden 颜色分类 |
|---:|---|---:|
| 2 | 100% / 100% / 0% | 100% |
| 4 | 100% / 100% / 100% | 100% |
| 8 | 100% / 100% / 100% | 100% |

结论：信息在 hidden 中；初始读出没有稳定使用；更多训练可以局部对齐。

### 6.2 距离、干扰和 paraphrase

| 条件 | seed7 行为 | seed17 行为 | hidden 颜色 |
|---|---:|---:|---:|
| filler 0 | 58.3% | 100% | 100% |
| filler 2 | 21.7% | 36.7% | 100% |
| filler 4 | 21.7% | 36.7% | 100% |
| filler 8（未训） | 21.7% | 36.7% | 100% |
| 1 干扰色 | 48.3% | 100% | 100% |
| 2 干扰色 | 60.0% | 100% | 100% |

paraphrase：

| 问法 | seed7 | seed17 |
|---|---:|---:|
| canonical | 58.3% | 100% |
| `you like what` | 58.3% | 100% |
| `what ... very` | 21.7% | 100% |

### 6.3 跨条件线性读出失败

训练在 filler 0，测试其他条件：

| 测试 | seed7 | seed17 |
|---|---:|---:|
| filler 2 | 26.3% | 73.8% |
| filler 4 | 26.3% | 73.8% |
| filler 8 | 26.3% | 32.5% |
| 1 干扰色 | 100% | 86.3% |
| 2 干扰色 | 100% | 92.5% |

训练在 seen 条件，测试 filler 8：**41.2%**。

### 6.4 表示方向余弦

| 条件对 | 方向余弦 |
|---|---:|
| filler 0 ↔ 2 | 0.98 |
| filler 0 ↔ 4 | 0.95–0.96 |
| filler 0 ↔ 8 | 0.40–0.41 |
| filler ↔ 干扰色 | 0.03–0.20 |
| 干扰色 1 ↔ 2 | 0.99 |

说明：

- filler 0/2/4 共享近似方向；
- filler 8 开始偏离；
- 干扰色条件形成另一套子空间；
- 场景/颜色信息并非以不变方式表示，而是随上下文形态变化。

## 7. 诊断结论

失败模式至少有三层：

1. **新意图 100% 含模板记忆/过拟合成分**
   - 评估和训练问法接近；
   - 换问法后下降。

2. **灾难性遗忘 / 共享参数干扰**
   - 新意图单独训练会把旧意图打到 0；
   - joint training 能缓解，但不能完全解决。

3. **上下文相关的表示方向**
   - hidden 里有颜色信息，但方向随 filler/干扰色变化；
   - 共享线性读出无法跨条件复用；
   - 不是单纯“读出忽略信息”，而是表示本身不是不变量。

精确表述：

> 系统没有形成“场景/意图不变量”；它为不同上下文学习了不同的局部表示和输出映射，差异被当成不同子空间里的残差。

## 8. 当前最佳训练侧配方

```text
阶段 A：课程 L0–L4 + 20% replay
阶段 B：额外 mixed L5 24k
阶段 C：新意图逐个加入
  低冲突意图：8k 新数据 + balanced replay 8k
  高冲突意图：先不做，等不变性/结构评估
阶段 D：per-intent / per-form gate
```

目前简单对话指标：

```text
name       100%
feeling    100%
preference 100%
context    100%
distance 0/2/4/8 100%（24k mixed，5 seeds）
```

但这是受控模板分布内的结果。

## 9. 下一步

结构暂不改，先做训练侧不变性验证：

1. **上下文增广**
   - filler 0/2/4/8；
   - 1/2 干扰色；
   - canonical + 多种 paraphrase；
   - 看方向余弦是否提高、行为是否跨条件稳定。

2. **一致性训练/对齐**
   - 同一颜色在不同上下文下，hidden 方向尽量一致；
   - 先只用数据增广，再考虑轻量一致性目标。

3. **条件读出 probe**
   - 用上下文类型做 gate，每种 gate 一个线性读出；
   - 如果行为恢复，说明轻量 gating 可解。

4. **正式化 probe**
   - 当前实验脚本仍在临时目录；
   - 后续应迁移到 `probes/` 并固定数据/评估协议。

5. **结构评估**
   - 如果上下文增广后方向仍不稳定、行为仍跨条件失败，再进入：
     - scene-conditioned readout/gating；
     - 不变性表示；
     - 持久场景状态。

## 9.1 上下文增广复核（2026-12-14）

在场景绑定任务上，把训练数据从少量 canonical 条件扩展到：

```text
filler 0/2/4/8
1/2 个干扰色
canonical + you_what 问法
```

测试未见过的 `filler 16` 和 `very` 问法。

### 行为

| 条件 | seed7 基线 | seed7 增广 | seed17 基线 | seed17 增广 |
|---|---:|---:|---:|---:|
| f0 | 100% | 100% | 100% | 71.7% |
| f8 | 28.3% | 28.3% | 40.0% | 40.0% |
| f16（未训） | 28.3% | 28.3% | 40.0% | 40.0% |
| 1 干扰色 | 66.7% | 83.3% | 100% | 71.7% |
| 2 干扰色 | 43.3% | 88.3% | 100% | 75.0% |
| very paraphrase | 100% | 100% | 100% | 71.7% |

### 方向余弦

| seed | 基线 | 增广 |
|---|---:|---:|
| 7 | 0.371 | 0.341 |
| 17 | 0.365 | 0.310 |

### 结论

- filler 距离上的行为没有改善；
- 干扰色在 seed7 有改善，但 seed17 退化；
- 方向余弦没有提高，反而略降；
- 条件内 hidden 仍可 100% 分类，但跨条件仍不可共享读出。

说明：

> 仅靠上下文数据增广，不能自动形成场景不变的表示；模型仍在为不同上下文学习局部方向。下一步应做条件读出/gating probe，若仍不行则进入结构评估。



### 9.2 Gating probe（2026-12-14）

在增广模型上，用 hidden state 先做上下文分类，再选择一个 per-context 颜色读出。

测试条件：

```text
seen: f0 / f2 / f4 / f8 / d1 / d2
unseen: f16
```

上下文分类器把 f16 全部判为 f8。

颜色读出：

| 条件 | per-context 读出 | 全局共享读出 |
|---|---:|---:|
| f0 | 100% | 100% |
| f2 | 100% | 100% |
| f4 | 100% | 73.3% |
| f8 | 100% | 33.3% |
| d1 | 100% | 100% |
| d2 | 100% | 100% |
| f16（未训） | 73.3%（借用 f8 读出） | 33.3% |

结论：

- hidden state 里的上下文身份是可线性分类的；
- 一旦按上下文路由，颜色读出在已见条件上可以恢复 100%；
- 共享全局读出在 f4/f8/f16 上明显失败；
- f16 用 f8 读出可到 73.3%，但没有真正的外推机制。

这支持下一步做 **context-conditioned readout / gating probe**，而不是直接重写状态表示。

### 9.3 Context-gated readout 原型（2026-12-14）

在增广模型上做离线 gating 原型：

```text
context gate: hidden -> 6 类已见上下文
per-context color readout: 每个上下文一个线性颜色头
compare: global / oracle / learned hard / soft mixture
```

| 条件 | global | oracle | learned hard | soft | seed |
|---|---:|---:|---:|---:|---:|
| f0 | 100% | 100% | 100% | 61.1% | 7 |
| f2 | 100% | 100% | 100% | 61.1% | 7 |
| f4 | 69.4% | 100% | 61.1% | 61.1% | 7 |
| f8 | 38.9% | 100% | 100% | 38.9% | 7 |
| d1 | 100% | 100% | 100% | 58.3% | 7 |
| d2 | 100% | 100% | 100% | 66.7% | 7 |
| f16 | 38.9% | 38.9% | 38.9% | 38.9% | 7 |
| f0 | 100% | 100% | 100% | 100% | 17 |
| f2 | 100% | 100% | 100% | 100% | 17 |
| f4 | 36.1% | 100% | 100% | 100% | 17 |
| f8 | 36.1% | 100% | 100% | 27.8% | 17 |
| d1 | 100% | 100% | 100% | 72.2% | 17 |
| d2 | 100% | 100% | 100% | 83.3% | 17 |
| f16 | 36.1% | 36.1% | 36.1% | 27.8% | 17 |

结论：

- oracle gating 在已见上下文上可以 100%；
- learned hard gating 多数条件也能 100%，但 f4/f8 会混淆；
- soft mixture 没有稳定收益，反而可能把方向混在一起；
- f16 未训条件即使映射到 f8，也只能到 38.9%。

说明：

> 条件读出能解决“已见上下文的路由”，但不能解决“未知上下文的外推/不变量”。下一步要么学习连续 context 变量，要么做跨上下文方向对齐；单靠门控不够。



### 9.4 Memory nodes：多 key 上下文记录与 retrieval probe（2026-12-14）

`core/arch/memory_nodes.py` 已从单一 key/value 记录升级为结构化记录：

```text
MemoryNode
├─ keys: hidden / content / entity / context (+ extra)
├─ context: level / episode / step / passage / schema / source / target /
│           action / demand / factor / state_nodes / input_nodes
├─ value: payload
├─ stats: count / support / recency / uncertainty / last_seen / protected
└─ relations: parent / children / links
```

设计要点：

- 压缩树保留，frame / passage / episode 都有稳定节点 id；
- 父节点只做索引，子节点仍可独立查询；
- 多个 key **不拼接**：hidden / content / entity / focus 分别查询；
- context 是过滤器和先验，不是默认余弦空间；
- `query_tree()` 先查 parent，再展开 children 重排，parent score 只作为 prior；
- `from_experience_tree(..., key_builder=...)` 允许文本适配器注入 content/entity key，核心不写死任务词汇；
- 默认仍是 hidden key，旧行为不变。

#### Probe 设置

正式 probe：`probes/memory_node_retrieval.py`。

- 训练语料只包含 f0 / f2 / f4 / d1 / d2；
- 记忆节点也只从这些已见条件构建；
- 查询覆盖 seen、f8、f16、d1、d2 和三种问法；
- 每个对话在 target `i like <color> .` 处写一个节点；
- 查询时用同一套规则从 prompt 构建 key；
- 四个 key space：
  - `hidden`：模型 hidden state；
  - `content`：对话前缀的 bag-of-words；
  - `entity`：已出现颜色的 multi-hot；
  - `focus`：最后一个颜色（caller-defined，放在 `MemoryKeys.extra`）。

`content` / `entity` 不需要知道答案，只从 prompt 可观测内容构建；`focus` 使用“最后提到的内容”这个通用近因规则。

#### 结果（seed 7 / 17，40 记忆节点 × 40 查询，top-1）

| key | f0–f16 | d1–d2 | paraphrase |
|---|---:|---:|---:|
| hidden | 22.5–50.0% | 27.5–40.0% | 22.5–55.0% |
| content | **100%** | 45.0–85.0% | 45.0–100% |
| entity | **100%** | 40.0–72.5% | 40.0–85.0% |
| **focus** | **100%** | **100%** | **100%** |

top-5 与 top-1 的关系：

- hidden 的 top-5 几乎等于 top-1，说明 query hidden 在跨对话时坍缩到同一簇，不是“差一点找到”；
- content/entity 在 filler 条件下 top-1/top-5 都是 100%，但 distractor 条件下 top-5 仍高于 top-1；
- focus 在所有条件下 top-1/top-5 都是 100%。

#### 结论

- hidden state 不能直接作为跨上下文检索 key；它编码了上下文特异方向，而不是稳定的内容身份。
- content/entity key 能解决 filler 漂移，但 bag-of-words / 集合 key 会丢失顺序和角色；有 distractor 时 target 和 distractor 都在 key 里，top-1 降到 45–85%。
- focus key 解决 distractor：不是“对话里有哪些颜色”，而是“当前焦点是哪个颜色”。
- 所以记忆检索至少需要三类独立地址：
  - hidden：状态相似性；
  - content/entity：内容身份；
  - focus/role：当前指代对象。
- 这不是任务特定结构：核心只提供 key space 和查询接口，具体 `focus` 由适配器构造；如果后续在别的任务也稳定，再考虑提升为一等 key。
- 下一步不是直接做 readout，而是先决定 focus key 的来源：
  - 规则近因（当前 probe）；
  - 学习一个 focus/role 提取器；
  - 或者由上层 query 显式提供。
  然后才做 gated memory readout。

### 9.5 MemoryReadout：门控残差与 ReadoutBank 接入（2026-12-14）

新增 `core/arch/memory_readout.py`：

```text
MemoryReadout(graph, space=..., k=..., temperature=..., support_prior=...)
  .read(key, context=..., before=..., min_support=...)
  -> value / pain / support / uncertainty / gate / nodes / weights
```

门控：

```text
gate = support / (support + prior) * exp(-uncertainty)
residual = gate * (value, pain)
```

设计：

- 不进入 `φ`，不改变 memory graph；
- 空检索返回全零；
- 低 support / 高 uncertainty 自动压低；
- value/pain 有上限；
- `before` 用于在线读取防泄漏；
- 自定义 `value_fn` / `pain_fn` 支持非标准 payload。

`ReadoutBank` 增加 opt-in 接口：

```python
bank.enable_memory_readout(readout, scale=1.0)
bank.input_batch(
    states,
    memory_keys=keys,
    memory_before=(episode, step),
)
```

- 默认 `memory_readout=None`；
- 不传 `memory_keys` 时完全走旧路径；
- 残差在 risk 组合之前加入。

#### 机制 smoke（不是能力结论）

临时脚本：`dialogue_memory_readout_probe.py`。

- 每个对话用唯一 context key 写一个 preference 节点；
- 回答位置用同一 context key 读回；
- 把 `gate * target` 加到颜色 logits；
- baseline vs memory：

| seed | baseline f16 | memory f16 | gate |
|---|---:|---:|---:|
| 7 | 27.5% | 100% | 0.500 |
| 17 | 42.5% | 100% | 0.500 |

解释：

- 这证明“写入 → 检索 → 门控残差 → 影响输出”的链路是通的；
- 但 context key 是完美 episode handle，memory payload 直接是答案，所以这不是学习到的记忆收益；
- 下一步必须把 perfect context key 换成 focus/content key，并在 held-out episode 上评估 gate 校准。

测试：

- `tests/test_memory_readout.py`：11 条；
- `tests/test_readout.py`：2 条集成测试；
- 全量：`1508 tests OK (1 skipped)`。

### 9.6 Held-out focus/content readout 与 gate 校准（2026-12-14）

正式 probe：`probes/memory_readout_dialogue.py`。

记忆只从 seen conditions 写入；查询覆盖 f8/f16/d1/d2。gate 现在包含：

```text
gate = support/(support+prior)
     * exp(-uncertainty)
     * confidence(top score, margin)
     * consensus(label entropy)
```

`consensus` 从检索节点的 `target` 标签计算：top-k 记忆指向不同颜色时降低。

结果（seed 7/17，已有记忆，canonical）：

| key | filler f0–f16 hit | distractor hit | consensus d1/d2 | gated answer |
|---|---:|---:|---:|---:|
| focus | 100% | 100% | 1.000 | 100% |
| content | 100% | 70.0–95.0% | 0.637–0.914 | 70.0–97.5% |
| entity | 100% | 57.5–82.5% | 0.040–0.675 | 70.0–92.5% |

baseline f16 为 27.5%，focus readout 后为 100%。

关键观察：

- focus key 是唯一在 distractor 下仍 100% 命中的 key；
- content/entity 在 distractor 下 hit 下降，consensus 随之下降，gate 从 0.25 降到 0.01–0.23；
- 但 gate 校准还不够：content d1 的 gated answer 70.0%，baseline 72.5%；entity d1 seed17 gated 75.0%，fixed 82.5%；
- miss 查询的 gate 通常低于 hit（例如 entity d2 seed7：0.077 vs 0.086），但分布仍有重叠；
- 所以“有 gate”不等于“该信”；检索错误时，门控只能减少伤害，不能保证收益。

结论：

- focus/role key + consensus 是目前最有希望的方向；
- 在 focus key 稳定之前，不要把 memory readout 接入默认决策路径；
- retrieval margin 对“很多同 key 记忆”不敏感；consensus 更有效，但仍不足；
- 下一步应做 abstain / fallback：gate 或 consensus 低于阈值时退回原读出，而不是强行注入。

### 9.7 Abstain / fallback 与 key 选择（2026-12-14）

`MemoryReadout` 增加：

```python
MemoryReadout(..., min_gate=0.2, min_consensus=0.8)
```

规则：

- `gate < min_gate` 或 `consensus < min_consensus` 时；
- 返回 `abstained=True`、`abstain_reason="gate" / "consensus"`；
- `gate=0`，残差为零；
- 仍保留 `value/pain/nodes/weights` 供诊断。

在 `probes/memory_readout_dialogue.py` 上做阈值对照：

| 配置 | focus | content d1 (s7/s17) | entity d2 (s7/s17) |
|---|---:|---:|---:|
| baseline | 27.5–85.0% | 72.5 / 75.0% | 80.0 / 85.0% |
| no abstain | **100%** | 70.0 / 70.0% | 72.5 / 92.5% |
| gate .2 + cons .8 | **100%** | 80.0 / 70.0% | 75.0 / 85.0% |
| gate .24 + cons .95 | **100%** | 80.0 / 70.0% | 75.0 / 85.0% |

结论：

- abstain 能减少错误注入，但不能消除：content d1 seed17 仍低于 baseline，entity d2 seed7 仍低于 baseline；
- 原因是 **gate 不能区分 key 的好坏**：focus 和 content/entity 的 gate 都在 0.25 附近；
- 真正可靠的分界不是阈值，而是 **key space 本身**：
  - `focus`：当前指代对象，distractor 下仍 100% 命中，适合直接读出；
  - `content/entity`：适合做候选召回、过滤和诊断，不适合直接注入 value/pain；
- 因此策略应该是：
  - 只用 `focus` 作为 value/pain 注入 key；
  - content/entity 只做粗召回或 context prior；
  - 阈值只作为二次保险，不承担主要判断。

当前默认路径仍未接入 memory readout。

### 9.8 长 filler：记忆读出越过模型窗口（2026-12-14）

正式 probe：`probes/memory_readout_long_filler.py`。

设置：

- 5 seeds：7 / 17 / 27 / 37 / 47；
- 记忆只从 seen conditions 写入；
- 查询 filler f0 / f4 / f8 / f16 / f32 / f64；
- focus / content key；
- 每个条件 40 次查询。

baseline 颜色答案：

| 条件 | baseline |
|---|---:|
| f0 | 30.0–100% |
| f4–f64 | 27.5–35.0% |

一旦 filler 超过模型窗口，hidden state 不再携带 target，baseline 基本回到 chance。

记忆读出：

| key | hit f0–f64 | gated f0–f64 | gate | consensus |
|---|---:|---:|---:|---:|
| focus | 100% | 100% | 0.250 | 1.000 |
| content | 100% | 100% | 0.241–0.249 | 1.000 |

结论：

- 记忆读出可以把窗口外的 target 恢复到 100%；
- 这是 pure filler，没有 distractor，所以 content 也能 100%；
- distractor 下只有 focus 可靠（见 9.6 / 9.7）；
- 仍是 open-loop probe，不是 planner 闭环，但证明记忆读出可以补偿模型窗口限制。

### 9.9 Recall trigger：从机制 1 切到机制 2（2026-12-14）

新增 `core/arch/recall.py`：

```text
RecallSignal:
  uncertainty / prediction_error / conflict / novelty / risk / horizon / margin

RecallController:
  mode = "any" | "score"
  每个信号有独立阈值
  返回 RecallDecision(triggered, score, reasons)
```

定位：

```text
机制 1 = 编译先验（field / logits / region / edge / rule）
机制 2 = MemoryGraph + MemoryReadout
RecallController = 决定要不要启动机制 2
```

正式 probe：`probes/recall_trigger_dialogue.py`。

fast signal：

```text
uncertainty = 1 - max_prob
margin      = top1_prob - top2_prob
horizon     = prompt_tokens / window
```

触发设置：

```text
uncertainty > 1.0
margin < 0.0
horizon > 1.0
```

也就是只由窗口溢出触发。

结果（seed 7 / 17，40 次查询）：

| 条件 | baseline | always memory | triggered | trigger rate |
|---|---:|---:|---:|---:|
| f0 | 52.5 / 100% | 100% | 52.5 / 100% | 0.0 |
| f4 | 27.5% | 100% | 27.5% | 0.0 |
| f16 | 27.5% | 100% | **100%** | **1.0** |
| f64 | 27.5% | 100% | **100%** | **1.0** |
| d2 | 80.0 / 85.0% | 100% | 80.0 / 85.0% | 0.0 |

结论：

- horizon trigger 能干净地区分“窗口内”和“窗口外”；
- 窗口内保持机制 1，不做无谓回想；
- 窗口外启动机制 2，f16/f64 从 27.5% 恢复到 100%；
- 这是两种机制分工的第一个可运行版本。

限制：

- f4 的 baseline 只有 27.5%，但仍在窗口内，horizon 不会触发；
- 也就是说 horizon 只能处理“上下文超出容量”，不能处理“窗口内但先验不准”；
- uncertainty / margin 单独使用时校准很差：之前阈值下触发率 100%，无法区分 f0 和 f16；
- 需要更好的机制 1 置信度信号，例如 prediction error、ensemble disagreement、novelty，而不是单纯的 logit margin。

测试：

- `tests/test_recall.py`：11 条；
- 全量：`1519 tests OK (1 skipped)`。

### 9.10 NLL z-score：窗口内低置信也能触发（2026-12-14）

问题：raw NLL 不可跨 seed。

seed 7：

```text
f0  4.22
f4  4.82
f16 5.69
f64 6.87
d2  4.59
```

seed 17：

```text
f0  5.19
f4  5.51
f16 6.06
f64 7.03
d2  5.57
```

固定阈值 4.9 在 seed 7 上有效，在 seed 17 上会把所有条件都触发。

新增：

```text
RunningScale:
  decay / min_count / mean / var
  .update(value)
  .z(value)

RecallSignal.prediction_nll_z
RecallController.prediction_nll_z_threshold = 2.0
```

Probe 校准：

- 每个 model 在 f0 的 40 条 prompt 上更新 `RunningScale`；
- 评估时使用 `z(nll)`；
- 触发条件：

```text
horizon > 1.0 or nll_z > 2.0
```

结果（seed 7 / 17，40 次查询）：

| 条件 | baseline | triggered | trigger rate |
|---|---:|---:|---:|
| f0 | 52.5 / 100% | 52.5 / 100% | 0.0 |
| f4 | 27.5% | **100%** | **1.0** |
| f16 | 27.5% | **100%** | **1.0** |
| f64 | 27.5% | **100%** | **1.0** |
| d2 | 80.0 / 85.0% | **100%** | **1.0** |

结论：

- NLL z-score 捕获了窗口内的 f4 失败；
- horizon 捕获 f16/f64；
- f0 不触发，保持机制 1；
- 单一 `z > 2.0` 阈值在两个 seed 上都工作；
- d2 也会触发（distractor 提高 NLL），但 focus 读出正确，没有伤害；
- 这是“机制 1 低置信 → 机制 2”的第一个跨 seed 可用信号。

限制：

- calibration 用 f0 是 probe 设定；真实系统需要 known-easy 基线或在线 running baseline；
- d2 的无谓回想说明 trigger 仍偏保守；
- 这是答案层 probe，不是 planner 闭环。

### 9.11 真实代码数据：kNN 记忆对 next-token 的效果（2026-12-14）

正式 probe：`probes/memory_code_knn.py`。

数据：

- `core/arch/*.py`，300,775 tokens；
- train 120k，vocab 512，hidden 128，2 epochs；
- dev：train 后 3 个 1024-token 窗口，共 3069 个预测位置；
- memory：15k 节点（stride 8），hidden/content key，value = next token。

读出：

```text
p = (1 - λ) * p_model + λ * p_memory
p_memory = softmax(cos / T) 的 top-k next-token 投票
k = 16, T = 0.1
```

结果（3 seeds：7 / 17 / 27）：

| key | λ | NLL | top1 |
|---|---:|---:|---:|
| baseline | — | 2.531–2.548 | 0.526–0.529 |
| hidden | 0.4 | **1.835–1.849** | **0.565–0.567** |
| content | 0.1 | 2.065–2.073 | 0.527–0.529 |

单独 memory 的 top1：

```text
hidden  0.552–0.558
content 0.272
```

结论：

- 真实代码、真实 held-out 窗口上，hidden-key memory 把 NLL 降低约 **27.7%**；
- top1 从 0.526–0.529 提升到 0.565–0.567；
- content key 也能降 NLL，但明显弱于 hidden key；
- 这是记忆组件第一次在真实数据上给出稳定正效果（3 seeds）。

限制：

- retrieval 用向量化矩阵乘，不是 `MemoryGraph.query` 的 Python top-k，但使用的是同一批 `MemoryNode` 的 keys/values；
- 这是 kNN-LM 读出，不是 `MemoryReadout` 的 gate/consensus；
- 语料是代码，不是自然语言；
- 记忆只存 next token，不是完整 transition；
- 没有 planner / decision 闭环。

下一步：

- 给 kNN 读出加 gate / consensus / abstain；
- 在 Markdown 或真实文本上重复；
- 再考虑 planner 闭环。

### 9.12 真实代码行补全：NLL 提升没有稳定转化为序列收益（2026-12-14）

正式 probe：`probes/memory_code_completion.py`。

任务：

- held-out 代码行，长度 5–24 tokens；
- prompt = 前 32 tokens；
- greedy 生成整行；
- memory = hidden-key kNN，λ = 0.2，k = 16，T = 0.1；
- 每个 seed 可用 52 行；
- seeds 7 / 17 / 27。

指标：

```text
exact       整行完全匹配
token_acc   生成 token 与 target 的对齐率
top1/top5   teacher-forced 下一 token
tokenize    prompt + generated 的 tokenize 是否成功
ast         prompt + generated 的 ast.parse 是否成功
```

结果：

| seed | method | exact | token_acc | top1 | top5 | tokenize | ast |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | baseline | 0.038 | 0.233 | 0.597 | 0.816 | 0.404 | 0.000 |
| 7 | memory | 0.038 | **0.245** | 0.600 | 0.817 | **0.519** | 0.019 |
| 17 | baseline | 0.038 | 0.229 | 0.602 | 0.818 | 0.481 | 0.000 |
| 17 | memory | 0.019 | 0.224 | 0.601 | 0.819 | 0.404 | 0.000 |
| 27 | baseline | 0.019 | 0.227 | 0.605 | 0.823 | 0.385 | 0.000 |
| 27 | memory | 0.019 | 0.225 | 0.601 | 0.817 | 0.404 | 0.000 |

结论：

- 9.11 的 NLL 提升没有稳定转化为 greedy 行补全收益；
- seed 7 的 token_acc 和 tokenize 改善，seed 17 反而下降，seed 27 基本中性；
- exact 本来就极低，memory 没有提升；
- AST 成功接近 0，主要因为 prompt 是函数中段，短续写无法形成完整模块；
- 原因：
  - NLL 是平均概率改善，不等于 argmax 序列改善；
  - kNN 的 token 投票会引入噪声，改变 greedy 选择；
  - 固定 λ 不知道当前 token 是否该信记忆。

这正说明需要 **token/context 级 gate / consensus / abstain**，而不是固定混合系数。

下一步：

- 用 top-k 一致性作为 token 级 gate；
- 只在记忆投票一致时覆盖 argmax；
- 再看 exact / token_acc / tokenize 是否稳定；
- 不能只用 NLL 证明记忆有效。

### 9.13 真实 Markdown 文本：kNN 记忆的 next-char 效果（2026-12-14）

正式 probe：`probes/memory_text_knn.py`。

数据：

- `docs/**/*.md` 清洗后的中文正文；
- 439,404 chars；
- train 120k，vocab 512，hidden 128，2 epochs；
- dev：train 后 3 个 1024-char 窗口，共 3069 个预测位置；
- memory：15k 节点（stride 8），hidden/content key，value = next char。

参数：

```text
k = 16
T = 0.1
λ grid = 0.02 / 0.05 / 0.1 / 0.2 / 0.4
```

结果（seeds 7 / 17 / 27）：

| key | λ | NLL | top1 |
|---|---:|---:|---:|
| baseline | — | 4.039–4.042 | 0.257–0.262 |
| hidden | 0.2 | **3.687–3.699** | 0.265–0.267 |
| hidden | 0.4 | 3.739–3.753 | **0.277** |
| content | 0.1 | 3.796–3.800 | 0.258–0.264 |

单独 memory 的 top1：

```text
hidden  0.256–0.265
content 0.094
```

结论：

- Markdown 中文正文上记忆也有效，但弱于代码；
- hidden λ=0.2：NLL 降低约 **8.6–8.7%**，top1 提升约 0.3–1.0 点；
- hidden λ=0.4：top1 到 0.277，但 NLL 略差于 0.2；
- content key 降 NLL 约 6.0%，top1 基本中性；
- hidden 仍然强于 content；
- 3 seeds 稳定。

与代码对比：

| 语料 | baseline NLL | hidden λ | NLL 降幅 | top1 提升 |
|---|---:|---:|---:|---:|
| 代码 | 2.53–2.55 | 0.4 | 约 27.7% | +3.6–3.8 点 |
| Markdown | 4.04 | 0.2 | 约 8.6% | +0.3–1.0 点 |

解释：

- 代码局部可预测性更高，记忆更容易命中；
- 中文正文的长程依赖、同义表达和低频字更多，hidden key 的收益较弱；
- 这不是“记忆无效”，而是“记忆收益依赖语料的局部可预测性”。

限制：

- 仍是 next-char LM，不是段落续写质量；
- 仍是 kNN 读出，不是 gate/consensus；
- 向量化检索，不是 `MemoryGraph.query`；
- 没有 planner 闭环。

下一步：

- 用 gate/consensus 重新评估 Markdown；
- 看段落续写的 NLL / top-k / 重复率；
- 再考虑真实任务。

### 9.14 加长对话轮次：检索 100%，读出强度成为瓶颈（2026-12-14）

正式 probe：`probes/dialogue_long_turns.py`。

训练：

- 3000 条短混合对话（name / feeling / preference）；
- 2 epochs；
- 256+ 条 preference memory。

条件：

```text
short             无 profile，无 distractor，无 filler
profile0          name/feeling，无 filler
facts4 / facts8   4 / 8 个 distractor colour facts
turns4 / 8 / 16   4 / 8 / 16 个 filler exchanges
facts8_profile0   facts + profile
facts4_turns8
facts8_turns16
```

baseline（seed 7 / 17，40 次查询）：

| 条件 | seed7 | seed17 |
|---|---:|---:|
| short | 100% | 100% |
| profile0 | 100% | 100% |
| facts4 | 100% | 100% |
| facts8 | 100% | 100% |
| turns4 | 67.5% | 32.5% |
| turns8 | 42.5% | 32.5% |
| turns16 | 42.5% | 32.5% |
| facts8_profile0 | 100% | 100% |
| facts4_turns8 | 35.0% | 40.0% |
| facts8_turns16 | 25.0% | 27.5% |

检索：

```text
focus hit = 100% 所有条件
gate      = 0.250
consensus = 1.000
```

记忆答案（alpha=6）：

| 条件 | seed7 | seed17 |
|---|---:|---:|
| turns4 | 100% | 82.5% |
| turns8 | 100% | 60.0% |
| turns16 | 100% | 60.0% |
| facts4_turns8 | 100% | 75.0% |
| facts8_turns16 | 100% | 55.0% |

alpha=12：

```text
两个 seed 的所有条件都 100%
```

结论：

- 单纯增加 fact 数量（facts4 / facts8）不伤 baseline；
- 增加 filler 轮次（turns4+）会让 baseline 掉到接近 chance；
- focus 检索在所有长轮次下仍然 100%；
- 真正的瓶颈是 **读出注入强度**，不是记忆检索：
  - alpha=6 在 seed17 上不够；
  - alpha=12 足够；
  - gate 仍是常数 0.25，没有自适应。
- 这与前面的结论一致：
  - 检索 key 对了；
  - 读出尺度和 gate 还没校准。

下一步：

- 用 logit margin / memory gate 自适应决定注入强度；
- 而不是任务级固定 alpha；
- 再看长轮次下是否稳定 100%。

### 9.15 自适应读出强度：修复 under-injection，但不修复错误检索（2026-12-14）

正式 probe：`probes/dialogue_adaptive_readout.py`。

自适应规则：

```text
memory_color = argmax(dist)
need = max(0, top_logit - logit[memory_color] + delta)
bias = need / (gate * dist[memory_color]) * gate * dist
if gate < min_gate or consensus < min_consensus:
    bias = 0
```

对比：

```text
baseline
fixed6
fixed12
adapt0.5
adapt1
adapt1_gated（min_gate=0.05, min_consensus=0.8）
```

#### focus

| 条件 | baseline s7/s17 | fixed6 s7/s17 | fixed12 | adapt1 | gated |
|---|---:|---:|---:|---:|---:|
| short | 100 / 100 | 100 / 100 | 100 | 100 | 100 |
| facts2 | 100 / 100 | 100 / 100 | 100 | 100 | 100 |
| turns4 | 67.5 / 32.5 | 100 / 82.5 | 100 | 100 | 100 |
| turns8 | 42.5 / 32.5 | 100 / 60.0 | 100 | 100 | 100 |
| turns16 | 42.5 / 32.5 | 100 / 60.0 | 100 | 100 | 100 |
| facts2_turns8 | 32.5 / 20.0 | 100 / 52.5 | 100 | 100 | 100 |
| facts4_turns8 | 35.0 / 40.0 | 100 / 75.0 | 100 | 100 | 100 |
| facts8_turns16 | 25.0 / 27.5 | 100 / 55.0 | 100 | 100 | 100 |

focus 结论：

- adaptive 0.5 / 1.0 / gated 在两个 seed 上全部 100%；
- fixed6 的 seed17 under-injection 被修复；
- 不需要任务级固定 alpha。

#### content

| 条件 | baseline s7/s17 | fixed6 | fixed12 | adapt1 | gated |
|---|---:|---:|---:|---:|---:|
| facts2 | 100 / 100 | 92.5 / 90.0 | 80.0 / 80.0 | 80.0 / 65.0 | 80.0 / 77.5 |
| turns4 | 67.5 / 32.5 | 100 / 60.0 | 100 / 100 | 100 / 100 | 100 / 100 |
| turns8 | 42.5 / 32.5 | 100 / 60.0 | 100 / 100 | 100 / 100 | 100 / 100 |
| facts8_turns16 | 25.0 / 27.5 | 62.5 / 27.5 | 62.5 / 57.5 | 62.5 / 57.5 | 62.5 / 55.0 |

content 结论：

- content 在长 filler 下能帮，但不能稳定到 100%；
- 在只有 facts/distractor 的干净 baseline 上，content 反而把 100% 拉到 65–80%；
- gated 也没有救回来，因为错误的 content 记忆可能“全体一致”，consensus 很高；
- 这说明：
  - 自适应强度能修复 under-injection；
  - 不能修复 wrong retrieval；
  - key 选择仍然比 gate 更重要。

总体结论：

```text
focus + adaptive -> 稳定 100%
content + adaptive -> 仍会被错误记忆带偏
```

下一步：

- focus-only adaptive readout；
- content/entity 只做召回/候选，不做直接注入；
- 再做决策闭环。

### 9.16 核心读出接口：label distribution + margin bias + focus-only 策略（2026-12-14）

`MemoryReadout` 新增：

```text
read(...).labels                 归一化后的检索标签分布
label_distribution(key, ...)     只取标签分布
margin_bias(
    base_scores, key,
    label_to_index=...,
    delta=1.0,
    min_gate=...,
    min_consensus=...,
)                                让记忆标签至少超过 base_top + delta
```

`margin_bias` 的语义：

```text
need = max(0, base_top - base[label] + delta)
bias = need / (gate * mass) * gate * label_distribution
```

安全条件：

- `abstained=True` → 零 bias；
- `gate < min_gate` → 零 bias；
- `consensus < min_consensus` → 零 bias；
- label 不在 `label_to_index` → 零 bias。

另外：

- label-only 节点也会进入读出（不要求有 `net`/`pain`）；
- `MemoryReadoutResult.labels` 暴露标签分布；
- `ReadoutBank.enable_memory_readout(..., allowed_spaces=("focus",))`
  可以限制直接注入的 key space；
- 默认 `allowed_spaces=None`，旧路径不变。

Probe 已改用核心 `margin_bias`，结果与 9.15 一致：

```text
focus + adapt1：
  short / facts2 / turns4 / turns8 / turns16
  facts2_turns8 / facts4_turns8 / facts8_turns16
  seeds 7 / 17 全部 100%
```

content 仍然不安全：

```text
facts2 baseline 100% -> content memory 65–80%
gated 也不能恢复
```

测试：

```text
tests/test_memory_readout.py：15 条
tests/test_readout.py：4 条 memory 集成
全量：1526 tests OK (1 skipped)
```

当前注入策略：

```text
focus   -> 允许直接注入
content -> 只做召回/候选
entity  -> 只做召回/候选
```

### 9.17 审查修复：构造器兼容与重复检索（2026-12-14）

- `MemoryNode.from_key(id, kind, key, value, ...)`：
  兼容旧的 `key` 构造形状；
- `MemoryReadout.margin_bias(..., result=...)`：
  可以复用已完成的 `read`，避免同一 key 检索两次；
- `ReadoutBank` 集成测试增加：
  `input_batch(memory_keys=...)` 不修改输入 `states`；
- 新增 `test_from_key_preserves_legacy_shape`；
- `tests/test_memory_readout.py`：15 条；
- `tests/test_readout.py`：4 条 memory 集成；
- 全量：`1527 tests OK (1 skipped)`。

### 9.18 MemoryRegisterBank：上下文寄存器（2026-12-14）

新增：

```text
core/arch/memory_registers.py
  RegisterSlot
  MemoryRegisterBank
```

定位：

```text
State.vector          = 状态寄存器
MemoryRegisterBank    = 上下文寄存器 / 工作集
MemoryGraph           = 长期记忆存储
RecallController      = 何时 load
MemoryReadout         = 从寄存器读出
```

接口：

```python
bank = MemoryRegisterBank(slots=8, policy="lru")
bank.load(graph, key, space="focus", k=4)
bank.write(node, pinned=True)
bank.read(slot_id)
bank.query(key, space="focus", k=4)
bank.tick()
bank.invalidate(node_id=...)
bank.clear()
bank.summary()
```

特性：

- 固定容量；
- O(1) slot 访问；
- `query` 与 `MemoryGraph.query` 同接口，`MemoryReadout` 可以直接读；
- 只保存 `MemoryNode` 引用，不复制长期存储；
- LRU 用 `last_used`，不是只看 `age`；
- pinned 槽位不参与淘汰。

Demo：`probes/memory_register_demo.py`。

结果：

```text
graph 12 nodes, register 4:
  labels=red, gate=0.250
  register labels=red, gate=0.250

register 2 slots, load red/blue/green:
  green 保留
  red 查询 gate=0（无效果）
  evictions=4
```

测试：

```text
tests/test_memory_registers.py：7 条
全量：1534 tests OK (1 skipped)
```

当前状态：

```text
MemoryRegisterBank 已有
MemoryReadout 可读寄存器
System/planner 未接入
```

### 9.19 Graph vs register readout：长轮次对话（2026-12-14）

正式 probe：`probes/memory_register_dialogue.py`。

设置：

- 模型训练同 `dialogue_long_turns`；
- 240 条 preference memory；
- 条件：turns4 / turns8 / turns16 / facts8_turns16；
- seeds 7 / 17；
- 20 次查询，每次重复 100 次读出；
- graph readout：每次都查 `MemoryGraph`；
- register readout：先 `load` top-4 到 4 槽，再重复读寄存器。

结果：

| 条件 | seed | baseline | graph | register |
|---|---:|---:|---:|---:|
| turns4 | 7 | 50.0% | 100% | 100% |
| turns8 | 7 | 35.0% | 100% | 100% |
| turns16 | 7 | 35.0% | 100% | 100% |
| facts8_turns16 | 7 | 30.0% | 100% | 100% |
| turns4 | 17 | 35.0% | 85.0% | 85.0% |
| turns8 | 17 | 35.0% | 60.0% | 60.0% |
| turns16 | 17 | 35.0% | 60.0% | 60.0% |
| facts8_turns16 | 17 | 25.0% | 55.0% | 55.0% |

latency（每 100 次读出平均）：

```text
graph read:     0.95–1.02 ms
register read:  0.060–0.068 ms
register load:  0.88–1.01 ms
amortised speedup: 12.5–14.0x
```

结论：

- register 完全保持 graph 的读出准确率；
- register read 约快 14–16 倍；
- load 成本约等于一次 graph read；
- 100 次读出时，load 被完全摊销，总速度约 13x；
- seed17 的 55–85% 是 9.14 的固定 alpha under-injection，不是寄存器问题；
- 图只有 240 节点，真实大图寄存器优势会更大。

限制：

- 仍是单 episode 查询；
- register 生命周期仍由 probe 手动管理；
- 没有接 System/planner。

### 9.20 当日收束：记忆链路与证据（2026-12-14，修复前）

今天的最终记忆链路：

```text
ExperienceTree
  -> MemoryGraph
     -> MemoryRegisterBank
        -> MemoryReadout
           -> ReadoutBank
              -> planner

RecallController
  -> 决定是否启动 MemoryGraph / RegisterBank
```

已验证的效果：

| 实验 | 结果 |
|---|---|
| focus 检索 f0–f64 | 100% |
| 长 filler 对话 | baseline 27.5–35% → focus memory 100% |
| 加长对话轮次 + adaptive | focus 100% / 2 seeds |
| 真实代码 next-token | NLL 2.54 → 1.84，约 -27.7% |
| 真实 Markdown next-char | NLL 4.04 → 3.69，约 -8.6% |
| graph vs register 读出 | 准确率一致，100 次读约 13x 加速 |
| 代码行补全 | 序列级不稳定，固定 λ 不够 |
| content/entity 直接注入 | 不安全，只适合召回 |

当前状态：

```text
MemoryNode / MemoryGraph       已有
MemoryRegisterBank             已有
MemoryReadout                  已有
RecallController               已有
ReadoutBank opt-in 注入        已有
margin_bias / abstain          已有
System / planner 自动接入       未接
在线 MemoryGraph 更新           未接
持久化                          未接
focus key 学习/适配             未接
```

测试：

```text
全量：1534 tests OK (1 skipped)
```

一句话：

> **记忆已经是一条可检索、可读出、可门控、可触发、可寄存的 opt-in 侧路；它还不是默认决策路径的一部分。下一步是 focus adapter、在线更新和 planner 闭环。**

<a id="retest"></a>

### 9.21 修复后复测（2026-12-14）

**经历时间和工作记忆**　帧、阶段、整局一律用局内从 0 开始的最后观测步，查询仅允许早于当前步的记录。阶段快照和建键回调排除后续回报、终止方式和事后信用分配。完整经历树仍保留这些反馈。寄存器加载新图时核对引用，淘汰时保护本批排名靠前的节点。停用节点不参与查询。命中按一次单槽读取、按编号读取或查询计数。

**对话**　旧的 focus 直接使用最后一个颜色，旧的记忆前缀还会包含回答。现在只用提问前的陈述建库，查询只看回答前的前缀。focus 使用全词表相邻符号对的出现标记。干扰事实与偏好陈述有不同语义，目标位置可变。运行 `python probes/memory_node_retrieval.py --position-control`，种子 7、17 各枚举 324 例，末色基线命中 180 例，focus 读出命中 324 例，其中末色与答案不同的 144 例全部命中。这只验证给定固定特征的检索，尚未验证自主学习指代关系。

**主动召回**　提示 NLL 按时间步在词表维归一化。运行 `python probes/recall_trigger_dialogue.py`，种子 7、17 各 5 组，每组 40 例，`z > 2` 总计触发 0/400。f16 和 f64 的触发来自长度阈值。窗口内 f4 与 d2 未触发。模型读入完整前缀，64 是该实验的触发长度参数。

**真实语料**　输入保留未知符号，训练记忆跳过未知后继，模型与混合读出在同一批已知后继上计算 NLL 和 Top-1，保留完整模型 softmax 分母。训练 120k，词表 512，2 轮，stride 8，k=16，T=0.1。下表是种子 7、17、27 的均值，沿用旧报告的 hidden 混合权重。各项均取自 3 个开发窗口，共 3069 个预测位置。

| 语料 | 有效位置 | λ | 基础 NLL → 混合 NLL | 基础 Top-1 → 混合 Top-1 |
|---|---:|---:|---:|---:|
| 冻结 e1a88be 的 core/arch | 2769 | 0.4 | 1.7764 → 1.7731 | 56.5% → 57.1% |
| 修复后工作区的 core/arch | 2726 | 0.4 | 1.7294 → 1.7213 | 57.1% → 57.8% |
| 仓库 Markdown 中文正文 | 2875 | 0.2 | 3.5515 → 3.5339 | 27.6% → 28.2% |

代码文件变化会移动开发窗口。用 `python probes/memory_code_knn.py --root <冻结源码根目录> --seed 7` 固定语料，目录下应有 `core/arch`。三个真实语料脚本默认读取当前仓库。开发扫描中，冻结代码 λ=0.2 得到 1.7478，中文 λ=0.1 得到 3.5207，需在新窗口确认。工作区代码补全在种子 7 有 36 条可评分行，生成 token 准确率从 17.7% 升至 21.3%，整行命中均为 0/36。以上实验未改变默认规划器。

### 9.22 扩展复测：更多 seed 与边界测试（2026-12-15）

在 8394203 上补充了更多 seed 与单元测试。

**focus position control**（5 seeds：7 / 17 / 27 / 37 / 47）：

```text
每个 seed：cases=324, last_colour=180, focus_top1=324,
          nonlast_correct=144/144
合计：1620 例，focus 1620/1620，末色 900/1620
```

**recall trigger**（5 seeds，40 queries）：

```text
nll_z > 2 触发：0 / 1000
f16 / f64：由 horizon 触发
f0 / f4 / d2：不触发
```

**真实代码 kNN**（5 seeds：7 / 17 / 27 / 37 / 47）：

| 配置 | NLL 均值 | Top-1 均值 |
|---|---:|---:|
| baseline | 1.8403 | 56.96% |
| hidden λ=0.2 | 1.8112 | 57.32% |
| hidden λ=0.4 | 1.8415 | 57.64% |

结论不变：收益很小，λ=0.4 的 NLL 并不优于 baseline。

**Markdown kNN**（3 seeds：7 / 17 / 27）：

| 配置 | NLL 均值 | Top-1 均值 |
|---|---:|---:|
| baseline | 3.5026 | 27.93% |
| hidden λ=0.2 | 3.4736 | 28.80% |

**代码行补全**（3 seeds，每个 40 行）：

```text
token_acc：32.07% -> 34.13%（+2.07 点）
top1：     64.70% -> 65.73%（+1.03 点）
exact：    seed7 7.5->5.0，seed17 10->10，seed27 7.5->5.0
tokenize： 混合方向
AST：      全部 0
```

结论：token 级小收益跨 seed 一致；整行匹配不稳定。

**graph vs register**（3 seeds）：

```text
graph / register 准确率完全一致
50 次重复读出：speedup 约 13.2–14.7x
```

**register_second_read**（seed 8101）：

```text
single   wins 156/256
spare    wins 256/256, corrected 100, lost 0
fixed    wins 184/256, corrected 69, lost 72
adaptive wins 256/256, corrected 100, lost 0, operations 1698
```

**新增单元测试**：

- `test_query_tree_respects_filters_and_falls_back`
- `test_visible_slots_is_read_only_and_filters`

全量：

```text
1577 tests OK (1 skipped)
```

说明：当前工作树包含 96a5c75 新增的 core 文件，代码 kNN 的 `known=2838`（文档表为 2726），Markdown `known=2879`（文档表为 2875），绝对数值有窗口偏移；但所有方向与结论一致。

## 10. 复现脚本（临时）

当前实验脚本位于：

```text
C:\Users\HX370\AppData\Local\Temp\opencode\
  # text / code
  clean_md.py
  symbol_continue.py
  symbol_continue_one.py
  code_token_smoke.py
  code_continue.py
  code_token_diag.py

  # dialogue / curriculum
  dialogue_curriculum.py
  dialogue_training_experiments.py
  dialogue_mixed_sweep.py
  dialogue_new_intent.py
  dialogue_paraphrase.py
  dialogue_memory_readout_probe.py
  dialogue_focus_readout_probe.py
  dialogue_long_filler_probe.py

  # scene / retrieval
  scene_binding_probe.py
  scene_binding_extended.py
  scene_augmentation.py
  readout_probe.py
  gating_prototype.py
  memory_retrieval_probe.py
```

正式 probe：

```text
probes/memory_node_retrieval.py
probes/memory_readout_dialogue.py
probes/memory_readout_long_filler.py
probes/recall_trigger_dialogue.py
probes/memory_code_knn.py
probes/memory_code_completion.py
probes/memory_text_knn.py
probes/dialogue_long_turns.py
probes/dialogue_adaptive_readout.py
probes/memory_register_demo.py
probes/memory_register_dialogue.py
```

`MemoryGraph` / `MemoryNode` / `from_experience_tree` 已进入核心：

```text
core/arch/memory_nodes.py
tests/test_memory_nodes.py
```
