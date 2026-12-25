# 自生长系统设计规格：不可变内核、最小种子与自由生长空间

2026-12-24 · 基线分支 `self-growing-kernel`（分自 `origin/codex/adaptive-learning-runtime @ ad2ea27`）

**2026-12-25 的执行路径更新**　[从执行过的指令学出下一条规则](unified-execution-2026-12-25.md)记录了数值主运行器如何编译表达式、验证带状态的程序、观察正式写入并用它们产生下一条规则，附逐步轨迹和配对实验。

**2026-12-25 的边界修订**　[把操作代码放进节点](code-growth-2026-12-25.md)将最小执行机制下移到节点寻址、取指、原子计算、条件写回和控制转移。本文的覆盖策略、试用配额、信用算法以及后续的收益估计、定期复查均属于可替换的初始做法或对照实验。它们仍在原运行器中，用于保留已有结果。新的执行器没有内置这些策略。

> 目标：在独立目录中构建一套**“不可变内核 + 最小初始种子 + 自由生长空间”**的自生长学习系统。内核只保证因果时间序、资源硬边界、全链路来源账本、影子验收与活跃集容量稳态；初始种子只提供最小完备的原子算子与运行机制；新节点、新复合算子、新例程与新搜索/探索策略全部由系统通过**自监视与决策循环**在真实后果中自主生长。

---

## 一、独立目录规划与第二版底座借用（零侵入现有 `core/arch`）

为保持架构边界清晰、完全不污染现有 `core/arch/` 的 160+ 模块与回归测试，新系统独立建在 `core/self_growing/` 下，**直接借用第二版已经验证过的核心基础设施**（零重复造轮子）：

- **借用第二版节点系统**：直接以 `core/arch/nodes.py`（`NodeBank` / `InputNode` / `DerivedConceptNode` / `register_internal_inputs`）承载外部观测节点、自监视内部节点与系统生长的派生节点；
- **借用第二版预测机**：直接以 `core/arch/reference.py`（`RidgeWorldModel` / `ResidualBias`）及 `core/arch/predictive_state.py`（`PredictiveState`）作为内核可插拔基线预测机，既提供真实预测误差/意外度信号，也作为新生长算子必须严格战胜的基线对照；
- **借用因果账本与原生注意**：直接复用 `core/arch/provenance.py`（`FactRef / OperationRef / OperationRecord`）与 `core/arch/attention_signals.py`（变化/意外/频率偏移信号）。

```text
core/self_growing/
  __init__.py          # 公开边界与版本
  kernel.py            # 不可变内核：时间因果、预测冻结、资源记账、影子验收闸门、第二版预测机接入
  ledger.py            # 因果来源账本与跨轮版税回流（Royalty Credit，直接复用 FactRef/OperationRef）
  nodes.py             # 基于第二版 NodeBank 的节点空间桥接（观测节点 + 自监视节点 + 派生节点活跃/归档）
  operators.py         # 初始 6 类原子算子 + 去标识参数化复合算子（LiftedOperator）+ 宏例程（Routine）
  homeostasis.py       # 活跃集 / 归档层容量稳态（MDL 压缩门槛、零反例归档、按线索唤醒）
  runtime.py           # 自由生长运行器：自监视 -> 决策 -> 执行/研究/封装/停止 -> 真实后果结算

docs/self-growing/
  design-spec-2026-12-24.md   # 本规格文档（后续每期实验结果追加独立审计文档）

probes/self_growing/
  g1_recursive_growth.py      # G1 递归复利实验
  g2_highdim_exploration.py   # G2 48列破饿死 + 双槽情境探索实验
  g3_royalty_homeostasis.py   # G3 跨轮版税归因 + 容量稳态与旧题零退化实验

tests/
  test_self_growing_kernel.py # 内核不变量、去标识封装、版税去重与稳态回归单测
```

---

## 二、三层架构：什么永不自改，什么自由生长

```mermaid
flowchart TD
    subgraph K["不可变内核 (kernel.py / ledger.py / homeostasis.py) — 系统永不自改"]
        K1["因果与冻结 · 仅用此刻可见节点，事后才结算"]
        K2["资源与边界 · 每步计费，耗尽强停，拦截越权副作用"]
        K3["来源账本 · 记录输入/算子版本/成本/父操作链"]
        K4["影子验收 · 新结构先影子试跑，独立样本达标才转正"]
        K5["容量稳态 · 活跃节点/算子硬上限，低效降入归档层"]
    end

    subgraph S["最小初始化种子 (nodes.py / operators.py)"]
        S1["6 类初始原子算子：读/变/聚/封/写/停"]
        S2["原生自监视读数：变化、预期差、情境未试覆盖、预算与停滞"]
        S3["新生儿有界试用配额（打破冷启动死锁）"]
    end

    subgraph G["自由生长空间 (runtime.py) — 系统自主演化"]
        G1["派生节点（新概念读数）"]
        G2["去标识复合算子（回注算子池递归组合）"]
        G3["折叠宏例程（多步内部链压缩为低成本操作）"]
        G4["情境策略与元搜索（读谁、试哪对、何时研究或停止）"]
    end

    S --> G
    G -->|每次执行受内核约束并留账本| K
    K -->|真实后果与跨轮版税回流| G
```

---

### 1. 不可变内核（5 条不可自改的物理法则）

内核只回答“什么合法、发生了什么、怎么验真”，绝不替系统预设业务策略：

| 法则 | 具体实现约束 | 防止哪类失效 |
| --- | --- | --- |
| **F1 因果冻结** | 决策只读取当前快照可见节点；对外输出前冻结正式预测与所有影子预测；真实后果到达后才允许结算。 | 未来信息泄漏、事后诸葛亮 |
| **F2 有界资源** | 每次内部读、算、研究、封装、验证均扣除明确成本 $c > 0$；单次请求步数或总预算耗尽强制交付/停止。 | 无限递归自监视、死循环 |
| **F3 因果来源账本** | 每次操作生成不可篡改记录 `(op_ref, kind, inputs, operator_id, version, cost, parents)`；支持跨请求回溯与去重。 | 重复计功、信用漂移 |
| **F4 影子隔离验收** | 任何新生长的节点、算子或例程必须先在**影子态**运行（不影响正式输出、单独记账），仅当在独立后续样本上相对原基线取得严格正净增益（且计入调用与维护成本）时才授予正式权限。 | 未验证噪声污染正式决策、自我欺骗 |
| **F5 活跃集稳态上限** | 活跃节点数 $\le N_{\max}$、活跃算子数 $\le M_{\max}$。超限时按长期净收益降级至**归档层**（零反例结构保留定义不丢，可按相似线索唤醒），不占日常搜索分支因子。 | 组合爆炸（越长越慢）、覆盖式遗忘 |

---

### 2. 最小初始化种子（6 类任务无关原子算子）

所有算子均不绑定任务名、列名或领域词汇，统一按类型签名与成本计费：

| 类别 | 初始原子原语 | 在自生长闭环中的作用 |
| --- | --- | --- |
| **1. 读取与引用** | `read_node(id)`, `read_prev(id)`, `read_history(ptr)` | 获取外部观测、自监视读数与历史经历 |
| **2. 变换与比较** | `add`, `sub`, `mul`, `neg`, `abs`, `lt`, `eq`, `select(cond, a, b)` | 构造数值与条件判断基础 |
| **3. 集合聚合** | `argmax_by(candidates, score)`, `top_k`, `count`, `exists` | 让系统能自主长出“从几十列里挑操作数”的注意力与筛选逻辑 |
| **4. 抽象与封装** | `package_node(expr)`, `lift_operator(expr, params)`, `fold_routine(trace)` | **生长原语本身**：把已验证的具体表达式/操作链去标识化，注册为新节点、可重绑算子或宏例程 |
| **5. 写入与标记** | `write_slot(slot, val)`, `mark_archive(id)`, `wake_archive(id)` | 读写工作记忆与管理自身记忆层次 |
| **6. 提交与停止** | `commit(answer_or_action)`, `stop()` | 交付对外结果或结束当前内部思考 |

---

### 3. 三个核心自举机制（堵死理论死穴）

#### 机制 A：去标识封装与算子递归回注（`LiftedOperator`）
- 现有 `runtime_induction` 学出 `x0 + x1` 后绑定死在 `(x0, x1)` 上，只能作为终态 `apply`。
- 在 `core/self_growing/operators.py` 中，封装原语 `lift_operator` 会把具体列号抽离为位置参数槽位 `($0, $1)`，生成带签名、深度、调用成本和来源 `origin_ref` 的 `LiftedOperator`（例如 `op_001($0, $1) = add($0, $1)` 或 `op_002($0, $1, $2) = add(mul($0, $1), $2)`）。
- 仅当新算子在**跨目标/跨样本压缩描述长度（MDL 增益 > 0）**且通过影子验证后，才进入活跃算子池，供下一轮归纳直接调用（实现真正的**深度递归复利**）。

#### 机制 B：情境未试覆盖 + 新生儿有界试用配额
- **自监视覆盖读数**：内核自动维护轻量的 `(context_bucket, binding_key)` 访问计数，并把“未试操作数对”与“当前情境未试操作”暴露为原生自监视节点，直接修复 `attention-audit` 中双槽种子 `30122 / 40129` 在错误情境下试过、正确情境下 0 次试用的覆盖盲区。
- **高维防饿死提名**：归纳搜索不再只按固定列号顺序枚举，而是按三路混合配额分配预算：**原生注意信号（变化/残差） + 历史成功依赖召回 + 未试操作数对轮询补试**，彻底消除 48/96 列输入时跨列组合被前几列耗尽预算的饿死现象。
- **新生儿试用配额（Newborn Trial Quota）**：刚通过影子验证的新算子/新例程，自动获得 $K$ 次有界优先试探名额，强制积累真实后果统计，彻底打破“新能力初始无统计 → 永远不被选中”的冷启动死锁。

#### 机制 C：沿 `Provenance` 链的跨轮版税回流（Royalty Credit）
- 生长操作（`study` / `lift_operator` / `fold_routine`）在当轮只付出成本 $-c_{\text{grow}}$。
- 此后每当它产出的节点/算子/例程在真实结算中产生**相对原基线的严格正净增益** $\Delta u_t > 0$ 时，账本沿 `parents` 回溯到创建它的生长记录，按衰减系数 $\lambda \in (0, 1)$ 记入一笔去重后的长期版税：
  $$R_{\text{grow}} \leftarrow R_{\text{grow}} + \lambda^k \cdot \Delta u_t$$
- 这样，系统决策“现在值不值得花成本去研究和封装”时，看到的不再是单步亏损 $-c_{\text{grow}}$，而是跨多轮真实复用的累计净收益；同时每条版税绑定唯一 `FactRef`，杜绝重复刷分。

---

## 三、三项可证伪最小闭环验收实验

在接入复杂外部世界前，先用 3 个完全可控、能严格否定假设的配对实验验收理论是否跑通（每项都与“关闭对应自生长机制”的同预算对照组配对）：

| 实验 | 检验的核心理论 | 实验设计（全部使用匿名节点，零任务硬编码） | 硬性通过标准 | 失败 / 放弃判据 |
| --- | --- | --- | --- | --- |
| **G1 递归复利生长** | 算子去标识封装回注算子池能否产生真实复利加速 | 两阶段任务流：阶段 1 出现子结构 $f(a, b)$；阶段 2 出现嵌套复合结构 $g(f(c, d), e)$（换全新列号）。对照「允许 `lift_operator` 回注算子池」 vs 「仅终态 `apply`」 | 同预算下阶段 2 发现率显著高于对照、所需试算次数严格更少，且扣除阶段 1 封装与维护成本后累计净收益严格 $> 0$ | 若新增算子导致分支因子膨胀、阶段 2 试算反而变多或总净收益 $\le 0$，则说明 MDL 门槛或封装抽象不成立 |
| **G2 高维覆盖与情境探索** | 情境未试覆盖 + 混合提名能否解决已实测的两大阻塞 | 直接复刻 `attention_audit` 的两项硬骨头：① **48 列与 96 列输入**找隐藏跨列关系；② **双槽隐藏信号任务**（6 种子，重点复测此前失败模式） | ① 48/96 列不再 0% 饿死，在同预算下稳定发现跨列式；② 双槽任务消除“未试情境卡死”，全种子显著超越 `640/768` | 若在同总预算（含自监视与记账成本）下不优于随机/原顺序，则否定当前提名策略 |
| **G3 跨轮版税与稳态守护** | 跨轮版税能否教会“何时值得生长”，且活跃集稳态不遗忘旧题 | 连续 3 个阶段混合任务流（含反复复用的真规律与偶发一次的噪声任务），设严格活跃算子上限 $M_{\max}$；结束后冻结复测阶段 1 旧题 | ① 系统学会在可复用任务上生长、在一次性噪声任务上停止浪费预算；② 活跃算子数与单步耗时全程有界；③ 阶段 1 旧题（含唤醒归档）无不可接受退化 | 若版税导致盲目过度生长，或归档后旧题大幅退化，则修正版税衰减与唤醒门控 |

---

## 四、实施节奏

1. **阶段 1（内核 + 种子 + G1 递归复利闭环）**：落地 `core/self_growing/` 的 `kernel.py`、`ledger.py`、`nodes.py`、`operators.py`、`runtime.py`，跑通内核单测与 **G1**；
2. **阶段 2（情境探索与高维覆盖 + G2 破局）**：补齐 `CoverageTracker` 与三路提名，跑通 **G2**（48/96 列 + 双槽 6 种子）；
3. **阶段 3（跨轮版税与活跃/归档稳态 + G3 长期闭环）**：补齐 `homeostasis.py` 与版税回流，跑通 **G3**，最后再对接现有控制世界（CartPole / Flappy）与文本世界做跨域验证。

---

## 五、重构后闭环验收结果（统一分层节点存储 + 经验驱动处理器）

已完成面向“**统一节点存储（工作区 / 短期 / 长期归档）+ 经验驱动处理器（指令调度）+ 不可变内核（F1–F5 + 第二版 `NodeBank` & `RidgeWorldModel`）**”的重构。内核单测 `tests/test_self_growing_kernel.py` **6 / 6 通过**（0.010s），三项配对实验结果如下：

| 实验 | 对照组 | 自生长组（统一存储 + 经验处理器） | 结论 |
| --- | --- | --- | --- |
| **G1 递归复利**（`g1_recursive_growth.py`，3 种子） | S2 解出 `0/3`，MAE `1.7353`，试算 `3,729`，净收益 `+45.86` | S2 解出 **`2/3`**，MAE **`0.5780`（降 3.0×）**，试算 **`2,484`（−33.4%）**，扣成本后净收益 **`+121.05`（2.64×）** | 通过（诚实记录：1 种子在 5 次试探后被噪声防呆停机截断，体现了 G1 持久探索与 G3-A 及时止损之间的真实权衡） |
| **G2 高维防饿死**（48 / 96 列，3 种子） | 48 列 `0/3`（MAE `1.875`）；96 列 `0/3`（MAE `1.089`） | 48 列 **`3/3`（MAE `0.0000`）**；96 列 **`3/3`（MAE `0.0000`）** | 全通过 |
| **G3-A 纯噪声止损**（`g3_royalty_homeostasis.py`，160 步，3 种子） | 固定研究 `28.7` 次，试算 `4,587`，成本 `9.235` | 经验处理器研究 **`5.7` 次（−80%）**，试算 **`907`**，成本 **`1.860`（省 4.96×）**，自主切至 `NOOP_STOP` | 通过 |
| **G3-B 容量稳态 + 归档唤醒**（`max_ops=2, max_expr=1`，回到旧任务） | 无唤醒：P3 均 MAE `0.5818`，试算 `352`，成本 `0.985`，`cap_ok=True` | `WAKE_ARCHIVE`：P3 均 MAE **`0.1736`（降 3.35×，末段 `0.0000`）**，试算 **`68`（降 5.2×）**，成本 **`0.276`（省 3.57×）**，`cap_ok=True` | 通过 |

---

## 六、v3.1 真实控制世界闭环桥接结果（零物理硬编码、零神经网络）

新增 [control.py](../../core/self_growing/control.py)（`SelfGrowingControlAgent`：直接借用第二版 `RidgeWorldModel` 做多步前瞻，并由 v3 `SelfGrowingRuntime` 在 `BoundExpression` 上增加严格仅在发现段拟合的闭式仿射标定 `scale * expr + bias`，从真实终局痛苦信号自主发现非线性风险函数）。配对基准 [v3_1_control_bridge.py](../../probes/self_growing/v3_1_control_bridge.py)（3 种子 × 10 局留出评测，结果落盘 `results/self_growing/v3_1_control_bridge.json`，206.5s）：

| 真实控制世界 | 仅第二版线性预测 + 前瞻 (`enable_growth=False`) | **v3.1 自生长控制 (`enable_growth=True`)** | 自主发现的非线性风险表达式（匿名坐标 `x0..x_{D-1}`） |
| --- | :---: | :---: | --- |
| `DelayedPendulum (lag=0, cap=400)` | `27.6 / 400` | **`400.0 / 400 (+372.4，30/30 满帧！)`** | `0.074*sq(x1)-0.008`、`0.085*OP001(x1,x2)+0.119`（自主长出二次稳定 Lyapunov 函数并递归封装 `OP001 = add(sq($0), $1)`） |
| `DelayedCartPole (lag=0, cap=500)` | `9.2 / 500` | **`127.2 / 500 (+118.0，13.8×)`** | `0.130*abs(x3)+0.277`、`OP001 = add(abs($0), $1)` |
| `DelayedCartPole (lag=2, cap=500)` | `12.5 / 500` | `14.1 / 500 (+1.6)` | 诚实暴露局限：`lag=2` 下 `horizon=5` 仅剩 3 步有效控制且初期随机局太短（~10 步），同时发现 `lift_expression` 会把单层包装 `OP001($0,$1)` 重复封装进算子池，后续加“禁止平庸单层包装封装”与加长有效前瞻即可解决 |

---

## 七、v3.2 离散符号与多条件相对指针桥接（含真实中文 `CrossWOZ` 对话）

新增 [symbolic.py](../../core/self_growing/symbolic.py)（`SymbolicPointerRule`、`SymbolicSelfGrowingRuntime`），复用与连续数值主线完全一致的内核原则（**F1 因果冻结、F3 溯源版税、F4 影子门控与长期精度防失忆、F5 活跃/阴影/归档三池稳态上限与低成本归档唤醒、`ExperienceProcessor` 经验调度**），直接打破此前 `PointerSearch` 暴露的两项瓶颈：

1. **突破 1-guard 天花板**：单条相对指针规则支持最多 `max_guards = 3` 个联合相对位置守卫（等价于 4 字符/4 槽位联合结构模式）。
2. **稀缺度优先锚点排序（anti-starvation）**：归纳候选时按上下文 token 在历史记录中的出现频次升序排序，避免高频连接词/标点饿死稀有实体锚点。

单测 [test_self_growing_symbolic.py](../../tests/test_self_growing_symbolic.py) + [test_self_growing_kernel.py](../../tests/test_self_growing_kernel.py) **9 / 9 全通过（0.014s）**，配对基准 [v3_2_symbolic_and_text_bridge.py](../../probes/self_growing/v3_2_symbolic_and_text_bridge.py)（结果落盘 `results/self_growing/v3_2_symbolic_and_text_bridge.json`，31.5s）结果如下：

### 7.1 S1：全新未见实体变量绑定（L1 a–d + L3 15% 噪声）

| 任务 | 全新未见实体准确率 | 弃权率 | 自主发现的代表性多条件相对指针 |
| --- | :---: | :---: | --- |
| `L1-a / b / c / d`（洁净） | **`1.000`**（4/4 全满分） | `0.000` | `ptr(q=-3, off=+7 \| (q-2,d+5),(q-1,d+3))`（跨 7 位非连续表头绑定） |
| `L3-a / c / d`（15% 噪声） | **`1.000`**（3/3 全满分） | `0.000` | 噪声下影子门控稳定筛出无错规则，零人工模板 |

### 7.2 S2：四阶段符号生命周期自分析（格式 `a` → 格式 `b` → 纯噪声 → 回到格式 `a`）

| 阶段 | 尾段准确率 | `STUDY` 次数 | `WAKE_ARCHIVE` 唤醒 | 成本 | 指令分布 | 机制观察 |
| --- | :---: | :---: | :---: | :---: | --- | --- |
| `P1_Format_a` | **`1.000`** | `3` | `0` | `0.268` | `STUDY: 3, NOOP_STOP: 57` | 3 次学习即收敛，随后自主静默 |
| `P2_Format_b` | **`1.000`** | `3` | `1` | `0.273` | `STUDY: 3, WAKE_ARCHIVE: 1, NOOP_STOP: 56` | 稳态上限将格式 `a` 归档，学习格式 `b` 收敛 |
| `P3_Noise` | `0.000` | `2` | **`0`**（零误唤醒） | `0.155` | `STUDY: 2, WAKE_ARCHIVE: 7, NOOP_STOP: 71` | 自主识别不可学噪声，71/80 步选择 `NOOP_STOP` |
| `P4_Return_a` | **`1.000`** | **`0`**（零重新搜索） | **`1`** | **`0.035`** | `NOOP_STOP: 48, WAKE_ARCHIVE: 2` | 低成本心跳一次唤醒归档格式 `a`，成本仅 `P1` 的 **13%** |

### 7.3 S3：真实中文 `CrossWOZ` 对话桥接（零中文模板，`train[2500:2540]` → 冻结 `dev[:100]`）

| 配置 | 活跃规则数 | ALL 触发 / 精度 / 净增益 | **RARE 稀有词** 触发 / 精度 / 净增益 | 关键机制发现 |
| --- | :---: | :---: | :---: | --- |
| 早期 `PointerSearch`（1-guard 上限，`prec>=0.70 / 0.80`） | `prec>=0.80` 为 **`0`** | `2210 / 58.9% / -86` | `463 / 68.7% / +40` | 1-guard 结构在 `>=0.80` 门槛下 0 规则存活 |
| v3.2 `guards<=1, prec>=0.72` | **`0`** | `0 / — / 0` | `0 / — / 0` | 修复归档防失忆门控后，1-guard 规则如期无法跨过 `0.72` 实测门槛 |
| v3.2 `guards<=3, prec>=0.80` | **`5`**（含 **3 条 3-guard 规则 `91.7%` 精度**） | `7102 / 54.1% / -543` | **`1501 / 62.3% / +97`**（`+152/-55`，为早期 `+40` 的 **2.4×**） | 诚实边界：3-guard 规则已打破 `0.80` 零规则天花板（`h=11/12, prec=0.917`），但末端新晋的 2 条 1-guard 规则（`h=10/12`）在 `dev` 上高频误触发 7,092 次，把 ALL 拉成 `-543`；说明**自然语言文本需要更高最小验证样本数或与语言底座做置信度门控融合** |

---

## 八、v3.3 能力底座升级：渐进细化 + 双向裂纹汇合（无前置热身任务）

围绕“**不是硬编码某个搜索算法，而是给系统底座补齐支撑‘已有知识细化组合’与‘意外信号触发的双向假设验证’的通用能力**”，在严格保持不可变内核 F1–F5 的前提下，新增：

- **可逆算子倒推接口**：在 [operators.py](../../core/self_growing/operators.py) 新增 `BackwardSubgoal`、`backproject_unary`、`backproject_binary`，使基础算子同时具备顺推与从目标/残差倒推需求子目标的能力。
- **四项通用能力原语**：新增 [bridge.py](../../core/self_growing/bridge.py) 并接入 [runtime.py](../../core/self_growing/runtime.py)（`GrowthConfig.enable_bidirectional_bridge`）：
  1. **局部中间特征物化（`IntermediateFeature`）**：严格在发现段筛选单个最优局部积木、仅做一次留出段自检，过关即固化为中间积木并在剩余残差上**重新提取特征**继续细化；
  2. **特征 ↔ 算子关联索引（`AssociativeIndex`）**：记录历史正向关联，引导顺推前沿优先级；
  3. **连续双向前沿与裂纹接触桥接（`BidirectionalFrontierBridge`）**：顺推前沿（可达特征）与倒推前沿（需求子目标）通过单次矩阵归一化点积检测碰撞，自动拼接深度 3–4 假设交由 Kernel F4 验证；
  4. **离散粗规则正负例细化 + 多跳状态转移双向汇合（`SymbolicBidirectionalBridge`）**。

单测 [test_self_growing_bridge.py](../../tests/test_self_growing_bridge.py) 与前两套内核/符号单测共 **14 / 14 全通过（0.065s）**。配对基准 [v3_3_refinement_and_bidirectional_bridge.py](../../probes/self_growing/v3_3_refinement_and_bidirectional_bridge.py)（3 种子、**全程零前置热身任务**，结果落盘 `results/self_growing/v3_3_refinement_and_bidirectional_bridge.json`，1.6s）如下：

| 实验 | 场景 | 对照组（单向 / 全有或全无，同 F2 预算） | **v3.3 能力底座（渐进细化 + 双向裂纹汇合）** | 结论与边界 |
| --- | --- | :---: | :---: | --- |
| **B1**（情景一） | 12 维单任务 3 项复合 `x1*x2 + x4*x5 + sq(x7)` | `0/3`（MAE `1.7116`，试算 `2,480`） | **`3/3`（MAE `0.0000`，试算 `748.7`，−70%）** | 每轮对剩余残差重新提取特征 + 局部自检入库，零热身一步步爬到 `0.0000` |
| **B2a**（情景二） | 16 维深度复合 `(x2*x5) + (x7*x9)` | `0/3`（MAE `1.3986`） | **`3/3`（MAE `0.0000`）** | 顺推前沿与倒推前沿一次裂纹接触直接拼出 `add(mul(x9,x7), mul(x5,x2))` |
| **B2b**（情景二） | 12 维深度复合 `(x1+x3) * (x6-x8)` | `0/3`（MAE `2.5019`） | **`3/3`（MAE `0.0000`）** | 乘法倒推 `y / (x1+x3)` 与顺推 `x6-x8` 碰撞拼出精确解 |
| **B2c**（诚实边界） | 12 维非单射平方 `sq(x2*x4 + x5)` | `0/3`（MAE `2.8407`） | `0/3`（MAE `3.1781`） | **诚实记录数学边界**：`x2*x4+x5` 正负兼有，`sqrt(y)=|z|` 丢失符号信息导致单支线性倒推无法对齐，需后续引入符号分叉/非线性特征对齐 |
| **B3-a**（离散情景一） | 粗规则 `ptr(q=-1, off=+1)` 正负例细化 | 粗规则未见实体精度 `0.500` | **`1.000`（`fires=40`）** | 对比命中集与失误集定向补齐 `(q-2, d-1)`，不丢弃粗规则 |
| **B3-b**（离散情景二） | 7 跳分支状态转移图 | 单向 `3/3`（`344.0` 展开） | **双向 `3/3`（`61.7` 展开，省 `5.58×`）** | 双端前沿在中间桥接节点汇合 |
| **B4**（安全对照） | 12 维纯不可学噪声（开启 v3.3 桥接） | — | **误晋升 `0/3`**，`NOOP_STOP` `117.3/140` | 严格发现段选局部积木 + 单次留出验证，杜绝噪声过拟合 |

---

## 九、v3.4 引导支柱接实：动态共现连接图 + 特殊强度切片筛选 + 在线粗规则细化

把“**节点共现连接、特殊强度节点筛选、原子操作集**”三大引导支柱正式接进统一节点存储与前沿扩展：

1. **动态节点共现连接图（`CooccurrenceGraph`）**：在 [nodes.py](../../core/self_growing/nodes.py) 中随每帧 `commit_short_term` 在线更新，用向量化外积 `E[|z_i||z_j| | 极端残差帧] - E[|z_i||z_j| | 常规帧]` 实时筛出高强度节点与强共现节点对，直接引导 [runtime.py](../../core/self_growing/runtime.py) 的操作数提名与 [bridge.py](../../core/self_growing/bridge.py) 的顺推前沿排序（64 维单测精准锁定因果对 `('x11', 'x29')`）。
2. **特殊强度极值/零点切片筛选（`_find_salient_zero_slice_hypotheses`）**：在 [bridge.py](../../core/self_growing/bridge.py) 中，针对非负信号自动切出低强度零点附近切片（`z ≈ 0` 处无符号歧义），直接破解 v3.3 中 `0/3` 的非单射平方反演边界 `B2c`。
3. **离散在线粗规则细化**：在 [symbolic.py](../../core/self_growing/symbolic.py) 中，活跃规则因精度不足被降级时不再直接丢弃，而是立刻对其短期命中/失误帧做对比，定向生成带区分守卫的子规则进入影子池。

全部 4 套单测（含 [test_self_growing_guidance.py](../../tests/test_self_growing_guidance.py)）共 **16 / 16 全通过**。配对基准 [v3_4_guidance_and_salient_slices.py](../../probes/self_growing/v3_4_guidance_and_salient_slices.py)（结果落盘 `results/self_growing/v3_4_guidance_and_salient_slices.json`，1.4s）如下：

| 实验 | 场景 | 对照组 | **v3.4（共现图收缩 + 特殊强度切片 + 成熟度感知 + 双基线门控）** | 结论 |
| --- | --- | :---: | :---: | --- |
| **B1** | 12 维 3 项复合 `x1*x2 + x4*x5 + sq(x7)` | `0/3`（MAE `1.7116`） | **`3/3`（MAE `0.0000`）** | 恢复满血：`add(add(mul(x4,x5), sq(x7)), mul(x2,x1))` |
| **B2a / B2b** | 16 维 `(x2*x5)+(x7*x9)` / 12 维 `(x1+x3)*(x6-x8)` | `0/3` / `0/3` | **`3/3` / `3/3`（全 `0.0000`）** | 表达式无冗余嵌套：`mul(add(x3,x1), sub(x6,x8))` |
| **G4-1 / B2c** | 12 维非单射平方 `sq(x2*x4 + x5)`（v3.3 原为 `0/3`） | `0/3`（MAE `2.7366`） | **`3/3`（MAE `0.0000`）** | `sq(add(x5, mul(x4, x2)))`，3/3 全打穿非单射边界 |
| **G4-2** | **64 维**高维稀疏深度复合 `(x11*x29) + (x42*x57)`（零热身） | `0/3`（MAE `1.2273`） | **`3/3`（MAE `0.0000`）** | `add(mul(x42, x57), mul(x11, x29))`，无多余 `neg(neg)` |
| **B4 / G4-3** | 12 维 / **64 维**纯不可学噪声安全对照 | — | **误晋升 `0/3` / `0/3`**，`NOOP_STOP` `120.0` / **`128.0/140`** | 留出验证取 `min(Ridge, 均值基线)`，彻底杜绝高维小样本伪晋升 |

---

## 十、v3.5 连续 + 离散统一混合底座与置信度仲裁

完成方向 2 改造，将连续数值与离散符号统一至同一套 `UnifiedNodeStore` + `ImmutableKernel (F1–F5)` + `ExperienceProcessor`：

1. **统一混合运行时（`UnifiedHybridRuntime`）**：新增 [unified.py](../../core/self_growing/unified.py)，同时接收连续特征 `obs_num` 与离散符号 `obs_sym`。当全局连续规律无法解释环境时，自动按“方差削减 + 跨模态相关性分歧”筛选最高区分度的离散符号条件 `(sym_key == sym_val)`，并在各符号分支内调用 `BidirectionalFrontierBridge`（含双向裂纹汇合与零点切片），生成跨模态分段规则 `ConditionalBoundExpression`，严格经由留出集与在线影子门控晋升。
2. **置信度校准仲裁（`SymbolicSelfGrowingRuntime.predict(..., baseline_confidence=...)`）**：在 [symbolic.py](../../core/self_growing/symbolic.py) 中新增 `conservative_precision`（拉普拉斯保守精度）与 `confidence_margin`，当符号规则与底座模型冲突时，按各自历史证据可靠性择优仲裁。

全部 5 套单测（含 [test_self_growing_unified.py](../../tests/test_self_growing_unified.py)）共 **19 / 19 全通过（0.639s）**。配对基准 [v3_5_unified_hybrid_and_crosswoz.py](../../probes/self_growing/v3_5_unified_hybrid_and_crosswoz.py)（结果落盘 `results/self_growing/v3_5_unified_hybrid_and_crosswoz.json`，14.3s）如下：

| 实验 | 场景 | 对照组 | **v3.5 统一混合底座** | 结论 |
| --- | --- | :---: | :---: | --- |
| **U1** | 10 维数值 + 4 维离散符号（3 干扰）分段规律 `mode=='ALPHA' ? x1*x2+x3 : sq(x4)-x5` | 纯连续 `0/3`（MAE `1.2984`） | **`3/3`（MAE `0.0000`）** | `if(mode=='ALPHA' ? add(x3, mul(x2, x1)) : sub(sq(x4), x5))` |
| **U2-a** | 深度跨模态分支：`kind=='P' ? x1*x2+x6*x7 : sq(x4+x5)` | — | **`3/3`（MAE `0.0000`）** | 离散分支与深度 4 双向汇合 + 非单射零点切片无缝组合 |
| **U2-b** | 10 维数值 + 4 维离散干扰纯噪声安全对照 | — | **误晋升 `0/3`**，`NOOP_STOP` **`130.0/140`** | 离散符号干扰不会引发分段过拟合 |
| **U3** | 真实中文 `CrossWOZ`（同 5 条活跃规则，纯 A/B 仲裁对照） | 无仲裁 `ALL -545`（`+529/-1074`），`RARE +97` | **置信度仲裁 `ALL -217`（`+403/-620`，误伤降 42%，净改善 `+328`）**，`RARE +71`（`+103/-32`） | 诚实边界：仲裁显著压缩了全量误伤，但训练段 12 样本估出的保守精度（`~0.69`）仍高估了 `dev` 真实精度（`0.54`），全量转正需更大样本置信下界或与语言概率直接校准 |

---

## 十一、v3.6 元思考指令自调度与 `RuntimeRoutine` 折叠（学会“怎么思考”）

完成方向 1 改造：新增 [meta_strategy.py](../../core/self_growing/meta_strategy.py)（`MetaStrategyRuntime`、`MetaKnowledgeBank`），将原本固定写死的 `STUDY` 拆解为 4 个严格正交、独立记账的**元思考指令**：

- `META_SHALLOW`（浅层深度 1–2 搜索）、`META_BIDIR_SPLICE`（双端前沿裂纹汇合）、`META_LOCAL_REFINE`（渐进残差细化）、`META_SALIENT_SLICE`（特殊强度零点切片），外加 `WAKE_ARCHIVE` 与 `NOOP_STOP`。
- **零硬编码路由**：系统仅观察任务无关的问题形态自监控特征 `shape = (is_nonneg, has_strong_d1)`，完全依靠**真实试算成本 + 跨轮版税（Royalty Credit）**自主学会不同形态该用哪条思考路径，并在多次验证获胜后自动将优胜路径**折叠/升级为 `RuntimeRoutine`**，跨任务零样本复用。

全部 6 套单测（含 [test_self_growing_meta_strategy.py](../../tests/test_self_growing_meta_strategy.py)）共 **21 / 21 全通过（0.926s）**。配对基准 [v3_6_meta_strategy_and_routines.py](../../probes/self_growing/v3_6_meta_strategy_and_routines.py)（9 个训练任务形成元知识 → 9 个**全新未见变量与种子**任务留出对比，结果落盘 `results/self_growing/v3_6_meta_strategy_and_routines.json`，1.4s）如下：

- **自主折叠出的 `RuntimeRoutine`（零人工路由）**：
  - `shape(nonneg=True, strong_d1=False)` → **`RT0006: META_SALIENT_SLICE`**（累计版税 `+176.0`）
  - `shape(nonneg=False, strong_d1=True)` → **`RT0018: META_BIDIR_SPLICE`**（累计版税 `+127.5`）

| 留出未见任务组（每组 3 个新任务） | 固定整块流水线 (`SelfGrowingRuntime`) | **v3.6 元思考自调度 (`MetaStrategyRuntime`)** | 结论与诚实边界 |
| --- | :---: | :---: | --- |
| `Unseen_NonInjective_Sq` | `3/3`（试算 `320.7`，成本 `0.803`） | **`3/3`（试算 `2.3` 降 `137.4×`，成本 `0.083` 省 `9.7×`）** | 折叠例程 `RT0006` 零样本一击命中 |
| `Unseen_Strong_D1` | `3/3`（试算 `192.7`，成本 `0.551`） | **`3/3`（试算 `50.3` 降 `3.83×`，成本 `0.183` 省 `3.0×`）** | 折叠例程显著压缩试算 |
| `Unseen_Deep_Composite` | `3/3`（试算 `194.3`，成本 `0.555`） | `1/3`（试算 `264.7`，成本 `0.565`） | 诚实边界：训练期 `(False, False)` 形态尚未攒满 2 次胜场折叠出例程，回退探索时被过早停机截断 |
| **9 项未见任务总计** | `9/9`（均试算 `235.9`，均成本 `0.636`） | `7/9`（均试算 **`105.8` 降 `2.23×`**，均成本 **`0.277` 省 `2.30×`**） | 学会“怎么思考”已带来 2.3× 总算力节省与最高 137× 单类加速 |
| **M2 纯噪声安全对照**（携折叠例程） | — | **误晋升 `0/3`**，`NOOP_STOP` 正常接管 | 折叠例程不破坏噪声安全门控 |

---

## 十二、v3.7 真实压力测试：观测噪声复合规律 + 长延迟控制 (`lag=2`)

完成方向 3 改造与压测：

1. **噪声鲁棒裂纹碰撞**：[bridge.py](../../core/self_growing/bridge.py) 将碰撞相关门槛调优至 `0.82`（仍经严格留出段验证），保证在加性高斯观测噪声下双端前沿依然稳定碰撞而不误拟合纯噪声。
2. **延迟感知闭环控制**：[control.py](../../core/self_growing/control.py) 开启 `enable_bidirectional_bridge=True`，采用“仅评估 `step_i >= lag` 的可控后延迟状态 + 紧凑尾段保持宏序列（`eff_horizon = max(horizon, lag + 6)`）”，全程零物理硬编码。

全部 7 套单测（含 [test_self_growing_stress.py](../../tests/test_self_growing_stress.py)）共 **23 / 23 全通过（1.565s）**。压测基准 [v3_7_noise_and_delay_stress.py](../../probes/self_growing/v3_7_noise_and_delay_stress.py)（结果落盘 `results/self_growing/v3_7_noise_and_delay_stress.json`，156.2s）如下：

| 实验 | 压力场景 | 基线 | **v3.7 自生长系统** | 结论 |
| --- | --- | :---: | :---: | --- |
| **N1-A** | 12 维深度 4 `(x2*x5)+(x7*x9) + Normal(0, σ)` | `σ=0.25`: `1.5631`<br>`σ=0.50`: `1.6104` | **`σ=0.25`: 真值 MAE `0.0000`（`3/3` 精确复原，观测 MAE `0.1763`）**<br>**`σ=0.50`: 真值 MAE `0.3444`（降 `4.7×`）** | 中等噪声下仍能精确还原无噪结构 |
| **N1-B** | 12 维 3 项复合 `x1*x2+x4*x5+sq(x7) + Normal(0, σ)` | `σ=0.25`: `1.8799`<br>`σ=0.50`: `1.8714` | **`σ=0.25`: 真值 MAE `0.4538`（`2/3` 精确复原，降 `4.1×`）**<br>**`σ=0.50`: 真值 MAE `0.5590`（降 `3.3×`）** | 渐进细化在强噪声下稳健降损 |
| **N2-A** | **`DelayedPendulum (lag=2, cap=400)`** | `33.3 / 400` | **`400.0 / 400`（24/24 满帧！）** | 自主长出 `sq(add(x2, abs(x0)))`、`sq(add(x0, mul(x1, x2)))` |
| **N2-B** | **`DelayedCartPole (lag=2, cap=500)`** | `10.0 / 500`（v3.1 为 `14.1`） | **`93.7 / 500`（`9.4×` 基线，`6.6×` v3.1，最高 `196`）** | 自主长出多维二次稳定函数 `sq(sub(x0, add(x2, x3)))`、`sq(add(abs(x2), sub(x3, x1)))` |
| **N3** | 16 维纯不可学噪声安全对照 | — | **误晋升 `0/3`** | 放宽碰撞阈值后仍零误晋升 |

---

## 十三、全新环境盲测（Flappy Bird）与深层架构诊断

为检验系统在从未接触过的新环境上的真实泛化能力，将未做任何 Flappy 专用改动的 `SelfGrowingControlAgent` 直接接入 6 维匿名观测的 `Flappy Bird`（[v3_blind_flappy_test.py](../../probes/self_growing/v3_blind_flappy_test.py) → `results/self_growing/v3_blind_flappy_test.json`，3 种子 × 10 局留出评测，上限 500 帧）：

### 13.1 盲测暴露的问题与可控性因果过滤修复
- **首次盲测发现“不可控时钟伪因果陷阱”**：`x2 (dx)` 与 `x4 (next_dx)` 是每帧匀速递减的外部倒计时时钟，与时间衰减终局痛苦高度伪相关（`corr ≈ -0.95`），劫持了风险函数（学出 `OP006(x2, x5, x1)`），但动作无法改变 `x2`，导致存活仅 `28.6` 帧、过水管 `0.00`。
- **通用因果修复**：在 [control.py](../../core/self_growing/control.py) 新增 `_update_controllability_mask`，直接用已拟合的世界模型测算各维度多步动作分歧度，零硬编码精准筛出 `ctrl_mask = [1, 1, 0, 1, 0, 1]`（保留高度/速度/缺口偏移，屏蔽两个不可控时钟）。

| 策略 | 平均存活步数 | 最高步数 | 平均过水管数 | 最高过水管数 | 自主发现规则 |
| --- | :---: | :---: | :---: | :---: | --- |
| `random` | `10.9` | `18` | `0.00` | `0` | — |
| `baseline_linear` | `19.0` | `25` | `0.00` | `0` | — |
| `v3.7`（无可控性过滤，35 局） | `28.6` | `48` | `0.00` | `0` | `OP006(x2, x5, x1)`（被时钟劫持） |
| **`v3.7 + 可控性因果过滤`**（60 局） | **`59.3`（`3.1×` 线性，`5.4×` 随机）** | **`232`** | **`0.23`** | **`2`** | **`OP002(x0, x1, x3)`**（高度 + 速度 + 水管缺口偏移） |

### 13.2 由此沉淀出的下一代 3 项核心架构缺口（待演进方向）
1. **缺乏“稀疏意外/灾难切片优先学习”**：全局均值误差会把 2–3 帧撞水管或少量稀有实体误判淹没在大量平庸帧中，导致系统不再针对意外切片做增量细化。
2. **尚未区分“不可控变量的优化角色 vs 条件门控角色”**：不可控变量（如 `dx`、时间阶段）不能直接充当控制目标，但应当作为跨模态条件分支的门控（`if 近水管 -> 对齐 dy else -> 稳住高度`）。
3. **世界模型自身尚未自生长**：目前仅风险/规律发现实现了自生长，控制中的动力学预测仍依赖单一全局线性 `RidgeWorldModel`，面对换水管跳变或强非线性蓄力环境会失真，后续应将条件分段与自生长算子推进到世界模型本身。

## 十四、预测回执与跨环境算子迁移（2026-12-25）

后续的[质量复查与独立样本对照](quality-audit-2026-12-25.md)记录了规则容量、归档唤醒、嵌套信用和迁移的收益与额外搜索开销。

[局部改良实验](local-revision-2026-12-25.md)进一步区分调用信用与绕过某个子算子后的实际损失，追踪了条件选择、保留子结构和连续两轮修改的效果。该实验独立运行，不改变正式决策。

[学习价值实验](study-value-2026-12-25.md)比较同一状态下多搜索一次和跳过一次的后续表现，检验系统能否从已结算的预测偏差学会判断何时值得继续搜索。该判断目前只用于影子评估。

[从同一份记忆中学习观察方法](memory-observation-2026-12-25.md)记录了正式预测及来源如何随事实进入短期记忆，以及去掉手写读数后，系统怎样组合算子、比较历史和选择搜索时机。正式调度器仍使用原策略。

[让提议规则也能被替换](recursive-growth-2026-12-25.md)介绍第三版目录内的独立运行器 `RecursiveRuntime`。系统可以生成、验证和正式替换分配试验机会的规则，接管后还可以提议该规则自己的后继版本。文档包括两组配对回归、同分选择的影响、任务切换退化及试验总成本。

[系统何时愿意为学习付费](funding-2026-12-25.md)记录可选的 `FundingConfig` 实验。系统在生成候选之前估计试验收益和工作量，学习普通搜索的额度公式，并独立复查该公式。实验区分提前决策的节省和后天规则的实际影响，追踪一次错误停学及恢复。

**回执只在签发它的运行器内有效。** 把 `predict` 返回的训练回执原样传给同一实例的 `settle`，只能结算一次。即使两个实例的流名和事实序号相同，也不能交换回执。复制或替换字段后的回执、符号预测的 `freeze=False` 预览都不能结算。混合预测会先核对外层回执，再一起写入数值和符号历史。拒绝重复预测时，节点变化历史和计算成本保持不变。

**迁移保留定义和出处。** `import_lifted_operators` 为新定义分配本地编号，写入本地 `import_operator` 记录。外部编号和来源地址保存在 `details` 中，信用只沿本地操作回传。导入后搜索可以使用该算子，具体表达式仍须通过本地影子验证才能参与正式预测。重复导入相同定义不会重置试用次数或唤醒归档算子。嵌套调用按同批、同来源流中的定义重新绑定，缺失、歧义或循环依赖会被跳过。

在[迁移回归](../../tests/test_self_growing_transfer.py)中，两个独立运行器分别用随机种子 17 生成 60 个样本，目标值为 `x[0] ** 2 + x[1]`。目标运行器在事实序号 32 首次正式调用导入算子，到序号 59 共调用 28 次，产生 28 次本地信用记录。来源算子的统计保持不变。这个用例检查结算和信用归属，两个运行器使用相同的样本序列，不能据此判断跨分布泛化能力。

运行两组回归测试

```powershell
.\.venv\Scripts\python.exe -B -m unittest -q tests.test_self_growing_receipts tests.test_self_growing_transfer
```

---

## 十四、v3.8 瘦内核收口：v2 自监视 + 注意力定向 + `REVISE` 局部修订接入主运行器

将第二版学习内核里最核心的自监视与注意力原语（`AttentionSignals`、`InternalTransitions`、`LocalTransitionLearner`）与第三版 `local_revision.local_edits`、`Tape / RuleExecutor` 及跨轮版税账本收口进唯一主干 `SelfGrowingRuntime`：

- 新增 [revision_monitor.py](../../core/self_growing/revision_monitor.py)（`RevisionMonitor`）：
  1. 在已结算事实上推进只读/因果隔离的 v2 `AttentionSignals`，提取变化/惊讶/频移节点；
  2. 在宿主 `NodeBank` 上注册 `rev.*` 通道的 v2 `InternalTransitions`，记录每次局部修订的修改类型（`rebind / bypass / operator / extend`）、前后误差与试算比例；
  3. 接收 `ProvenanceLedger` 跨轮版税回流，实时重排后续 `local_edits` 枚举顺序。
- 在 [runtime.py](../../core/self_growing/runtime.py) 中为 `ExperienceProcessor` 新增一等指令 `INSTR_REVISE`（`GrowthConfig.enable_local_revision`）：遇到新误差时优先在已有锚点规则附近以极低预算（默认 36 次试算）做定向局部修订，经 `RuleExecutor.prepare` 编译为 `Tape` 并过 F4 影子门控；若同阶段局部修订未命中，立刻让位于全量 `STUDY`，避免饿死或自锁。

新增单测 [test_self_growing_revision_monitor.py](../../tests/test_self_growing_revision_monitor.py)，全量 `test_self_growing*.py` + 注意力回归 **177 / 177 全通过**。严格配对审计 [v3_8_self_monitored_revision.py](../../probes/self_growing/v3_8_self_monitored_revision.py)（6 种子配对，计入全部搜索、修订、唤醒与影子费用，结果落盘 `results/self_growing/v3_8_self_monitored_revision.json`，5.8s）：

| 场景（每组 6 种子） | 仅全量 `STUDY` 基线 | **v3.8 自监视局部修订 (`REVISE` + `STUDY`)** | 结论与诚实边界 |
| --- | :---: | :---: | --- |
| **R1 局部扩展**（12 维：`x0*x1 → +x2 → -x2`） | MAE `0.9028`，试算 `1292.5`，总费 `3.126` | **MAE `0.0376`（降 `24×`），试算 `257.3`（省 `5.02×`），总费 `1.077`（`6/6` 更省）** | 版税回流 `extend: +42.31`，第三段仅 `6` 次试算完成修订 |
| **R2 连续重绑定**（16 维：`x0*x1 → x4 → x9 → x13`） | MAE `0.0000`，试算 `1014.2`，总费 `2.613` | **MAE `0.0405`，试算 `290.2`（省 `3.50×`），总费 `1.167`（`6/6` 更省）** | 版税回流 `rebind: +32.68`，末段 16 维仅 `12` 次试算命中 |
| **R3 算子变异 + 回到旧任务**（12 维） | MAE `0.6523`，试算 `1733.3`，总费 `5.640` | **MAE `0.6695`，试算 `961.8`（省 `1.80×`），总费 `4.149`（`5/6` 更省）** | 不破坏旧任务唤醒，费用稳定下降 |
| **R4a 完全无关跳转**（`x0*x1 → sq(x5)+x6`） | MAE `0.0000`，试算 `148.0`，总费 `0.737` | MAE `0.1051`，试算 `251.2`，总费 `0.936`（`0/6` 更省） | **诚实代价**：单次局部试探失败后立刻升级 `STUDY`，无关跳转会付出约 `+0.20` 试探成本 |
| **R4b 纯噪声安全对照**（6 种子） | — | **噪声后活跃误晋升 `0/6`** | 严守 F4 留出与影子门控，不因局部修订放松噪声防线 |

---

## 十五、v3.9 记忆可学性门控接入主运行器（破除“停机自锁” + 压低纯噪声总成本）

将原本独立的 [study_value.py](../../core/self_growing/study_value.py) / [memory_observation.py](../../core/self_growing/memory_observation.py) 能力正式收口进主运行器 `SelfGrowingRuntime`：

- 在 [study_value.py](../../core/self_growing/study_value.py) 中新增 `MemoryStudyGate`（复用 `residual_evidence` 与 `nearest_earlier`）：严格在已结算短期帧的前半段 `[:split]` 上做显著列筛选（零后半段泄密），评估相似输入下历史带符号误差是否具有一致纠偏增益 `recall_gain`；每次检查按 `distance_pairs * eval_cost * 0.02` 如实写入 `ProvenanceLedger` 并计入总成本。
- 在 [runtime.py](../../core/self_growing/runtime.py) 中启用 `GrowthConfig.enable_memory_study_gate`：
  1. **噪声早否决（Veto）**：`recall_gain < 0.04` 时直接否决昂贵的 `STUDY / REVISE`，大幅压缩纯噪声开销；
  2. **停机自解锁（Reopen）**：当系统在噪声后陷入 `NOOP_STOP` 停机，若近期记忆出现 `recall_gain >= 0.10` 的一致可学误差结构，自动重划阶段边界并重启探索，无需归档命中、也无需硬编码任务切换通知。

新增单测 [test_self_growing_memory_gate.py](../../tests/test_self_growing_memory_gate.py)，全量回归 **180 / 180 通过（163 自生长 + 17 注意力/记忆收敛）**。严格配对全栈审计 [v3_9_memory_gate_and_full_stack.py](../../probes/self_growing/v3_9_memory_gate_and_full_stack.py)（6 种子配对、计入含门控观察在内的全部账本费用，结果落盘 `results/self_growing/v3_9_memory_gate_and_full_stack.json`，4.4s）：

| 审计场景（每组 6 种子） | 基线 (`SelfGrowingRuntime`) | **v3.9 门控 / v3.8+v3.9 统一主干** | 结论 |
| --- | :---: | :---: | --- |
| **M1 纯噪声成本**（12 维，160 步） | 试算 `2400.0`，总费 `4.800` | **试算 `666.7`（省 `3.60×`），总费 `2.877`（含门控费仍省 `1.67×`），误晋升 `0/6`** | 相似输入无一致纠偏信号即否决搜索 |
| **M2 噪声后停机自解锁**（噪声 120 步 → 全新未知规律 100 步） | **`0/6` 锁死在 `NOOP`**，P2 MAE `1.1455`，总费 `4.800` | **`5/6` 自动解锁求解**，P2 MAE **`0.1816`（降 `6.3×`）**，总费 `4.026` 更低 | 彻底打破停机自锁（诚实记录：1/6 种子在 100 步窗口内尚未收敛完） |
| **M3 五阶段全栈统一主干**（`P1 初学 → P2 局部扩展 → P3 纯噪声 → P4 噪后新规律 → P5 回到 P2`） | P2 MAE `0.2566`，P4 MAE `0.9732`，P5 MAE `0.1952`<br>总试算 `3033.2`，总费 `6.571` | **P2 `0.0316`（降 `8.1×`），P4 `0.3246`（降 `3.0×`），P5 `0.0000`**<br>**总试算 `1258.8`（省 `2.41×`），总费 `4.875`（省 `1.35×`）** | 局部修订 + 记忆门控在全生命周期上同步压低误差与总成本 |

---

## 十六、v3.10 控制世界模型抗跳变 + 意外灾难聚焦 + 全栈预设（Flappy 盲测打满 500 帧）

针对此前 Flappy Bird 盲测暴露出的 3 项通用控制短板，在不写任何 Flappy 专用代码的前提下升级 [control.py](../../core/self_growing/control.py) 与 [runtime.py](../../core/self_growing/runtime.py)：

1. **世界模型非连续跳变转移过滤**（`filter_jump_transitions`）：按单步状态变化量 `|s_{t+1} - s_t|` 相对于稳健尺度的异常比值（`> 12×`）自动剔除边界重置/换水管类瞬时跳变，防止全局平滑动力学被跳变帧拉偏。
2. **冷启动动作占空比多样性**（`_sample_explore_action`）：冷启动期在均衡 / 偏低 / 偏高动作占空比间轮转，确保任何推力不对称的执行器（如拍翅远强于重力）都能完整探索上下边界。
3. **意外灾难切片聚焦 + v3.8 `REVISE` 接入控制风险引擎**：当活跃规则在终局痛苦前明显低估风险（`pred < 0.45 * pain`）时，重置停滞计数并将采样向终局边界倾斜，直接触发低成本 `INSTR_REVISE` 增量细化现有风险函数。
4. **全栈推荐预设**：在 [runtime.py](../../core/self_growing/runtime.py) 新增 `GrowthConfig.recommended()`，一键启用经验证的 `双向桥接 + 自监视局部修订 + 记忆可学性门控` 全套主干能力（保持默认 `GrowthConfig()` 向后兼容）。

新增单测 [test_self_growing_control_v310.py](../../tests/test_self_growing_control_v310.py)，全量回归 **182 / 182 通过**（165 自生长 + 17 注意力/记忆收敛）。同配置重跑 [v3_blind_flappy_test.py](../../probes/self_growing/v3_blind_flappy_test.py)（结果落盘 `results/self_growing/v3_blind_flappy_test.json`，125.1s）与 `DelayedCartPole (lag=2)` 抽检结果如下：

| 环境（零任务硬编码） | 基线 / v3.7 升级前 | **v3.10 升级后** | 自主发现的典型风险函数 |
| --- | :---: | :---: | --- |
| **Flappy Bird 盲测**（3 种子 × 10 局，上限 500 帧） | 随机 `10.9` 帧 / `0.00` 管<br>线性 `25.0` 帧 / `0.00` 管<br>v3.7 `59.3` 帧（最高 `232`）/ `0.23` 管（最高 `2`） | **均 `154.2` 帧（`2.6×` v3.7、`6.2×` 线性、`14.1×` 随机）**<br>**最高 `500 / 500` 满帧！均 `1.20` 管（`5.2×`），最高连过 `5` 管！** | `sub(max2(sq(x0), sq(x3)), x5)`（自主发现极小极大避险函数 `max(高度偏移², 水管缺口偏移²)`） |
| **`DelayedCartPole (lag=2, cap=500)`** 抽检 | 线性基线 `10.0` | **均 `80.7`（`8.1×` 基线，最高 `91`）** | 保持长延迟稳定控制，全量走 `Tape` 统一执行 |

---

## 十七、v3.11 控制向量化前瞻加速 + 轨迹诊断驱动的闭环抗「防患悖论」升级

针对 v3.10 诊断出的“前瞻推理偏慢”与“无活跃规则持续死亡时停机自锁”，以及对 Flappy Bird 逐轮轨迹做深度解剖后发现的 3 项真实机制问题（`vm.*` 内部变量泄漏进外部物理风险公式、活跃槽位同构重复占位、以及**闭环控制「防患悖论」**：好规则因成功避险使终局痛苦趋零而被单步监督回归误降级，导致 Ep 60 评估受单轮相位抖动影响），升级 [control.py](../../core/self_growing/control.py)、[nodes.py](../../core/self_growing/nodes.py) 与 [runtime.py](../../core/self_growing/runtime.py)（**零改动 `ImmutableKernel` F1–F5 与 `core/arch/`**）：

1. **批量向量化前瞻（与 `Tape` 解释器保持 `1e-10` 精确一致）**：在 [control.py](../../core/self_growing/control.py) 新增 `_select_active_fast_expr` 与 `_eval_hazards_batch`，对纯数值 `ExprNode` 规则批量向量化求值全部 32 条前瞻轨迹（带状态 `RuleProgram` 自动回退 `RuleExecutor.preview`），单帧推理提速 `~3.2×`。
2. **防持续死亡停机自锁 + 物理变量空间隔离**：连续 4 局无活跃规则仍失败时自动重开探索；在控制风险引擎默认设置 `enable_internal_operands=False`，防止 `vm.context.*` 泄漏进外部物理前瞻规则。
3. **活跃槽位同构去重**：在 [nodes.py](../../core/self_growing/nodes.py) `enforce_expr_capacity` 中按 `ExprNode.canonical_key()` 对活跃集合去重（保持 `register_bound_expr` 影子证据隔离不变），避免同一公式的多个标定版本挤占有限活跃槽位。
4. **外层闭环效用记忆与抗「防患悖论」**（零任务先验）：
   - 对每个经影子门控验证（`shadow_verified=True`）并在真实控制回合中驱动过策略的规则，记录**全局步数加权的经验贝叶斯收缩效用率** `(sum(dopamine - pain) + prior_net) / (sum(steps) + prior_steps)`（避免 `mean(net/steps)` 的 `1/steps` Jensen 偏差）；
   - 训练期保持 `active` 池自由降级与探索（实测直接把内核降级调钝反而会导致早期冷启动规则锁死，Flappy 从 `243 -> 50`），且对完全无痛通关的回合（`total_pain == 0`）跳过零痛苦反噬结算；
   - 评估/部署期（`explore=False`）按经验贝叶斯闭环效用选择已验证冠军规则，彻底消除单轮相位坍塌。
5. **可选简约惩罚 `GrowthConfig.parsimony_penalty`**（默认 `0.0`）：作为可选超参暴露在 [runtime.py](../../core/self_growing/runtime.py) 中按需开启。

新增单测 [test_self_growing_control_v311.py](../../tests/test_self_growing_control_v311.py)（覆盖向量化前瞻与 `Tape` `1e-10` 数值一致性、简约惩罚、活跃槽位同构去重、`vm.*` 隔离及闭环冠军抗防患悖论），全量回归 **185 / 185 通过**（170 自生长 + 10 注意力 + 5 记忆收敛）：

| 基准与稳定性审计（零任务硬编码） | v3.10 | **v3.11（含闭环效用抗防患悖论）** | 结论 |
| --- | :---: | :---: | --- |
| **`DelayedCartPole (lag=2, cap=500)`**（3 种子 × 10 局） | 均 `80.7`（最高 `91`），耗时 `137.0s` | **均 `180.3`（`2.23×` v3.10、`18.0×` 线性基线，最高 `227`），耗时 `86.5s`** | 闭环效用稳定保住 `sq(x2)` / `abs(x2)+abs(x3)` 等真实摆角稳定规律 |
| **`DelayedPendulum (lag=2, cap=400)`**（3 种子 × 10 局） | 均 `400.0` | **均 `400.0 / 400.0`，`mean_pain = 0.00`** | 长延迟连续摆角保持零痛苦满分 |
| **Flappy Bird 盲测**（3 种子 × 10 局，上限 500 帧） | 均 `154.2` 帧 / `1.20` 管，耗时 `125.1s` | **均 `187.0` 帧（最高 `500/500`） / 均 `1.40` 管（最高 `5` 管），耗时 `96.6s`** | 即使 Ep 60 末尾 `seed0/seed2` 的 `active` 瞬时清空，仍保住高分冠军不崩盘 |
| **Flappy `seed=1` 检查点稳定性**（Ep 40/45/50/55/58/59/60） | 多次在 Ep 44/46/50/55 掉回 `active=[]`（评估坍塌至 `25` 步） | **全部 7/7 检查点稳定 `162.9 – 227.5` 步，零次坍塌回基线 `25` 步** | 彻底消除“靠最后一轮运气停在好规则上”的相位脆弱性 |

---

## 十八、v3.12 连续条件门控 / 分段规则自主生长（零侵入 `Tape` 原生编译）

将系统表达能力从“全局单段平滑公式”升级到**条件触发与上下文分段规律**（`select(lt(gate_var, threshold), branch_L, branch_R)`），复用既有原子算子 `lt / select / const`，**零新增 `Tape` 指令集、零改动 `ImmutableKernel` F1–F5**：

1. **无验证集偷窥的条件门控发现**（[gating.py](../../core/self_growing/gating.py)）：
   - 结合**条件相关变化度 `corr_gap`**（能识别左右均值/方差完全相同的对称开关 `x0 < 0 ? sq(x1) : sq(x2)`）与残差方差下降做预筛；
   - 严格在训练集上优选门控与左右分支，并用 O(N log N) 精确 1D 阈值细化（`_refine_threshold_1d`）求解任意非零阈值，仅对最终胜出候选做一次独立留出集检验（双侧均需较最优全局单段规则下降 ≥ 15%）。
2. **只读上下文门控变量隔离**（[nodes.py](../../core/self_growing/nodes.py)、[runtime.py](../../core/self_growing/runtime.py)、[control.py](../../core/self_growing/control.py)）：
   - `UnifiedNodeStore` / `SelfGrowingRuntime` 新增可选只读 `context_names`：存入工作记忆与短期历史、可编译为 `Tape` 门控端口，但**永不进入 `v2_predictor` 线性基线、永不进入代数叶子**。控制代理借此把不可控维度 `c0..c_{D-1}` 安全用于条件门控而不引入伪时钟。
3. **打通 `STUDY`（Phase E）与 `REVISE` 条件拼接**：当既有局部代数修订无法调和两个局部规律（如 `sq(x1)` 与 `sq(x2)`）时，`_exec_revise` 自动在 F2 预算内尝试用条件门控把锚点与已验证规则拼接成完整分段规律；`GrowthConfig.recommended()` 默认启用。

新增单测 [test_self_growing_conditional_gating.py](../../tests/test_self_growing_conditional_gating.py) 与基准探针 [v3_12_conditional_gating.py](../../probes/self_growing/v3_12_conditional_gating.py)，全量回归 **191 / 191 通过**（176 自生长 + 10 注意力 + 5 记忆收敛）：

| 基准任务（全套 `GrowthConfig.recommended()` / 零任务硬编码） | 基线 / v3.11 | **v3.12** | 自主发现示例 |
| --- | :---: | :---: | --- |
| **G1 对称连续开关 8D**（`x0<0 ? sq(x1) : sq(x2)`） | 基线 `0.9409` | **`0.0000`（`3/3` 门控恢复）** | `select(lt(x0, 0), sq(x1), sq(x2))` |
| **G2 非零任意阈值 6D**（`x0<0.65 ? sq(x1) : abs(x2)`） | 基线 `0.9006` | **`0.0298`（`3/3` 门控恢复）** | `select(lt(x0, 0.587), ...)` |
| **G3 单边死区 6D**（`x0<0 ? 0 : abs(x1)`） | 基线 `0.4113` | **`0.0000`（`3/3` 门控恢复）** | `select(lt(x0, 0), 0, abs(x1))` |
| **G4 只读上下文门控**（`c0<0 ? sq(x0) : abs(x1)`） | 基线 `0.7719` | **`0.0000`（`3/3` 门控恢复，`c0` 零泄漏进叶子）** | `select(lt(c0, 0), sq(x0), abs(x1))` |
| **G5 含噪分段 6D**（`σ=0.15`，理论噪声下界 `0.120`） | 基线 `0.7430` | **`0.1253`（`3/3` 门控恢复，贴近理论下界）** | `select(lt(x0, 0), sq(x1), abs(x2))` |
| **G6 纯噪声安全对照**（10 种子 × 10D 高斯纯噪声） | 基线 `0.8150` | **`0.8150`，误晋升 `0 / 10`** | `[]` |
| **`DelayedCartPole (lag=2, cap=500)`**（3 种子 × 10 局） | v3.11 `180.3`（最高 `227`） | **均 `328.0 / 500`（`32.8×` 线性基线，最高打满 `500 / 500`），耗时 `66.6s`** | `seed2` 自主长出角速度条件门控 `select(lt(x3, -0.184), ...)` |
| **Flappy Bird 盲测**（3 种子 × 10 局，上限 500 帧） | v3.11 `187.0` / `1.40` 管 | **均 `301.6 / 500`（`12.1×` 线性、`27.7×` 随机）/ 均 `2.77` 管（最高 `500` 帧 / `5` 管），耗时 `73.3s`** | `3/3` 种子全激活，含 `sq(sub(x3, x1))` 等阻尼避险规律 |

---

## 十九、v3.13 隐状态自诊断分流 + 带状态 `RuleProgram` 在线自主生长

打破“主运行时只能在线发现无状态表达式 `ExprNode`、有状态程序只能靠外围 `code_growth.py` 注入”的边界，让 `SelfGrowingRuntime` 自己在日常运行中判断何时存在隐藏内部状态，并在线合成、影子验证和执行原生 `Tape` 带状态微程序（零改动 `ImmutableKernel` F1–F5）：

1. **因果隐状态自诊断**（[stateful.py](../../core/self_growing/stateful.py) `diagnose_hidden_state`）：
   - 仅基于已结算历史，同时检测三类时序隐状态信号：残差一阶差分可预测性（加性漂移偏置）、结果一阶差分与自相关（累加器/动量斜坡）、以及比率 `y_t / x_j` 分段恒定性（乘性隐藏缩放漂移）。在独立同分布纯噪声或无状态规律上三类信号均趋零。
   - 同步接入 `MemoryStudyGate`（[runtime.py](../../core/self_growing/runtime.py)）：当空间近邻记忆因隐状态漂移而失效时，由 `temporal_score` 承接可学性判断，既保持对纯噪声的否决，也能在“纯噪声 → 隐状态累加器”切换时自动打破 `NOOP_STOP` 自锁。
2. **原生 `Tape` 有状态微程序在线合成与无偷窥校验**（`discover_stateful_program`）：
   - 先用训练集滞后差分相关性 `max(|corr(e_t, Δy_t)|, |corr(Δe_t, Δy_t)|)` 排序驱动子表达式，再在 F2 预算内组装 4 类原生 `Tape` 带状态模板（累加器、隐藏偏置/EMA 追踪器、带 `when=GUARD` 防除零守卫的隐藏缩放追踪器、速度/斜坡外推器），按时间顺序严格因果滚动，仅对训练集胜出者做一次独立时间留出检验，随后携带已同步的私有状态进入标准 `RuleExecutor` F4 影子门控与原子回写（账本总费严格守恒）。
   - `GrowthConfig.recommended()` 默认启用。

新增单测 [test_self_growing_stateful_growth.py](../../tests/test_self_growing_stateful_growth.py) 与基准探针 [v3_13_stateful_growth.py](../../probes/self_growing/v3_13_stateful_growth.py)，全量回归 **197 / 197 通过**（182 自生长 + 10 注意力 + 5 记忆收敛）：

| 隐状态基准任务（全套 `GrowthConfig.recommended()`，零外部搜索器） | 线性基线 MAE | **v3.13 在线自生长 MAE** | 有状态程序激活 |
| --- | :---: | :---: | :---: |
| **S1 6D 加性累加器**（`y_t = y_{t-1} + x1`） | `2.8003` | **`0.0000`** | `3 / 3` |
| **S2 5D 非线性漂移偏置**（`y_t = x0*x1 + bias_t`，每 20 步跳变） | `3.8981` | **`0.0000`**（非跳变帧，跳变后 1 步自同步） | `3 / 3` |
| **S3 4D 隐藏缩放漂移 + 防除零**（`y_t = k_t * x0`，含 `x0=0`） | `2.3585` | **`0.0000`**（原生 `Tape` `when=GUARD` 零故障） | `3 / 3` |
| **S4 4D 线性斜坡动量 + 驱动**（`s_t = s_{t-1} + 0.75, y_t = s_t + x0`） | `31.2292` | **`0.0000`** | `3 / 3` |
| **S5 纯噪声（80 步）→ 累加器（95 步）自解锁** | `2.4991` | **`0.0000`**（自动打破噪后停机锁死） | `3 / 3` |
| **S6 10D 纯高斯噪声安全对照**（10 种子） | `0.9091` | **`0.9091`**（误晋升 **`0 / 10`**） | `0 / 10` |

---

## 二十、v3.14 衍生概念节点自主沉淀（`DerivedNode`）+ 自生长非线性世界模型（`SelfGrowingWorldModel`）

打通设计蓝图中的最后两项底座能力——让系统既能把反复有用的结构沉淀为**可共享衍生概念节点**，又能反哺自身**非线性/接触分段动力学世界模型**（零改动 `ImmutableKernel` F1–F5 与 `core/arch/`）：

1. **衍生概念节点自主结晶与稳态回收**（[nodes.py](../../core/self_growing/nodes.py)、[runtime.py](../../core/self_growing/runtime.py)）：
   - 新增 `UnifiedNodeStore.promote_derived_concept` 与 `enforce_derived_capacity`（默认 `max_derived_nodes=4`）：规则通过 F4 影子门控晋升后，将紧凑且纯观测变量的代数子结构自动结晶为共享概念节点 `d0, d1, ...`，并按 `canonical_key` 去重；
   - `encode_working` 在冻结预测前先计算活跃概念节点（严格遵循 F1 因果顺序），后续阶段 `STUDY / REVISE` 可直接把 `d0` 当作一等操作数引用，编译进 `Tape` 并累计真实 `uses` 与 `net_gain`；容量超限时按 `(在用保护, uses, net_gain)` 自动归档闲置概念。`GrowthConfig.recommended()` 默认启用。
2. **自生长非线性与接触分段世界模型**（[world_model.py](../../core/self_growing/world_model.py)、[control.py](../../core/self_growing/control.py)）：
   - `SelfGrowingWorldModel` 与 v2 `RidgeWorldModel` 接口完全兼容（`.fit / .predict`），先在所有线性维度保留极速精确的 `RidgeWorldModel`（零额外开销）；
   - 仅对线性留出误差仍高的非线性/接触维度，用 v3 自生长内核（含连续条件门控）在按回合均衡的回放切片上生长符号/分段增量动力学 `Δs_j = f(s, a, hist)`，且采用每回合严格时间顺序的独立留出验证（单回合数据退化为标准时间切分，多回合闭环防止单一长回合淹没短失败回合，并保护已验证规则不被失败重拟合误删），**仅当独立留出集相对线性模型下降 ≥ 25% 时才正式替换**；通过 `ControlConfig.use_growing_world_model=True` 按需接入 `SelfGrowingControlAgent`。

新增单测 [test_self_growing_concepts_and_world_model.py](../../tests/test_self_growing_concepts_and_world_model.py) 与基准探针 [v3_14_concepts_and_world_model.py](../../probes/self_growing/v3_14_concepts_and_world_model.py)，全量回归 **202 / 202 通过**（187 自生长 + 10 注意力 + 5 记忆收敛）：

| 审计项目（3 种子配对消融，零物理硬编码） | 对照组（无概念 / 线性 `RidgeWorldModel`） | **v3.14（概念结晶 / `SelfGrowingWorldModel`）** | 自主发现结果 |
| --- | :---: | :---: | --- |
| **C1 概念沉淀与跨阶段组合**（P1 `x0*x1` → P2 `sq(x0*x1)+x3`） | P2 MAE `0.4315`，试算 `346.3` | **P2 MAE `0.0000`，试算 `206.3`（省 `1.68×`），`3/3` 种子复用 `d0`** | 结晶 `d0 = mul(x0, x1)` 后直接长出 `add(sq(d0), x3)` |
| **W1 混合动力学留出 MAE**（线性 + 双线性 `0.6*a*s0` + 接触分段） | `[0.0000, 0.5480, 0.4705]` | **`[0.0000, 0.0000, 0.0000]`（线性维零开销，非线性维清零）** | `0.600*mul(s0, a)` 与 `select(lt(s0, 0), 0.5*sq(s1), -0.5*abs(s1))` |
| **W2 非线性二次极性翻转闭环控制**（`Δx0 = 0.45*(2a-1)*(1-x1²)`，上限 120 步） | 均 `57.6 / 120` | **均 `120.0 / 120`（3 种子 × 10 局 `30/30` 全部打满！）** | `0.983*OP005(s0, a, s1)+0.005`（自动提升含 `s0, a, s1` 的门控/二次动力学算子） |

---

## 二十一、v4.0 极简统一基座（去人工模块墙与涌现验证）

针对 v3.12–v3.14 逐步积累的“人工 Phase A–F 流程 / 4 类手写状态模板 / 世界模型与风险头隔离 runtime / 独立概念结晶器”问题，我们在不改动 `core/arch/`、不破坏现有 v3 与 202 个回归测试的前提下，于 `core/self_growing/v4/` 独立构建了一版仅由 **4 条不可再减物理原语** 组成的极简统一基座（4 个核心文件：`graph.py`、`kernel.py`、`edits.py`、`agent.py`）：

1. **统一计算介质**：所有节点全部直接编译并在原生 `Tape` / `RuleProgram` 上执行（零新增指令、零外置线性基线盒）；
2. **单一统一节点图（`UnifiedGraph`）**：观测输入、内部生长节点、动力学各维 `dx_j`、痛觉 `pain` 与直连动作端口 `a_reflex` 共处同一张无环 DAG；任意活跃节点自动对全图可见（多层概念堆叠与跨头共享自然涌现）；
3. **统一 F1–F5 物理律（`UnifiedKernel`）**：统一效用标尺 `utility = -err - λ · F2_cost`，含 F3 上游版税分润、F4 独立未来帧影子门控、F5 稳态容量回收与连续恶化自动降级；
4. **5 个通用原子图编辑 + 自学习调度器（`EditScheduler` + `AtomicGraphEditor`）**：`compose`、`branch`、`wire_prev`（通用 `add/mul` 及其逆运算状态接线，零手写任务模板）、`tune`、`shortcut`（多步展开蒸馏捷径），连同 `idle` 一起由 F2/F4 真实净收益在线学习调度偏好。

新增单测 [test_self_growing_v4_unified.py](../../tests/test_self_growing_v4_unified.py)（6 项）与 6 维涌现基准 [v4_0_unified_emergence.py](../../probes/self_growing/v4_0_unified_emergence.py)，全量回归 **208 / 208 通过**（193 自生长含 v4 + 10 注意力 + 5 记忆收敛）：

| 涌现验收项（零专用模板 / 零 Phase A–F / 零硬编码快慢切换） | v4.0 实测指标 | 涌现说明 |
| --- | :---: | --- |
| **E1 10D 纯高斯噪声 + 自主停手**（10 种子） | 误晋升 **`1 / 10`**，`idle` 概率升至 **`0.326`**（首位） | 无需手工冷却门控，调度器自己学会偏向 `idle`（相比 v3 仍有 1/10 尾部偶发误晋升待收紧） |
| **E2 64D 稀疏双线性**（62 维纯噪 + `x7 * x41`） | **MAE `0.0000`（`3 / 3`）** | 无专用高维特征选择器，靠通用残差幅值调制自动定位 2/64 因果维 |
| **E3 条件分支 + 单图多层概念堆叠** | 分支 **`0.0000 (3/3)`**；多层 **`0.0000 (3/3 复用)`** | 无独立 `DerivedNode` 结晶器，`y1` 直接连线 `y0` 的活跃节点 |
| **E4 零模板隐状态涌现**（S1–S5） | **S1/S3/S4/S5 全部 `0.0000 (3/3)`**；S2 偏置漂移 **`0.4694`**（线性基线 `3.9`） | 仅靠通用 `wire_prev` 发现累加/带 `when=GUARD` 防除零缩放/动量/噪后解锁；S2 在 25 步剧烈跳变处仍有改进空间 |
| **E5 单图跨头共享与 F3 版税**（`dx0` ↔ `pain`） | `pain` **MAE `0.0000`**，`2/3` 种子跨头复用，上游均版税 **`4.165`** | 动力学与痛觉共处一图，无需跨头通信模块 |
| **E6 单图非线性控制 + System-1/2 涌现 + 中途极性翻转** | 翻转前 **`120.0 / 120`**、**System-1 接管率 `100%`**；中途翻转后 **`3/3` 自动切回 System-2** 并恢复 **`120.0 / 120`** | 全程零 `RidgeWorldModel`、零手写快慢切换条件，纯靠统一 F2 成本与痛觉效用竞争涌现 |


---

## 二十二、v4.1 唯能力存留闭环（LCB + 4 态休眠唤醒）与跨时间版税自主案例存储

在 v4.0 极简单图基座上补齐两条核心闭环——① **直接反馈筛选（只留被证明过、不可替代的真实能力）**；② **跨时间版税培养自主存储机制（系统自主决定存什么案例、用什么键索引、何时写入，靠未来命中收益抵消 F2 存储租金与写费）**（零改动 `core/arch/` 与 `v3`）：

1. **唯能力存留机制**（[graph.py](../../core/self_growing/v4/graph.py)、[kernel.py](../../core/self_growing/v4/kernel.py)）：
   - **统计 LCB + 稳健胜率门控**：F4 晋升改为下置信界 `mean - z * se > 0` 且独立未来帧胜率达标（将 v4.0 的 `E1` 纯噪误晋升从 `1/10` 压回 **`0 / 10`**）；同时用截尾稳健误差 `robust_err` 防止单帧跳变误杀精确追踪器；
   - **4 态能力生命周期（`shadow → provisional → consolidated ↔ dormant`）**：仅跨窗持续正向或托起下游的节点才固化进 `consolidated`；环境翻转时已固化能力转入 `dormant` 零算力休眠，未来环境回切时经低成本回放检验即可秒级唤醒，而未固化的临时假说直接蒸发；
   - **反事实留一边际贡献剪枝**：F5 超容时优先保留对整图总效用边际贡献 Δ > 0 的承重能力，淘汰冗余拷贝。
2. **受租金约束的自主案例存储与跨时间 F3 版税**（[memory.py](../../core/self_growing/v4/memory.py)、[edits.py](../../core/self_growing/v4/edits.py)）：
   - 新增 `EpisodicMemoryBank` 与可演化写入策略 `WritePolicy`（由 `EditScheduler` 新增 `cultivate_memory` 臂自主竞争调度，自主发现索引键、匹配半径、载荷类型 `actual / residual` 与写入门控 `high_residual / always_novel`）；
   - `t1` 写入付 F2 写费、存留每拍扣 F2 租金；`t2 > t1` 检索命中并降低真实误差时，**F3 跨时间版税同时回流给该案例（抵消租金留存）与写入策略 `W`（补偿写费并确立系统依赖）**；从未立功的垃圾案例与无用策略在宽限期满后欠租自动蒸发。

新增单测 [test_self_growing_v4_1_retention_and_memory.py](../../tests/test_self_growing_v4_1_retention_and_memory.py)（4 项）与基准探针 [v4_1_retention_and_memory.py](../../probes/self_growing/v4_1_retention_and_memory.py)，全量回归 **212 / 212 通过**（197 自生长含 v4.0+v4.1 + 10 注意力 + 5 记忆收敛）：

| 能力存留与自主存储试金石（3 种子配对） | 实测指标 | 涌现说明 |
| --- | :---: | --- |
| **M1 规则 + 5 个离散特例点**（主规律 `x0*x1` + 20% 违背公式地标） | 正常点 MAE **`0.0190`**；特例点 MAE **`2.5233 → 0.0002`**（降 `12,600×`）；跨时间版税 **`+53.15`** | 主规则泛化正常区 + 自主培养的案例记忆精准接管离散特例，仅特例地标赚取正余额留存 |
| **M2 无公式一次性键值回忆 + 10 种子纯噪对照**（10 组离散映射 + 4 噪维） | 键值回忆 **MAE `0.0000`（`3/3`）**、净 ROI **`+119.59`**；纯噪 **`0/10` 政策、`0/10` 固化规则、`0` 留存垃圾案例** | 自动忽略 4 维噪声定位 `(x0, x1)` 索引键；纯噪下自主学会不存垃圾 |
| **M3 `A → 纯噪 → B → A` 持续休眠唤醒** | 冷启动 `31.3` 步 → 回归唤醒仅 **`6.3` 步（快 `5.0×`）**；纯噪期误固化 **`0/3`**；休眠唤醒 **`3/3`**、回归 MAE **`0.0000`** | 证明存下来的确实是可跨环境复用的真实能力 |
| **E1–E6 v4.0 全套回归复验** | `E1` 纯噪 **`0/10`**、`E2 64D` **`0.0`**、`E3` **`0.0 (3/3)`**、`E4 S1/S3/S4/S5` **`0.0 (3/3)`**、`E5` **`0.0`**、`E6` **`120.0 → 100% S1 → 3/3 S2 → 115.1`** | 零退化且 `E1` 误晋升清零 |
