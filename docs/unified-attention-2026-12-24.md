# 原生注意与习得注意如何共用现有决策

2026-12-24 · 基于 `28ef8d0` 的架构梳理与小实验。第 1、2 节描述当时的实现，第 3、4 节是设计建议。后续已接入[注意过程追踪与可学习摘要](attention-audit-2026-12-24.md)。

**建议把关注度表达为与问题和操作有关的判断。** 节点可以保存“我最近与平时有什么不同”。决策需要回答“为解决当前问题，现在值得对哪个对象做什么”。同一节点可以同时是值得研究的异常、对本次行动无用的干扰、另一个问题必须读取的依据。把三者压成节点的一个永久分数会丢失这些区别。

沿用[基础理论](unified-learning-theory.md)。原生机制和习得经验都可以提出候选，已有决策负责分配计算，结果进入已有的状态转移和规则学习。**习得经验必须能主动找回平静的节点。** 若它只能重排异常榜单，排在榜外的稳定依据将永远没有机会。

## 1. 现有机制可以复用到哪一步

| 环节 | 已有能力 | 复用边界 |
|---|---|---|
| 察觉变化 | [节点电路](../core/arch/node_circuit.py#L153)保留电容、慢响应、快慢差和输出。[旧版阶段记忆](../core/legacy/memory/live_stage_memory.py)已有按自身变化尺度判断突变的实现 | 可直接取已有快照，借鉴历史尺度。电路快慢差没有表达预测是否落空，向量节点的均值还可能抵消相反的变化 |
| 发现预期落差 | [NodeHistory](../core/arch/node_history.py#L60)按坐标和残差方向索引正式预测，保留正常样本。[节点研究](../core/arch/node_reasoning.py#L294)按归一化平均误差和等待时间选目标 | 直接复用事实和地址。当前选择的是要解释的坐标，仍要另找能解释它的操作数。未发出有效预测时标记未知 |
| 找出特殊频率 | [新奇度](../core/arch/novelty.py#L113)先评分再入账。[自监视](../core/arch/self_monitoring.py#L58)比较不同读数下的初答错误率。[事件研究](../core/arch/event_scenes.py#L189)比较异常与对照中的共现 | 三者分别针对整向量、已查的二值条件和离线候选。可借鉴统计方法，缺少通用的逐节点可见机会、常态和情境对照 |
| 扩展关联 | [PassiveFrame](../core/arch/passive_inputs.py#L68)共享当前摘要，允许一跳兴奋、抑制和竞争。每个目标最多 4 条入边，默认整帧 32 条。[入口条件](../core/arch/passive_inputs.py#L18)分两窗检查何时读有净收益 | 当前由[已有研究和操作数](../core/arch/node_reasoning.py#L249)指定目标，只传播观测节点间的关联。共变次数不能单独证明有用 |
| 分配研究机会 | [DiscoveryBudget](../core/arch/discovery_budget.py#L93)比较残差、进展和等待。[残差搜索](../core/arch/residual_search.py#L574)按目标损失、关联、有效及退役规则安排[操作数轮换](../core/arch/operand_selection.py#L4) | 可作初始策略和对照。当前 [AdaptiveRuntime 的研究入口](../core/arch/adaptive_runtime.py#L380)直接调用表达式归纳，没有自动接入这套轮换 |
| 按问题深入 | [按需预测](../core/arch/demand_prediction.py#L61)检查差异能否改变下游答案。[寄存器策略](../core/arch/register_policy.py#L154)使用对象特征。[阶段指针](../core/arch/pointer_search.py#L1333)能决定是否打开召回 | 借鉴“对象角色、当前需求、再读或停止”。各自有适用范围和参数。[树记忆](../core/arch/memory_tree_qkv.py#L1)的多跳检索也可提供候选，内部权重不能直接充当跨任务收益 |
| 选择与反馈 | [AdaptiveRuntime](../core/arch/adaptive_runtime.py#L87)能为同一操作绑定不同对象，按执行回报学习条件，并与停止竞争。[来源记录](../core/arch/provenance.py#L23)保存事实、操作和读取区间。[训练决策](../core/arch/training_decision.py#L223)等待后继数据 | 可以直接复用选择、结算和来源协议。当前收益按具体操作地址归集，仍缺“这个对象为何被提出、读后谁用了它、这次使用是否有增益”的完整证据 |

## 2. 沿具体实例定位缺口

### 主循环能看到信号，哪个决策能用它

用 [Echo](../tests/test_node_reasoning_loop.py#L14) 和一个双坐标节点 41 复测。经历树第 137 帧从零计数，观测为 `[-1, 0]`。[动作入口](../core/arch/action_decision.py#L24)看到坐标和运行状态，选择规划再停止。动作选定后，[影子推理](../core/arch/loop.py#L884)才获得活动值 0.762 等入口信号，读取历史区间 `[136,137)`，计算并停止。第一坐标的正式预测为 0，影子预测为 1，随后环境返回 1。

两组均在研究时钟 16 提议 `copy(lag(x0))`，53 启用。冻结评测 8 局共 64 帧，两组正式与影子均方误差各为 0.5 和 0.0625。开启被动输入和传播后，读取从 64 降至 56，空读从 8 降至 0。这里没有传播边，也没选中入口条件，节省来自[无历史时排除读取](../core/arch/node_reasoning.py#L135)。环境只有一个合法动作，无法据此判断外部控制收益。

[此前的被动输入实验](node-passive.md)有更强的正反对照。合成等待任务学会利用慢响应。两项连续控制中 29 次入口筛选均未通过。保留已验证的读取规则，同时允许以后重新研究入口条件，能避免一次筛选永久决定可见范围。

### 面对同一份数据，能否随问题切换

复测[双目标探针](../probes/decision_sharing_audit.py)。两个目标先从同一地址读到 1.5。目标 2 估计再读价值为 +0.360，继续读取并计算。目标 3 估计为 −0.010，选择停止。两者使用各自学到的策略。128 次复核中两个目标同时选对路径 128 次，互换策略后为 0 次。选对路径仍可能算得不准，目标 2 在这个例子算出 0.766，真实值为 1.5。

再用**同一个运行器**做两槽实验。只给问题信号、默认空答案和两个可调用地址，隐藏两槽内容。每题至多读一次，训练只反馈答对与否。每组训练 256 题，冻结后对 64 对全新数值各问两个问题。对照复制同一检查点，只清除学到的条件。

| 六组结果 | 冻结答对 | 观察 |
|---|---:|---|
| 保留习得条件 | 640 / 768 | 4 组全对，2 组只有一半正确 |
| 清除习得条件 | 384 / 768 | 各组在两个问题上都固定读自己偏好的那个槽 |

失败的两组很有诊断价值。种子 30122 在训练中读过槽 1 三次，40129 读过五次，**全发生在不需要它的问题上**。在真正需要槽 1 时，冻结策略选择停止。[当前探索](../core/arch/adaptive_runtime.py#L125)判断一个操作地址是否已试过，无法据此知道某类问题下有没有试过。应把缺少机会和已有反证分开。这个小实验只验证给定问题信号下的选择，尚未验证自主发现问题或大规模检索。

### 入选以后，规则组合真的被试过吗

离线把操作数轮换与[运行时归纳顺序](../core/arch/runtime_induction.py#L177)接在一起。固定 64 个数值列的排名，每轮选 8 个，无保护列。默认 256 项预算中，第一层上限 128 项。扣掉 8 个单列和 16 个自身运算，余下 104 次跨列试算。下表统计不同的无序列对。

| 轮次 | 同时入选 | 原顺序下试过加法 | 同预算下优先补试后试过加法 |
|---|---:|---:|---:|
| 32 | 473 | 258 | 469 |
| 210 | 2,016 | 735 | 2,012 |

这说明只统计候选覆盖，会漏掉算子预算造成的淘汰。这里统计第一层直接加法，没有判断其他表达式能否得到同一结果。重排仅用于定位问题，未计排序和记账成本，也没有证明准确率或端到端速度提高。

## 3. 建议的统一方式

把注意放在两处。首先让少量候选进入决策的可见范围。随后让系统选择是否花费更多计算。两处都允许原生信号和后天经验发挥作用，允许系统从后果改进它们。

```mermaid
flowchart TD
    N["原生信号 · 变化、意外、频率偏离"] --> C["有限候选和各自的来源"]
    G["当前需求与可见节点"] --> R["习得召回 · 规则依赖、相关经历"]
    R --> C
    E["尚缺证据的情境与组合"] --> C
    C --> D{"选择下一步"}
    G --> D
    D -->|操作与对象| O["执行并记录前后状态、来源与成本"]
    O -->|新证据| G
    D -->|提交或停止| F["实际后果到达"]
    O --> L["检验预测、学习条件和操作价值"]
    F --> L
    L --> R
    L --> D
```

### 原生注意提供低成本线索

| 信号 | 建议留给决策的读数 | 需要区分的例子 |
|---|---|---|
| 剧烈变化 | 相对本坐标历史尺度的变化、方向、持续时间 | 周期性的大幅运动可能完全符合预期 |
| 预期差异 | 同一对象、动作、时间跨度下，已兑现的预测残差、历史误差尺度、支持量 | 预期上升却没动，也可以非常意外。结果只可影响后续选择 |
| 特殊性与重复 | 近期出现率、长期常态、同类机会中的相对频率、样本数 | 平时 1% 突然升至 20% 值得提名。始终 90% 的背景事件可能适合压缩复用，未必每次都值得重查 |
| 内部异常 | 预期与实际的读空、预算耗尽、候选反复落选、耗时或收益偏差 | 多轮重复研究却无进展时，研究的对象可以变成搜索过程本身 |

频率分母用实际可观测机会。被动可见、主动读取、未观察分别记账，避免把频繁选中误当作外界频繁发生。对稀少事件保留不确定性。出现次数可触发研究，能否稳定改变判断由后续事实回答。

### 习得注意同时学会找谁和拿它做什么

1. **表达问题。** 用当时可见的目标节点、所需结果、时间跨度、已有判断与分歧、剩余资源来描述需求。内部的操作失败或学习停滞也能提出问题。先区分“哪个结果值得解释”和“哪些对象能帮助解释它”。
2. **按问题找候选。** 从已验证规则的依赖、相关经历和关联边召回对象，允许绕过变化排名。保留少量探索机会给陌生对象、未试情境和只有组合才有效的节点对。按对象与版本去重，留下各自的提名依据。初期可用已有轮换，之后比较不同提名方法的实际效果。
3. **把对象和操作一起选择。** 用 [RuntimeBinding](../core/arch/adaptive_runtime.py#L258) 提供有限的可调用地址。决策以问题、已读证据、对象描述和余量为条件，估计读、比较、计算、研究、沿用已有判断或停止的后续净收益。只执行选中的操作。新证据写回节点后再决策，读取数量由路径和预算共同决定。
4. **从使用后果中学习。** 可直接复用[条件归纳与后续检验](../core/arch/adaptive_runtime.py#L471)。把多次可靠的读取与计算路径保留为可重新绑定的定义，参考[现有序列内化](../core/arch/runtime_routines.py#L61)对纯操作和独立窗口的限制。更换问题或出现新反例后，可以减少使用、另建条件或重开研究。

**提名方法也能成为可选操作。** 例如“展开这个对象的关联邻居”和“召回这条规则过去使用的操作数”都能返回少量地址。记录展开前的需求、实际检查量、带来的新证据和后续收益。用已有的状态转移学习预测各自能找到什么，再由决策学习何时值得展开、继续扩展或直接作答。程序提供合法操作、资源上限和可替换的初始策略，无需固定原生与习得信号的比例。新对象可获得初次机会，旧经验也能主动唤起长期没有变化的对象。

例如，一个节点 A 持续剧烈波动，节点 B 在本局开头出现，此后很平静。初期 A 容易获得试用。若多次读取 A 都没改变有效判断，策略可在这个问题下降低再读价值。若读取 B 能解释目标误差，后续相似问题可经记忆索引直接提名 B。问题换成判断 A 是否越界时，两者的顺序可以反过来。这是待验证的目标行为。

### 让注意本身继续接受自监视

在[现有操作记录](../core/arch/decision_runtime.py#L248)上串起 **可见机会 → 提名 → 入选 → 实际操作 → 谁使用了结果 → 后续验证**。每步保存问题、对象与坐标、版本、来源、前后状态、消耗和停止原因。候选太多时只留分层计数和少量可复查样本。摘要也作为后续决策的输入节点，允许系统研究“哪种情况下我总是看漏、白读或过早停止”。

- **共享事实，分开评价。** 相同快照、权限和来源的纯读取可以复用。不同目标分别评价结果，未试的操作保持未知。重放同一事实不增加独立支持。
- **区分路径回报与单次读取贡献。** 现有回报能训练选择。要判断某次读取是否有贡献，可借鉴[寄存器反馈](../core/arch/decision_registers.py#L784)，在同一真实后继上比较有无该证据的预测。若会改变外部动作，可用配对环境或后续实验检验，不能拿原动作后果给另一动作打分。
- **保留不同的反馈时钟。** 读取看本次是否改善判断，研究看后续独立样本和旧能力，改变提名方法还要看长期漏选与总开销。[已有反转实验](decision-sharing-audit-2026-12-24.md)中有条件获得支持、失效、再获得支持，但研究发起者收到的迟到信用仍为零。这里需要补上从实际使用回到提议来源的联系。

## 4. 最小接线顺序与验收

**先旁路追踪两处，用同一种来源记录。** 一处放在动作选择之前，对照问题变化时哪些对象被提名、读取和使用。另一处放在规则研究时，对照哪些坐标进入候选、哪些算子真正执行。先保持正式动作、规则晋升和训练写入不变。能定位漏选环节后，再逐项开放选择权。

有四个具体的工程边界。

- 现有[动作入口](../core/arch/action_decision.py#L24)已展开所有观测坐标。可先让新增的历史及内部细节按需读取。若要减少原始输入扫描，还需生产端提供变化索引。把所有值先复制一遍再筛选，节省的只有下游计算。
- 对象地址用于核对来源，有限的角色和相对特征用于泛化。现有运行器按具体地址估值，且会枚举候选、复制状态。需在提供绑定前限制候选量，并给每个候选单独的描述。槽位换对象时保留新对象身份，不能沿用旧对象的信用。
- [输出归纳](../core/arch/adaptive_runtime.py#L471)目前取请求初始输入和标量观测。动作、训练的结构化反馈可学策略，不能自动生成依赖中途读数的输出公式。需保存每次判断前实际可见的输入和读取来源，缺失值保留未知。[训练执行](../core/arch/training_decision.py#L156)还会逐个核验成功调用，新增只读操作要与有写权限的训练请求分开。
- 分别计量输入扫描、索引维护、提名、复制、传播、真实读取、试算和验证。警惕[变化节点两两建边](../core/arch/edges.py#L355)与[稠密耦合矩阵](../core/arch/node_circuit.py#L197)。日常只更新已触达对象、有限邻居和抽样对照。额外记账也要有上限。

验收时固定总工作预算和训练机会，比较原流程、仅原生提名、仅按问题召回、二者合用，并对同一检查点清除习得条件或打乱召回来源。覆盖高频噪声、低变化关键节点、目标切换、双节点交互、旧问题回测以及内部搜索反复失败。一起看任务质量、遗漏发生在哪一步、空读、实际算子覆盖、旧知识保持、耗时与内存。若只有调用数下降而总成本上升，仍未达到扩展规模的目标。

## 附录　复核方法

在仓库根目录使用项目虚拟环境，各段 Python 独立运行。以下为本次只读诊断，使用当前版本的内部接口。

<details>
<summary>主循环与被动输入</summary>

```python
from tests.test_node_reasoning_loop import Echo
from core.arch import AdaptiveRuntime, Node, NodeBank, SystemConfig, NodeReasoningConfig, build_reference_system

for enabled in (False, True):
    cfg = SystemConfig(max_episode_steps=8, horizon=1, provenance="att",
        node_reasoning=NodeReasoningConfig(passive_inputs=enabled,
            association_spread=enabled, internal_sensing="adaptive", sequence_exploration=True))
    bank = NodeBank([Node(41, "pair", "observed", 0, 2, True)], circuit_field=True)
    system = build_reference_system(Echo, cfg, node_bank=bank)
    system.fit(system.collect_round(32))
    system.enable_action_decisions(AdaptiveRuntime(exploration=0.))
    rows = system.collect_round(128)
    i = 137
    row = rows[i - 32]
    tree = system.experience_tree
    print(enabled, row.obs, tree.frames[i].prediction, row.next_obs)
    print(list(system.node_reasoning.events)[:2])
    for op in tree.provenance.events(i):
        inputs = op.details.get("inputs", {})
        print(op.ref.lane, op.kind, op.reads, inputs.get("entry.0.activity"))
    print(system.evaluate(8, details=True)["node_reasoning"])
```

</details>

<details>
<summary>双目标独立策略</summary>

```python
from probes.decision_sharing_audit import run

result = run(7, True)
for name in ("original", "swapped"):
    print(name, result[name]["counts"], result[name]["examples"]["1.5"])
```

</details>

<details>
<summary>一个运行器按问题选读两槽</summary>

```python
from collections import Counter
from copy import deepcopy
import pickle
from random import Random
from core.arch import (AdaptiveRuntime, FunctionTransition, RuntimeBinding,
                       TransitionResult, TransitionSpec, TransitionState)

def check(seed):
    model = AdaptiveRuntime(budget=1, cost=.03, exploration=.15, seed=seed)
    counts = Counter()

    def query(runtime, pair, index, learn):
        reads = []

        def provide(view):
            for i in (0, 1):
                def read(state, slot=i):
                    reads.append(slot)
                    return TransitionResult(True, state.with_values({"output": pair[slot]}))
                op = FunctionTransition(TransitionSpec("read", outputs=("output",)), read)
                yield RuntimeBinding(op, (i,), initial=i == 0)

        state = TransitionState({"q": (-7, 11)[index], "output": -1})
        run = runtime.issue(state, bindings=provide, learn=learn)
        assert len(reads) <= 1 and (reads or run.output == -1)
        ok = run.output == pair[index ^ (seed % 2)]
        if learn:
            counts[index, tuple(reads)] += 1
            runtime.settle(run, float(ok))
        return int(ok), reads[0] if reads else "stop"

    rng = Random(seed + 1000000)
    for _ in range(256):
        query(model, rng.sample(range(2, 70), 2), rng.randrange(2), True)
    print(seed, counts)
    ablated = deepcopy(model)
    ablated.conditions.clear()
    rng = Random(seed + 2000000)
    test = [(pair, j) for pair in (rng.sample(range(102, 170), 2) for _ in range(64))
            for j in (0, 1)]
    for arm in (model, ablated):
        before = pickle.dumps(arm)
        results = [query(arm, pair, j, False) for pair, j in test]
        assert before == pickle.dumps(arm)
        print(sum(v for v, _ in results), Counter((j, r) for (_, j), (_, r) in zip(test, results)))

for i in range(6):
    check(101 + 10007 * i)
```

</details>

<details>
<summary>固定排名和第一层预算，按代码顺序枚举，不模拟提前找到精确解的情况</summary>

```python
from collections import Counter
from itertools import combinations
from core.arch.operand_selection import select_operands
from core.arch.runtime_induction import _atoms

for rotate in (False, True):
    seen, trials = set(), Counter()
    for turn in range(210):
        keys = select_operands(range(64), 8, turn)
        seen.update(combinations(keys, 2))
        terms = list(_atoms({k: (1,) for k in keys}))
        cross = [t for t in terms if t[1] != t[2]]
        if rotate:
            cross.sort(key=lambda t: trials[t])
        trials.update(cross[:128 - len(keys) - (len(terms) - len(cross))])
        if turn in (31, 209):
            print(rotate, turn + 1, len(seen), sum(trials.values()),
                  sum(t[0] == "add" for t in trials))
```

</details>
