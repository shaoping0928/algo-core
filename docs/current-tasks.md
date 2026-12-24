# 当前任务看板

> 更新于 2026-12-24。
> 三层记忆压缩树、GPU 加速与神经-符号双向共进化阶段报告：[docs/memory-tree-neuro-symbolic-progress-2026-12-20.md](memory-tree-neuro-symbolic-progress-2026-12-20.md)。
> 技术细节与默认配置：[docs/current-status-and-config.md](current-status-and-config.md)。
> bug 审计：[docs/logic-bug-audit.md](logic-bug-audit.md)。
> 设计原则：[docs/hierarchical-state-design.md](hierarchical-state-design.md)。
> 实验进展流水：[TODO.md](../TODO.md)。

---

## 2026-12-24　原生注意与习得注意

[机制梳理](unified-attention-2026-12-24.md)之后，已接入[注意过程追踪与可学习摘要](attention-audit-2026-12-24.md)，默认关闭。需要利用变化的选读任务由 384/768 提高到 704/768。Flappy 和 MountainCar 的冻结回报持平。24 次成功加法中仅 5 次两个操作数同时进入原生前 8 名。

下一步对照不同的候选提名和试算分配方法。保留已验证规则调用稳定依据的能力，比较情境内漏试、实际工作量和旧知识保持。

## 2026-12-24　用后继经验评价训练决策

[训练选择与双向观察](adaptive-training-2026-12-24.md)已接入。系统可以复用原流程、按模型选择不同的经验组合、研究自己的选择或跳过拟合。可按实际来源核对训练行和后续反馈。隐藏反转和 MountainCar 对经验范围的偏好不同，单一操作费对更新频率影响很大。

下一步优先观察不同时间跨度的结果、真实工作量和旧知识保持情况，检验系统能否自己形成更合适的判断。还要开放经验分组、规则验证和长期保留的操作。保留固定策略、零费用、清除条件与同检查点卸载对照。

## 2026-12-24　让初始运行策略可被替代

[自主学习与可选规划](adaptive-runtime-2026-12-24.md)已经接入主系统。优先检查系统能否自己产生、选择、替换执行方法，保留初始能力。原始输入、动作、停止、应用和研究已有共同的观察与学习入口。

训练对象和经验来源已有可调用接口。下一步关注经验分组、长期保留和延迟反馈，检查新执行路径能否保留旧能力并提高整体收益。

## 2026-12-24　把运行过程交给决策

[第一版通用运行机制](decision-runtime-2026-12-24.md)已完成。主系统可选接入，按每步新结果决定下一步。缓存、运动、在线校准、计算组合和控制任务使用同一接口，各自学习策略。已有流程继续生成初答。

第一版还发现跨请求后效问题。Flappy 同一模型的首步改判当时看不出差异，最终少得 14 分。可用同模型关闭改判的配对对照，检验系统能否自行改进评价方式。

## 2026-12-24　P0 经验与操作来源

[来源接口和三组实例](operation-provenance-2026-12-24.md)已完成，默认关闭。主机 204 帧、独立条件流 128 题、寄存器 192 帧的开关对照一致。单槽压力测试中的 59 次正确试读被 4 次换规分成 5 段，最长 20 次命中，未达到 30 次净确认。反转流能按两次研究分别查到 64 和 30 次后续检查，两次研究均没有收到迟到信用。

下一步先分开测量候选继续验证的价值和研究操作的后效，核对独立样本、成本及旧规则表现。正式投票和信用分配保持原样。

## 2026-12-24　基础理论与整体架构审计

[基础理论](unified-learning-theory.md)和[整体架构审计](unified-architecture-audit-2026-12-24.md)已完成。主循环追踪中，规则池操作在 175 个后继状态仍可见，其中 13 次是新决定，11 次产生执行转移。数值规则已能内化为新算子。主要缺口是跨模块的事实引用、研究后效和总成本评价。

## 2026-12-24　自监视与决策反馈

[理论分析](self-monitoring-foundations-2026-12-24.md)与[16 条流的自监视实验](self-monitoring-experiment-2026-12-24.md)已完成。复用连续决策器选择检查、复核和停止。缓存换源与恢复时，系统能重新选择有效渠道。运动恢复后仍有过度复核，旧题在恢复早期记忆后仍多错 32 题。新接口为可选项，未改变主循环默认行为。

## 2026-12-24　学习架构与跨规则信用

[状态、记忆与决策共享审计](decision-sharing-audit-2026-12-24.md)沿同一外部帧追踪阶段召回、节点推理与规则池决策。双目标反向对照中，保留公式只对调两条规则的决策策略，两条都选对下一步的请求从 384/384 降到 0/384。条件反转实验里，系统会撤回失效条件并重新验证，发起研究的操作仍未获得后续收益。建议在现有分化试验中单独核算研究后效，保留各目标的独立判断。未改动核心学习器和默认配置。

## 2026-12-24　首次读取与规则持续学习

| 进度 | 任务 | 实测与待验证问题 |
|---|---|---|
| 已完成影子对照 | [读取前的节点感知](node-passive.md) | 变长等待时，8 个复核种子都选用了慢电路响应。记忆摘要的独立贡献仍待验证。 |
| 已完成影子对照 | [有界关联传播](node-passive.md) | 两种相反的关联规律都能学会。连续控制中尚无预测收益，保持[默认关闭](current-status-and-config.md#node-reasoning-config)。 |
| 下一步 P0 | [规则晋升后继续检验条件](../TODO.md#下一轮验收) | 保留原规则，追踪哪些真实经历值得再次分组。验证条件分化能否减少无效执行，同时保护必要修正。 |
| 后续 P1 | 输入来源与计算成本 | 独立遮蔽电路、摘要和传播，比较同预算下的误差、误停和总耗时。 |

## 2026-12-23　连续内部决策与自主停止

[连续内部决策与逐步实例](sequential-internal-decisions-2026-12-23.md)记录了首读后自主停止、切换来源和追加运算的过程。五个种子的记忆实验均答对 9/9 个留出组合，遮蔽首读内容后为 4/9。低成本算术复测中，重估历史后继后保持 80/80，操作从 178 次降至 170 次。高成本可能造成过早停止。运动、强作用力和符号预测与旧流程逐题答案一致。按需预测可选启用，默认路径不变。

## 2026-12-23　一次决策怎样使用记忆

[记忆、召回与决策链路审计](memory-decision-audit-2026-12-23.md)追踪了工作寄存器、指针规则池、符号流和阶段回忆。工作寄存器能根据首读选择二读。在另外 36 条指针任务流中，增量筛选组共试算 15065 次，2304 道学习题里没有同时多票的情形。改用独立资格和可靠性仲裁，冻结总分增加 32/4608，三输入异或反而少答对 32 题。运行期能回看内部动作，整段跨模块策略的自动发现与复用仍待验证。未改变默认行为。

## 2026-12-23　学习何时评价一次换规

[评价时机、后台跟踪和单次决策回放](feedback-timing-2026-12-23.md)记录了系统自主学出的停止条件。独立 48 条流里，锁定主池等待反馈会少答对 304 题，后台跟踪与原流程逐流打平。连续 96 条流中，选时改变了 90 次反馈中的 17 次，未改变相同调度下的执行结果。相对原流程少答对的 48 题集中于一条流，恢复第 2 题的一次换规即可重现全部差距。下一步追踪规则对后续搜索和组合的间接作用。评价功能默认关闭。

## 2026-12-23　初始决策的自主改良

[条件发现、独立验证与撤回](decision-improvement-2026-12-23.md)已接入即时换位判断。314 次开发比较中晋升 5 个版本，撤回 4 个。48 个独立新池冻结答对数从 5312 增至 5488，按流为 2 胜 1 负 45 平。另一批连续学习时冻结成绩持平，学习期间少答对 40 题。短期配对收益与长期成绩存在方向相反的实例，功能默认关闭。

## 2026-12-23　用内部后继预测决定规则去留

[决策前推演与退化追踪](internal-lookahead-2026-12-23.md)已接入同一对规则的保留、换位与等待比较。独立 52 条流训练多答对 4 题，冻结少答对 32 题。种子 8300 第 16 题预测偏差使正确组合一直留在队列，短期窗口两边同分。仅恢复这一步的原选择即可从 96/128 恢复到 128/128。推演保持默认关闭。

## 2026-12-23　主系统观察内部动作和状态转移

[主节点接线与逐帧对照](internal-state-transitions-2026-12-23.md)已验证规则池保留、等待、换位和跳过的读回。450 步内有 27 次实际动作进入原有局部转移学习器，10 次跳过未训练。后续 8 次换位九维预测的平均绝对误差为保持原值 0.5556、冻结模型 0.2278、在线模型 0.0736。当前只验证内部后继预测，尚未用于外部动作选择。

## 2026-12-23　用节点和决策系统学习规则保留

[延后决策与信用追踪](internal-node-decisions-2026-12-23.md#接入延后决策)已接进正式预测和结算流程。启用 `RetentionConfig(defer=True)` 后，模型可等一题再判断，候选和产生来源独立暂存。异或冻结答对数为固定立即换 1376、固定等一题 1328、自主选择 1424，满分 1536。5010 三组均恢复到 128/128。复核本身仍会漏掉有用换位，功能默认关闭。

[初版配对实验与退化追踪](internal-node-decisions-2026-12-23.md#初版单时机策略)记录了首个内部决策。满池时比较保持与换位，用后续事实学习整次决定的收益。三输入异或冻结答对数从 192/1536 提至 1328/1536，按历史回放换位为 1296/1536。增加键值绑定经历后，新样本中 57 次换位全部转为保留，训练期多答对 51 题，但漏掉 6 次有益换位。回测异或总分相同，种子 5010 从 80/128 降到全部弃答。

## 2026-12-23　递归子目标搜索

[实现、无示范实验与旧任务回归](recursive-subgoals-2026-12-23.md)已完成。开启 `DiscoveryConfig(recursive_subgoals=True)` 后，两类复合目标从 0/768 提至 768/768。16 种两层四则运算组合各为 384/384。默认容量下混合布尔算子仍有单种子退化，查询末尾追加无关输入时仍会全部弃答。下一步应分别追踪浅层巧合与候选验证机会。旧控制任务轨迹相同，尚未调用该机制。

## 2026-12-23　内部操作信用与中间概念复用

[本轮修复与轨迹](internal-operation-control-2026-12-22.md)记录了规则从提议、验证到被另一条规则借用的过程。新组合从 0/384 提至 384/384，旧组合保持 384/384。结构借用的 60 次有效改选都能回溯至早期搜索。读取的完整预测得失已单独记录，按它调度尚未改善冻结开发结果，保留原默认配置。

[联合回归](../tests/test_pointer_lifecycle.py)覆盖了内部控制与[短期保留](rule-reuse-and-attribution-2026-12-22.md)同时开启的情形。推导优先使用独立验证的规则，其次使用本轮已从父规则读到的子式，最后才用剩余名额读取短期定义。同一路径只计一个来源。父式复用实验中新旧组合各答对 384/384。另一个实验中，间隔四题时，保留四步使正确数从 0/384 提至 384/384。间隔五题或没有中间示范时仍为 0/384。短期保留和内部控制均默认关闭。

[无中间示范的逐步诊断](pointer-intermediate-trace-2026-12-23.md)已定位到提议前的操作数构造。384 次训练错误都反推出需要的中间值，均无对应表达式。原流程和四倍预算组均为 0/768，独立影子模型临时试算一层后为 768/768。正式学习器保持原样。[下一轮验收](../TODO.md#下一轮验收)应检查跨经历的重复支持、错误反馈和额外计算量。继续检查真实对话中未获直接预测权的规则是否被间接利用，以及历史筛查是否漏掉有用候选。

## 2026-12-22　规则诞生与递归复用

[由下游问题决定预测精度](demand-driven-prediction-2026-12-22.md)已实现为可选接口。MountainCar 3,168 个留出时刻每次都有两个不同的位置预测，对方向只有 5 次分歧。普通运动合成实验中精算调用从 6,144 降到 987，正确数保持 6,102。强加速度下粗规则可能共同出错。下一步应研究何时需要复核一致的判断。

[多规则加权预测与独立反馈](weighted-rule-predictions-2026-12-22.md)已接入通用残差学习器和世界模型，默认关闭。真实观测逐条更新原始预测的信用，另记综合损失。MountainCar 训练有 479 次多票预测。一个冻结检查点的单步 MSE 比原排序低 12.22%，但事后单独保留另一条规则更优。Flappy 尚无活跃规则。控制回报不变。

[把提议集中到同一规则的薄弱区域](regional-rule-proposals-2026-12-22.md)已完成配对验证，默认关闭。16 个种子中，少数区域的终测 MSE 从 0.016512 降至 0.0000111，正式提议总数从 48 降至 16，可信区域的预测全部保持原值。隐藏区分线索后，错误没有改善。控制任务中没有区域修正通过提议筛选，下一步优先追踪规则何时能连续胜过背景。

[按预测误差和信用分配提议预算](adaptive-rule-proposals-2026-12-22.md)已接入残差搜索和多坐标世界模型，可显式启用。16 个种子的合成实验里，两个稳定阶段搜索次数减少 72.22%，低信用与高误差对照保持原搜索频率。MountainCar 共跳过 2 次搜索、重新分配 2 个名额，Flappy 未触发降频，控制回报没有变化。

[已验证规则的退役和恢复](operator-retirement-audit-2026-12-22.md)追踪到两条规则在第 282 步因近期收益转负而退出，但公式仍在归档。固定同一批留出轨迹，在四个世界模型版本中合用两式均改善了整体位置和速度误差。训练覆盖区域与范围外的效果明显不同。B、C、D 仅供组合的影子实验产生 4 个新候选，均未通过双窗验证。

[MountainCar 六次落选的影子复测](operator-rejection-audit-2026-12-22.md)识别出四条不同公式。五次跑满双窗均未过关，另一次在重拟合前收集到 58 步，余下六步也不足以满足现有增益判据。三条公式在 16 个独立回合中均略胜当时的活跃规则，却始终落后于入选末位。保留当前试用名额，优先检查同批已通过验证的规则为何退出。

[高频、高信用状态转移作为算子](learned-transition-operators-2026-12-22.md)已接入残差搜索和离散转移库，默认关闭。数值换位任务共 176 组，原搜索、每轮尝试 16 次和 125 次参数绑定时分别有 0、64、176 组全对。规划器选出离散动作顺序后，基于已见单步转移答对 384/384 个留出两步查询。MountainCar 有 6 个组合在发现窗口超过活跃规则，均因名额限制未进入正式试算。Flappy 暂无达标算子。两任务控制结果均未改变。

已完成[从预测残差到新规则的接线与消融](mechanism-diagnosis-l1-l2-2026-12-21.md#rule-birth)。给出中间关系示范和通用算子后，递归指针在两层组合题的新键上答对 384/384。五个真实对话训练窗口中，以路径优先组为参照，单独附加暂存试算使通过知识验证的规则总数从 376 增至 387，单独附加历史筛查则降至 353。各组最终获准改写预测的规则合计均为 5。完整方案平均净命中 +270.2，原增量评价 +271.2，保留原默认配置。

[规则复用与贡献追踪](rule-reuse-and-attribution-2026-12-22.md)已验证无直接投票权的规则能参与组合。间隔四题、只留一个备用位置时，排除仍有验证资格的重复定义，合成组合题从 0/384 恢复到 384/384。无中间示范仍为 0/384。保留功能默认关闭。落选复测使用本地 T5、T6 合成数据，真实对话尚待复测。Flappy 和 MountainCar 已完成三种子的单规则轨迹归因，未改变实际控制策略。

## 2026-12-21　文本预测与规则验证复测

原生指针完成[多条件提议与三层评价复测](mechanism-diagnosis-l1-l2-2026-12-21.md)。同一批 500 段开发对话、五个 40 段学习窗口下，相对三字上下文基线的平均净命中为旧评价 +108.6、增量评价 +271.2、条件评价 +271.6。独立留出的 200 段分别为 +31.6、+87.8、+87.6。下一轮优先使用 `evaluation="incremental"` 作对照，保留旧默认。条件评价继续验证能否从已有关系中学出适用范围。控制任务的影子复测只有一次可修正机会，暂不能推断控制收益。

以下复测取代下表中四类和五类路由的旧结论（净命中 +749、+671）。旧评测在短前缀上提前看了后文，部分故事验证样本和拟合样本重复。新版在每个位置只使用已读前缀，按编码后的整篇文档隔离规则拟合、验证和测试。每个体裁独立校准记忆可信度。两组均从内存中移除了神经输出头，保留冻结感知特征。

| 六组语料共 36,847 个有效预测位置 | 同组平铺 Top-1 → 分层 Top-1 | PPL | 净命中 |
| --- | --- | --- | --- |
| [四类路由](../results/structured_text/hierarchical_stage_causal.json) | 29.64% → 28.22% | 108.96 → 123.77 | −520 |
| [五类路由、低置信回退和实体记忆](../results/structured_text/entity_binding_causal.json) | 29.54% → 29.68% | 111.41 → 110.09 | +52 |

两组拟合位置分别为 266,050 和 241,298，按各自平铺对照判断。五类方案在四组语料上多命中，日常对话少 18 个，短句少 51 个。实体模块在 79 个被选中的位置命中 62 个，同前缀去掉该模块时对照得出改对 35 个、改错 6 个。路由仍有体裁和对话行为监督，实体识别与拒答依赖探针提供的模板。多跳验证的 4 个样本起点是已提取的三元组。

[逻辑与意图复测](../results/structured_text/logic_intent_causal.json)中，独立门控后的结果规则在逻辑全组合上将正确数从 6/16 提高到 12/16。CrossWOZ 四类意图采用关键词弱标签，169 个与训练不重合的去重窗口上，原始输入为 39.64%，冻结感知特征为 82.84%，结果规则未激活。单独的四体裁分类 A2 含 Wiki 训练样本，按有监督分类解释。

## 2026-12-19　规则生命周期、局部事件守卫与倍增多尺度闭环

详见 [rule-lifecycle-and-dyadic-multiscale-2026-12-19.md](rule-lifecycle-and-dyadic-multiscale-2026-12-19.md)。所有新机制严格任务无关、仅用真实经历、默认关闭 opt-in，且全量 `tests/test_arch*.py` **544 / 544 通过**。

| 模块 / 开关 | 状态 | 验证证据 |
| --- | --- | --- |
| 原生指针、规则提议与阶段搜索 | 已复测，可选启用 | [核心机制盘点](mechanism-audit-text-line-2026-12-21.md)与[合成和真实对话复测](mechanism-diagnosis-l1-l2-2026-12-21.md)。精确率仲裁保留了未见实体的联合匹配能力。多条件提议已经打通，当前桥接测试仍由调用方指定可读历史范围。 |
| 任务无关实体槽位绑定 `$X` + 双层关系事实库 + 多跳变量抽象规则 + 5 域分离与 OOD 不确定性门控（`core/arch/entity_binding.py` + `core/arch/hierarchical_stage.py` + `probes/entity_binding_and_ood_stage_probe.py`，零神经 logits） | ✅ 已落地并验证 | ① 新增 [entity_binding.py](../core/arch/entity_binding.py)（`SlotBindingMemory` / 双层 `RelationalFactKB`（事件内断言优先覆盖长程事实、纯 JSON 序列化）/ 变量抽象多跳 `RelationalRuleKB` / 因果 `TokenAnchorExtractor`（含疑问句与泛指指代过滤）/ `EntityGroundedPeer` 平等同行预测器与防幻觉拒答守卫），在 [hierarchical_stage.py](../core/arch/hierarchical_stage.py) 接入 Level-2 OOD 成本边际门控与带真实反馈守卫的实体特化优先权；单测 [test_entity_binding.py](../tests/test_entity_binding.py) 3/3 通过，核心全量回归 **120 / 120 通过**（4.5s）；② **完整 300k 字符 + 全量 5,012 篇 CrossWOZ 训练集事实归纳（严格零测试泄漏、零神经 `W_out` logits）**（[entity_binding_and_ood_stage_probe.json](../results/structured_text/entity_binding_and_ood_stage_probe.json)，240.3s）：从训练集纯因果归纳出 **`4,234` 条 `(实体, 关系)` 事实 / `1,910` 个实体**；盲测 **6 / 6 体裁 Top-1 全部严格胜过平铺全局基线**——6 域总计从 `28.30% / GeoPPL 122.9` 升至 **`30.12% (+1.82pp, +671 净命中) / GeoPPL 115.2 (-7.7 PPL)`**（刷新纯非神经纪录！），其中拆分独立宏观类后 `stories` 从 `4/17` 翻升至 **`12/17` 路由、盲测从 `-19 命中 / +28.1 PPL` 翻盘为 `+80 命中 / -6.9 PPL (27.22% / 156.7)`**，`simple` 路由 **`622/625 (99.5%) / -56.7 PPL`**，`tianji` **`-61.3 PPL (31.83% / 85.0)`**；零 OOD 窥探仅在 `dev_es` 标定的 OOD 边际门控精准截获 **`11/17 (64.7%)` 未见 `wiki_zhihu`**（`wiki` 均值边际 `1.658` 严格低于全部 5 个域内体裁 `2.78~6.52`），使 OOD 从 `-5 命中 / +91.4 PPL` 改善为 **`+41 命中 / +30.0 PPL`**；盲测 `EntityPeer` 触发 81 次精确率 **`63/81 = 77.8%`（净推翻改对 `35` vs 改错 `8`）**；多跳 `RelationalRuleKB` 纯 JSON 重载后在 100% 未见中文实体链上达 **`4/4 (100.0%)`**；③ 零 `W_out` 实录续写：`八达岭长城` 电话精准输出 **`010-69121383。`**，未见新实体 `星辰湖` 事件内声明精准召回 **`云海区星光路88号。`** 并在后续自发追问游玩时间时自动触发 **`暂未查到相关信息。`** 拒答防幻觉，无地址 `星辰湖` 立即触发 **`暂未查到相关信息。`**；同时诚实记录一处可继续打磨的细节：当同一实体在 5,012 篇训练语料中存在多种地址表述变体（如 `八达岭长城` 既有「延庆县京藏高速…」又有「延庆区八达岭特区…」）时，单一众数字面占比偏低会令特化阈值未锁死，后续做「多表述归并/Top-k 等价变体匹配」即可彻底解决 |
| 分层多阶段接力与作用域隔离记忆（`core/arch/hierarchical_stage.py`：`ScopedEpisodeMemory` + `HierarchicalStageController` + `probes/hierarchical_stage_text_probe.py`，零神经 logits） | ✅ 已落地并验证 | ① 落地「**阶段完成即向上交接、预测并进入下一阶段**（仅当顶层进入终结阶段才结束）」通用机制：[hierarchical_stage.py](../core/arch/hierarchical_stage.py)，单测 [test_hierarchical_stage.py](../tests/test_hierarchical_stage.py) 2/2 通过，核心全量回归 **117 / 117 通过**；② 完整 300k 字符（4×75k，与平铺臂严格同预算、零 `W_out` 神经 logits、L2/L1 全部仅用因果前缀由统一 `build_search_system` 实时预测）6 域盲测 A/B（[hierarchical_stage_text_probe.json](../results/structured_text/hierarchical_stage_text_probe.json)，423s）：6 域总计从平铺全局 `Top-1 28.18% / GeoPPL 125.7` 提升至 **`Top-1 30.21% (+2.03pp, +749 净命中) / GeoPPL 118.8 (-6.9 PPL)`**，其中 `tianji_etiquette` **`27.89% (PPL 135.6) → 33.02% (PPL 72.7, +307 命中, -62.9 PPL)`**、`simple_sentences` **`13.62% (PPL 278.2) → 21.95% (PPL 218.1, +445 命中, -60.1 PPL)`**、`c3_daily` `22.91% → 23.58% (+42 命中)`；③ 零 `W_out` 实录多阶段续写：`CrossWOZ`（smoke 与 full）分别展示 `Info_Phone_Price → Close_Dialogue("不用客气。") → terminal_stage_completed` 干净收尾与 `Address → Info → Address` 阶段内严格受控续写（`prior: 0`）；`tianji` 全程留在酒桌礼仪域、彻底消除 CrossWOZ 串台；同时诚实暴露三大下一步明确缺口：① 合并 `stories` 与 `simple` 为同一宏观类导致 300 字故事被短句重心拉偏（仅 4/17 路由正确），需拆成独立宏观类；② 纯未见 OOD `wiki_zhihu` 缺少低置信退回全局长程记忆的 OOD 门控；③ 对话虽紧扣「地址」阶段但把「八达岭长城」张冠李戴为「北京欢乐谷/天坛路」，直接印证下一核心缺口为**实体槽位与变量绑定（`$X`）** |
| 统一单底座中文多策略/终止决策 + 纯非神经本体扩展律验证（`probes/unified_text_planning_and_rule_scaling_probe.py`，全程零神经 logits） | ✅ 已完成并验证 | 完整报告：[unified_text_planning_and_rule_scaling_probe.json](../results/structured_text/unified_text_planning_and_rule_scaling_probe.json)（338.7s）。① **Part A（统一 `build_search_system` + 纯感知 `NeuralPerceptualEncoder`，剥离 `W_out` 零神经 logits）**：**A1 真实 `CrossWOZ` 6 类响应策略与显式终止盲测（270 句，随机 16.7%）**从裸字符 `38.9%` 跃升至 **`83.0% (+44.1pp)`**，显式对话终止 **`Close_Dialogue F1 = 95.7%`（`P=93.6%, R=97.8%`）**；**A2 无前导 0 实句 4 体裁（含 100% 未见 OOD `wiki_zhihu_prose`）**从 `56.7%` 跃升至 **`93.3% (+36.7pp)`**，其中 **100% 未见 OOD `wiki_zhihu` 召回率达 `100.0%`**；② **Part B（冻结感知特征适配器，仅扩容纯非神经 `StandaloneRuleKB + EpisodeMemory`，零神经输出头）**：`50k (k64)` → `150k (k192+3gram)` → `300k (+32.3万长程经历短语)` 在全部 6 类盲测体裁呈单调扩展：6 域均值 **`Top-1 22.92% → 23.84% → 28.49%`、`GeoMean PPL 210.1 → 165.3 → 122.7`**，其中 `crosswoz` 达 **`53.75% / PPL 12.8`（规则覆盖 `88.8%`）**、`tianji` **`17.90% → 28.44%`**、`simple` **`9.30% → 19.25%`**、未见 OOD `wiki_zhihu` PPL **`674.3 → 472.7`**；零 `W_out` 开放续写中 `CrossWOZ` 靠 50/60 字显式规则自然续出「`地址是在哪里？…好的，谢谢你了。不客气！祝您生活愉快`」，同时诚实暴露了长程经历短语未按阶段/体裁状态隔离导致「小猫钓鱼→游玩时长/全聚德」串台的具体改进点 |
| 统一单底座整改（`build_search_system` + 可插拔纯感知 `NeuralPerceptualEncoder` + opt-in `outcome_rule_kb`） | ✅ 已落地并全量零回归验证 | ① [factory.py](../core/arch/factory.py) 开放 `encoder` 与 `outcome_rule_kb`（默认关闭，100% 兼容旧调用），修复 [loop.py](../core/arch/loop.py#L467-L505) 节点电路未走 `encoder` 维度的隐藏 Bug；② [input_adapter.py](../core/arch/input_adapter.py) 将神经网络严格隔离为只提取感知特征的外部 `Encoder`（剥离 `W_out`、零神经 logits、无监督 PCA）；③ [peer_knowledge.py](../core/arch/peer_knowledge.py) 的 `OutcomeRuleHead` 采用**按唯一状态分组 + 60%拟合/20%选规则/20%零接触门控三分法**消除自检选择偏差；全量核心回归 **115 / 115 通过**；④ **原版旧任务零回归确认**（`probes.architecture_cross_task_regression`，3 种子 × 20 局，[old_task_zero_regression_check.json](../results/structured_text/old_task_zero_regression_check.json)）：`cartpole_lag2` **`449.5 / 500`（`[348.5, 500.0, 500.0]`）**、`pendulum` **`400.0 / 400`（3/3 满帧）**；⑤ **新世界实测**（[unified_base_verification_probe.json](../results/structured_text/unified_base_verification_probe.json)）：`Flappy` 4 轮 **`437.8 / 600`**、多层非线性逻辑 **`38.3% → 83.3% (+45.0pp, 26 条显式规则)`**、无前导 0 实句中文 `CrossWOZ` 4 域盲测从 `45.0%` 跃升至 **`86.7%`（`+41.7pp`，`outcome_rule_kb` 自动识别连续 PCA 无需粗分箱 `kb_active=False`，严格 `86.7%` 零倒退！）** |
| 神经解耦平等仲裁（`PeerEvidenceArbiter` + `StandaloneRuleKB`）+ 6×4 架构独立性诊断 + 双向分层规划（`BidirectionalPeerPlanner`）+ Route A 对照 | ✅ 已落地并全量验证 | ① **[peer_knowledge.py](../core/arch/peer_knowledge.py)** 实现独立于 `L_NN` 残差的显式规则库（零反例永不淘汰、**模糊态条件分裂 `include_ambiguous_seeds`**、纯 JSON 序列化）、无神经依赖经历库与平等证据仲裁器（替代 `g(H_NN)`），单测 `test_peer_knowledge` 4/4 通过；**6 组 × 4 领域独立性诊断**（[architecture_independence_diagnostic.json](../results/structured_text/architecture_independence_diagnostic.json)）：NN 高自信犯错救援率从旧 `g(H_NN)` 的 **`26.2% / 18.3% / 0.0% / 0.0%`** 跃升至 **`72.5% / 100.0% / 100.0% / 100.0%`**；纯 JSON 规则库零重训跨架构迁至 `4.22M 1×tanh`（`+3.93%`）或全新随机 NN（关联 `99.2%` / 逻辑 `92.4%` / CartPole **`200.0/200`**）；内化保留后递归组合在 CartPole 靠模糊中心态分裂使存活从 `19.1` 跃升至 **`199.9 / 200`**；② **[peer_planner.py](../core/arch/peer_planner.py)** 实现目标反推需求 + 状态正搜相遇双向规划（[bidirectional_peer_planning_probe.json](../results/structured_text/bidirectional_peer_planning_probe.json)）：6 步分支图提速 **3.71×**、断桥零重训绕行；**真实 `DelayedCartPole` 零教师标签纯自监督转移 + 目标反推**在执行器反转 + 高自信旧 NN 下实现 **`199.7 / 200`** 闭环控杆（旧 NN 仅 `9.3`），JSON 重载换随机 NN 仍 **`199.7 / 200`（相遇率 `100%`）**；③ 同步完成的 Route A 神经高层规划（[route_a_topdown_planning_probe.json](../results/structured_text/route_a_topdown_planning_probe.json)）：Arm C 达 `test PPL 2.71 / LR>=25 1.47 (+1,251 命中)`，同时证实纯神经向量规划翻转率偏低（Arm B 仅 `2.1%`）；全量核心单测 **62 / 62 通过** |
| P0/P1 四项严谨性审计修复 + 2×2 正交消融复核（`<UNK>` 深层状态一致性、规则评测同位对齐、`ContextFeatureModel` 9 域均衡采样、规则蒸馏 vs KL 回放独立消融） | ✅ 已全部修复并复核 | ① **P0-2（`<UNK>` 整文/逐字状态一致与零未来依赖）**：[memory_tree_qkv.py](../core/arch/memory_tree_qkv.py) 与 [memory_tree_gpu.py](../core/arch/memory_tree_gpu.py) 保留全位置深叶更新，仅在 loss/grad/输出掩码 `tgt==0`；回归 **55 / 55 通过**（含 `<UNK>` 整文 vs 逐字一致 `<1e-11`、零未来 `<UNK>` 依赖与 CPU/GPU 精确对齐）；② **P1-3（9 域均衡上下文采样）**：修复后重评 `5.79M 4× SiLU`，`+Full` 从失衡倒退全面翻正：`tianji` **`11.74 → 10.95`**、`simple` **`32.42 → 31.13`**、`stories` **`37.86 → 36.78`**，100% 未见 OOD `wiki_zhihu_prose` **`+Full` 历史首次跌破 80 达 `79.52`**（纯主干 `99.77` / `+Copy16 82.02`）；③ **P0-1（严格对齐 `27,559` 预测位）+ P1-5（7 臂 2×2 正交消融，[coevolution_d256_13m_probe.py](../probes/coevolution_d256_13m_probe.py)）**：清除篇间 217 个 `0 -> doc_start` 伪转移后，Arm 1 跃升至 **`116.37 (21.21%, +230)`**，Arm 4 第 2 轮规则由假性回抬转为 **PPL 与 Top-1 双严格改善（`110.11 → 108.30 / 21.76%`, 相对 C1 净增 `+79` 命中，Top-1 反超朴素微调 `21.75%`！）** 且新晋升 `pair_folded(sig_sem_state, sig_sem_state_lag1)` 与 `pair_folded(sig_sem_mem, sig_sem_state_lag1)` 等时序规则；2×2 独立消融清晰拆分防遗忘贡献：`NaiveFT (+0.05102)` → `仅KL回放 (+0.01238, 降4.1×)` / **`仅规则软蒸馏无回放 (+0.01586, 单独降3.2×！)`** → **`规则软蒸馏+KL回放 (+0.00237, 降21.5×，超纯回放5.2×协同！)`**，详见 [memory-tree-neuro-symbolic-progress-2026-12-20.md](memory-tree-neuro-symbolic-progress-2026-12-20.md) |
| `MemoryTreeQKV` opt-in `4× SiLU FFN` 架构升级 + 语料 BOM/章节清洗严格同条件 A/B 验证（`5.79M`，`probes/scale_12m_d256_gpu_probe.py --ff-mult 4 --ff-act silu`） | ✅ 已落地并 6/6 全面破纪录 | ① 在 [memory_tree_qkv.py](../core/arch/memory_tree_qkv.py) 与 [memory_tree_gpu.py](../core/arch/memory_tree_gpu.py) 新增 opt-in `ff_mult` 与 `ff_act="silu"`（默认 `1 / "tanh"` 零行为变化；CPU 批/文档数值梯度 `<1e-5`、GPU `4× SiLU` 精确对齐 `<1e-4`；回归 **53 / 53 通过**），并修复小说语料 `\ufeff` BOM 与章节标题泄漏；② 与 `1× tanh (4.22M)` 在**完全相同 12.15M 语料 / `dim=256, 8头, 4跳, V=3,840` / 5 轮**下同条件 A/B：`5.79M`（23.17 MB 权重）GPU 吞吐仍高达 **`47,881 tok/s`**（仅多 1.8 分钟），`dev_es` 降至 **`10.44 / Top-1 51.95%`**（vs `1× tanh 12.53 / 49.28%`），保存 69.6 MB 模型包 `deep_tree_d256_ff4_silu_13m_model.pkl`；③ **6 / 6 留出盲测话题全面刷新历史极值**：`crosswoz` 纯主干破 3 达 **`2.96 (73.19%)`** / `+Full 2.86`、`c3` 纯主干破 30 达 **`28.68 (34.64%)`** / `+Full 26.24`、`stories` 纯 **`51.92`** / `+Copy16` **`36.65 (32.75%)`**、`tianji` 纯 **`11.79 (49.16%)`** / `+Copy16` **`11.23 (49.90%)`**、`simple` 纯 **`31.83`（同 V2560 位 `30.78`）**、**100% 未见 OOD `wiki_zhihu_prose` 纯主干历史首次破百达 `99.85 (22.98%)`（同 V2560 位 `92.05`），`+Copy16` 达 `82.09 (24.90%)` / `+Full 82.02`**；64 字续写彻底消除 BOM/章节号残渣，买菜与故事不再串台，详见 [memory-tree-neuro-symbolic-progress-2026-12-20.md](memory-tree-neuro-symbolic-progress-2026-12-20.md) |
| 4.22M `d256_13M` 底座上的两轮快慢双向共进化与跨文件 OOD 迁移验证（`probes/coevolution_d256_13m_probe.py`） | ✅ 已完成并保存模型包 | 在 1215 万字训出的强底座 `deep_tree_d256_13m_model.pkl`（未见 `wiki_qa` 起点即 `124.99 / 20.43%`、原 5 话题均值 `7.30 / 58.41%`）上跑完 5 臂零泄漏对照（56k 拟合 / 24k 双折验 / 28k 盲测，保存内化包 `deep_tree_d256_13m_coevo_c1_model.pkl`）：① **Arm 1 第 1 轮外挂规则**晋升 12 条（含 `sig_sem_mem/state/uncert/abstain/shift/topic` 与跨模态组合），将 `wiki_qa` 降至 `119.78 (20.87%, +167 命中)`；② **Arm 2 朴素微调（无规则无回放）**虽到 `wiki_qa 105.61`，但原 5 话题全线遗忘（均值 `7.30 -> 7.69`，`ΔNLL=+0.05114`，`simple` 暴跌 `-5.07pp`、`c3 -3.29pp`）；③ **Arm 3 第 1 轮规则内化纯主干（63.1s GPU、推理零外挂表！）**达成帕累托最优：`wiki_qa` 降至 **`109.93 (21.47%, +289 命中)`**，跨文件完全未见 `ood_wiki_prose`（`wiki_test_100k.txt`）同步改善 **`112.38 -> 102.78 (22.03%)`**，且将 5 原话题遗忘压低 **24.6×**（`7.30 -> 7.32`，`ΔNLL=+0.00208`），并在 **3/5 原域产生正向反向迁移**（`c3 35.67->35.38`、`stories 60.59->58.81`、`simple 36.46->36.45`）；④ **Arm 4 第 2 轮规则发现**自动淘汰全部粗校准规则（`uncert/abstain/topic`）并自动抬高熵门控阈值（`0.0 -> 1.0`），新晋升 `class_offset_1` 与 `offset_scan_0/class_offset_0 × sig_sem_state` 等细粒度跨模态规则，但在 4.22M 已强校准底座 + 56k 小样本 `V=3,840` 下外挂残差收益已缩至 `~0.01`（盲测 Top-1 微增 `21.47%->21.54% (+355)`，PPL 因小样本方差微抬 `109.93->110.91`），清晰印证**强主干 56k 快速适应下「第 1 轮规则内化纯主干」已达零外挂最优甜点** |
| 1215 万字干净中文零泄漏扩容 + 正则化 `dim=256` 4.22M 三层记忆树 GPU 训练（opt-in `dropout` + GPU 全局 L2 裁剪 + step `warmup` + 低内存 `lightweight` 预处理，`probes/scale_12m_d256_gpu_probe.py`） | ✅ 已落地并大幅刷新全纪录 | ① 在 [memory_tree_qkv.py](../core/arch/memory_tree_qkv.py) 与 [memory_tree_gpu.py](../core/arch/memory_tree_gpu.py) 新增 opt-in 残差/FFN 倒置 `dropout`（推理严格关闭、数值梯度 `<1e-5`）、GPU 零同步精确全局 L2 梯度范数裁剪（紧裁剪 CPU/GPU `_m` 误差 `<1e-5`）、step 级线性 `warmup_steps` 与低内存 `lightweight=True` 预处理（106k 文档主存省 ~10×），全量回归 **52 / 52 通过**；② 构建 **106,746 篇 / 12,147,435 净字符** 干净现代中文语料（严格断言与全部 6 个留出盲测集及验证集 **0 重叠**，`wiki_zhihu_prose` 仍为 0 训练字纯 OOD；`vocab=3,840` 覆盖 `99.756%`，`4.22M` 参数 / `16.86 MB` 权重，唯一字/参数比升至 **`2.88×`**），RX 9070 XT 实测 **`52,346 tok/s`**（5 轮共 **19.3 分钟**，`dev_es PPL` 5 轮单调无反弹 `19.55 -> 15.75 -> 14.11 -> 12.92 -> 12.53 / Top-1 49.28%`），保存 50.7 MB 模型包 `results/structured_text/deep_tree_d256_13m_model.pkl`；③ **6 话题零泄漏盲测全面碾压旧 134 MB `9M RC-v2` 与过拟合 `d256_1.68M`**：`crosswoz` 纯主干 **`3.40 (70.67%)`** / `+Full` **`3.17`**、`c3_daily` 纯 **`33.96`** / `+Full` **`29.88`**、`stories`（0 倍过采样）纯 **`60.59`（同 V2560 位 `57.60` vs 过拟合 `210.80`）** / `+Copy16` **`41.16 (31.60%)`**、`tianji` 纯 **`14.77 (45.71%)`** / `+Copy16` **`13.88 (46.61%)`**、`simple` 同 V2560 位 **`37.28`**，**100% 未见 OOD `wiki_zhihu_prose` 纯主干暴降近半至 `112.38 (21.50%)`（同 V2560 位 `102.53` vs `d128 207.92` / 过拟合 `d256 382.60`），`+Copy16` 历史首次打入两位数 `89.72 (23.93%)`（`+Full 89.63`）**；④ 实录续写暴露两处可继续打磨的清晰细节：部分小说 `.txt` 残留 UTF-8 BOM `\ufeff` 与章节号（`第五章`），以及 4.2M 字符级模型自由采样时少见主题（如小学故事仅占 0.1%）仍偶有跨句串台 |
| 两轮快慢双向共进化：验证规则内化回主干 + 第二波深层规则发现（`MemoryTreeQKV` 软目标 GPU 蒸馏 + `internalize_verified_rules` + `probes/coevolution_rule_internalization_probe.py`） | ✅ 已落地并验证（默认关闭） | ① 在 [memory_tree_qkv.py](../core/arch/memory_tree_qkv.py) 与 [memory_tree_gpu.py](../core/arch/memory_tree_gpu.py) 新增 opt-in `teacher_probs_list / teacher_weights`（含指针与非指针统一软目标 GPU 核 `mt_vocab_softmax_soft_ce`，数值梯度 `0.00e+00`、CPU/GPU 梯度差 `1.0e-7`），并在 [semantic_feature_bridge.py](../core/arch/semantic_feature_bridge.py) 新增 `internalize_verified_rules`（验证规则软蒸馏 + 旧域冻结 KL 锚定回放），全量回归 **50 / 50 通过**；② **未见 `wiki_zhihu` 适配 + 原有 5 话题灾难性遗忘五臂对照**（起点 `1.29M DeepTree 9ep`：`wiki PPL 347.58 / 11.74%`，5 原话题均值 `11.35 / 51.43%`）：**朴素微调（无规则无回放）**虽压到 `wiki 175.84 (15.06%)`，但 5 原话题发生灾难性遗忘（均值 `11.35 -> 15.03`，`ΔNLL=+0.28017`，Top-1 暴跌 `-6.87pp`）；**第 1 轮规则内化纯主干（46.4s GPU、推理零外挂规则表！）**将 `wiki` 砸到 **`196.13 (14.49%, +721 命中)`**（大幅超越外挂规则 `259.27`），同时把 5 原话题遗忘压缩 **29×**（均值 `11.46 / 51.10%`，`ΔNLL=+0.00965`），且在长篇 `stories` 上产生**正向反向迁移（`65.01 -> 58.65`, `-6.36 PPL`）**；**第 2 轮在内化主干上重跑规则发现**自动淘汰已内化的粗校准规则、转而新晋升 **`sig_sem_mem` / `sig_sem_state_lag1` / `pair_folded(sig_sem_mem, sig_sem_state)`** 等更深层记忆与高阶语法规则，将 `wiki` 再推至 **`PPL 185.57 / Top-1 15.33% (+974 命中)`**（Top-1 反超灾难性遗忘的朴素微调 `15.06%`） |
| 神经-符号闭环 v2：残差驱动概念分裂 + 因果熵门控规则干预（`core/arch/semantic_feature_bridge.py` + `core/arch/feature_factors.py` + `probes/neuro_symbolic_v2_closed_loop_probe.py`） | ✅ 已落地并验证（默认关闭） | ① 新增 `SemanticBridgeConfig(residual_guided_split=True)`（从粗概念出发，按 `count × mean_nll` 误差质量逐轮误差加权分裂高误差概念桶，严格仅在 `fit_docs` 上拟合，推理 `<1e-6` 零泄漏）与 `apply_gated_factors` / `tune_entropy_gate`（按冻结主干香农熵自动开关规则干预），单测 **49 / 49 通过**；② **Part 1 未见 `wiki_zhihu` 零重训适配**：熵门控自动选 `scale=0, res=1.0` 满幅放行零误伤，`v2_Combined_ResSplit+Gate` 达 **`PPL 259.27 / Top-1 13.76%（+557 命中，超 v1 +551）`**；③ **Part 2 打乱均衡多话题验证 → 6 域盲测（全面治住 v1 漂移！）**：熵门控自动选中 `threshold=2.5, scale=3.5`，相对 `v1_Combined_Ungated` 实现 **6/6 话题 Top-1 全部转非负（总净命中从 `-346` 翻盘至 `+303`，净摆幅 `+649`！）** 且 **5/5 训练域 PPL 全部严格变好**——`crosswoz` **`5.96->5.86 (+102 vs v1 -161)`**、`c3` **`42.30->40.33 (+65 vs +3)`**、`stories` **`65.66->65.59 (+4 vs -23)`**、`tianji` **`23.50->23.22 (+0 vs -107)`**、`simple` **`64.87->43.86 (+129 vs +4)`**，未见 OOD `wiki_zhihu` NLL 漂移骤降 **4.4×**（`-0.0324 -> -0.0073`）且命中由 `-62` 转正 **`+3`**；零表层字面的 `v2_SemOnly_ResSplit+Gate`（仅 9 条神经概念规则）同样在 5/5 训练域严格提分（`stories 65.43`、`simple 43.73 / +388 命中`） |
| 神经-符号语义特征桥接 + 规则拟合 62× OpenCL GPU 加速（`core/arch/semantic_feature_bridge.py` + `core/arch/feature_factors_gpu.py` + `probes/neuro_symbolic_rule_bridge_probe.py`） | ✅ 已落地并验证（默认关闭） | ① 新增 `MemoryTreeQKV.extract_document_signals`（严格因果抽取 `s_final / prev_passage / retrieved_mem / base_entropy / tree_shift / abstain_mass`）、无监督球面 k-means++ 概念量化器 `SemanticSignalBridge` 及 `FeatureProfiler` 通用 `"external_signal"` 原语（零未来泄漏 `<1e-6`，单测 **48 / 48 通过**）；② 为 `SparseFeatureFactorHead` 与 `joint_fit_factors` 落地向量化 `reduceat` + 全 GPU 零原子 OpenCL 核（含 GPU 泊松经验贝叶斯 `support_shrinkage`）：10 规则 `56k × 2,560` 联合拟合从 `42.59s` 压至 **`0.687s`（62.0×，相对原 `np.add.at` 超 150×，CPU/GPU 权重误差 `9.31e-8`）**；③ **冻结 `1.29M DeepTree 9ep`（零重训）真实中文 A/B 验证**：零标签聚出清晰语义与话题概念（如 `wiki_zhihu` 年份数字/修饰语/英文词内/体育记忆，多话题酒店/餐馆/祝寿/酒桌/职场/日常 6 细分主题）；**Part 1 未见 `wiki_zhihu` 零重训领域适配大胜**：裸底座 `PPL 352.86 (11.65%)` → 纯字面规则 `263.63 (+0.29152, +518命中)` → 纯神经语义规则（桶数小 **21×**）`273.28 (+0.25560, +365命中)`（单条 5 桶 `sig_sem_uncert`/`sig_sem_shift` 与 33 桶 `sig_sem_state` 均超所有字面规则）→ **神经-符号联合规则（自动晋升 `offset_scan_0 × sig_sem_state`、`class_offset_0 × sig_sem_state` 等跨模态组合）达 `PPL 256.46 (+0.31913, -96.4 PPL, Top-1 13.74% / +551命中)`**，实录将「男女合办的赛→`场`」纠为「`事`」（`Δlogit=+5.86`）；**Part 2 已收敛多话题底座**暴露两点诚实边界：`dev_es` 未打乱导致 `val2` 偏斜向短句 `simple_sentences`（`64.87->45.10`），且在已收敛高置信同分布域上叠 12 条无熵门控加法残差表会轻度漂移（`stories/wiki` 回退 `-0.02~-0.03` NLL），后续需接残差驱动概念按需分裂 + 置信/熵门控约束 |
| `MemoryTreeQKV` 全驻留 OpenCL GPU 训练器（`core/arch/memory_tree_gpu.py` + `fit_documents(..., use_gpu=True)`） | ✅ 已落地并验证（默认关闭） | 零依赖原生 OpenCL 批打包驻留训练器：将变长文档打成零跨篇隔离连续张量 `(S, L, d)` / `(N, d)`，含寄存器级 Flash 统一树注意力（Prior Passages + Level-2 Sections + Local/Prev Leaves + Null）、**两层树叶指针（`enable_pointer=True`）**、零原子操作确定性 KV 反向、`mt_layernorm`、`prev_link`、`deep_local_layers` 与全 GPU AdamW。**11/11 特性组合（含指针）前向 loss 与全部梯度与 CPU 精度对齐至 `~1e-7`**。**AMD RX 9070 XT（`gfx1201`）实测**：无指针 320 字长文 **`97,748 tok/s`**、混合短/中长文 **`65,205–99,023 tok/s`**（快于优化 12 线程 CPU **8.2–10.1×**）；开满指针 + 全特性真实 45,749 篇语料（`dps=32`）实测 **`32,816 tok/s`**（**50.0s/轮**，比 12 线程 CPU 的 251s/轮快 **5.0×**） |
| 1.29M `DeepTree` 9 轮收敛（GPU 续训 7–9 轮，**6/6 话题全胜旧 9M 全栈**，`probes/deep_tree_backbone_continue_gpu_probe.py`） | ✅ 已完成并保存模型包 | ① 接续第 6 轮（`dev PPL=20.62`）以单调降温 LR（`0.00030 -> 0.00020 -> 0.00010`）在 RX 9070 XT GPU 上续训 3 轮仅用 **150.7s**（`50s/轮`），`dev PPL` 稳步续降至 **`17.61`（Top-1 `44.05%`）**，保存 15.5 MB 模型包 `results/structured_text/deep_tree_backbone_multitopic_9ep_model.pkl`；② **6 话题盲测以 1/7 参数（1.29M vs ~9M）实现 6/6 全面反超旧 134 MB `RC-v2` 全栈**：`crosswoz` **`4.69 vs 4.72`**、`c3_daily` **`34.25 (33.66%) vs 37.38 (32.73%)`**、`stories` **`47.71 (31.31%) vs 56.89 (29.30%)`**（仅 +Copy16 无 n-gram 即达 `50.10`）、`tianji` **`17.83 (44.46%) vs 18.60 (43.67%)`**、`simple` **`35.23 (36.98%) vs 38.02 (35.51%)`**、**0 训练字未见 OOD `wiki_zhihu`** **`150.58 (19.35%) vs 177.81 (18.33%)`**（纯主干 `207.92 vs 8M RC 428.50`，超 2 倍优势），且纯 1.29M 主干在 5/6 话题上已直接击败 8M 纯 RC |
| `dim=256` 3.56M `DeepTree` 扩容探针 + GPU 动态 `max_tokens_per_step` 组批（`probes/deep_tree_d256_gpu_probe.py`） | ✅ 已完成并验证规律 | ① 新增 `max_tokens_per_step` 动态组批与紧致显存预分配，RX 9070 XT 实测 `dim=256, 8头, 4跳`（3.56M 参数 / 14.24 MB 权重）稳定 **`44,995 tok/s`**（**37.2s/轮**，10 轮仅 6.2 分钟），实证宽度翻倍的 µP 学习率缩放律（`lr=0.0018` 无预热触发 tanh 饱和锁死在 `PPL 414`，改用预热 `0.00060->0.00085->0.00010` 后首轮即降至 `dev PPL 31.08`，第 7 轮早停峰值 **`dev PPL 16.00 / Top-1 46.80%`**，保存 42.8 MB 包 `deep_tree_d256_multitopic_10ep_model.pkl`）；② **4/4 同分布话题刷新历史纪录**：`crosswoz` 纯主干即 **`4.60`**（+Ctx+Copy **`4.07 / 67.87%`**）、`c3` **`33.44 / 33.80%`**、`tianji` **`16.72 / 45.06%`**、`simple` **`32.46 / 37.02%`**，敬酒与订店续写显著更顺；③ **同时精准暴露数据/参数比过拟合规律**：168 万字配 3.56M 参数仅 `0.47 tok/param` 且无 dropout、`stories` 仅 3.5 万不重复字每轮重复 9× 导致 logits 过度尖锐，在少样本 `stories`（`84.80 vs d128 47.71`）与未见 OOD `wiki_zhihu`（`202.69 vs d128 150.58`）上显著过拟合回退——**结论：165 万字语料下 `1.29M (dim=128) 9ep` 为综合泛化最优模型，进一步扩容需同步扩充不重复语料规模与正则（dropout / 温度校准）** |
| `EventScenes._carry_supported`（跨版本保留结构、零信用继承） | ✅ 已落地 | Flappy 重拟合后保留已支持结构并重新参与前瞻竞争，不继承旧票数 |
| `RuleQuickScreen` 按局等权投票 + `world_rule_opportunity_windows` + 重拟合零信用续泊 | ✅ 已落地（默认关闭） | 消除同局帧堆票，重拟合时立即退休旧 revision 候选并零信用携带守卫语法等待新机会；单测验证跨重拟合后可凭新经历唤醒晋升（9 轮×384 步 Flappy 单轮过管仅 1–2 次仍待更长周期晋升，DelayedCartPole 正常晋升） |
| `active_inquiry_explore` + `active_inquiry_budget`（控制变量主动试探） | ✅ 已落地（默认关闭） | 训练期安全状态每局有界试探未决竞争对手；Flappy `118701` 71% 未决对手收敛，`22101` 单侧偏置消除 |
| `EventRiskGuard` + 4 步倍增多跳组合束搜索 + 阶段内干净 1 步映射（`event_rule_dyadic_preview`） | ✅ 已落地（默认关闭） | 剔除跨阶段跳变离群帧后 16 步误差 `0.0196 -> 9e-8`；`A ∧ ¬B` 缝隙安全帧 0/94 误报；H1 跨 53 次撞管 0 反例 |
| 轮间不重叠双窗口控制审核闭环（`event_rule_online_review` + 保守 `allow_horizon_complete`） | ✅ 已落地（默认关闭） | **Flappy 3/3 种子全部正式双窗闭环授权（`final=True`）**：`18701: 182.3->522.7`，`22101: 110.6->520.0`（R3–R9 连过 7 轮），`118701: 111.0->996.2`（中位 `1200`、13/24 局满帧），3 种子 72 局留出均值 **`134.62 -> 679.63`（5.05×）**；DelayedCartPole 2 种子 0 误授权、0 退化 |
| `StageBridge.dyadic_view`（`stage_dyadic_view` 并行只读倍增阶段视图） | ✅ 已落地（默认关闭） | Flappy 冻结 72 局 27/27 及 1200 帧满局 28/28 逐帧精准对齐过管切换且 0 误报；训练流 `18701/22101` 正式留出准入 `dyadic_break`；DelayedCartPole 0 误断点 |
| Flappy 全机制逐例实录诊断（`probes/flappy_mechanism_capture.py`） | ✅ 已完成 | 两个种子均跑出 1200 帧满局（均值 540.3 / 515.3 帧，均过 5.5–5.8 根管），完整捕获物理干净映射（16 步误差 `0.0196 -> 9e-8`）、H1 零反例、H2 演化与 `A ∧ ¬B` 零风险穿管、主动控制变量劈分对手、QuickScreen 休眠唤醒、46 步多跳“先落再拉/先爬再滑”长程挽救，以及 1200 帧长局 14/14 逐帧精准过管阶段切分 |
| 5000 步连续实机流配对质量验证（`probes/online_stream_closed_loop_compare.py`） | ✅ 已完成 | 首轮（`pairs=6`）Flappy 72 局留出 **`468.58 -> 878.70`（1.88×，满 2000 帧 0 -> 11/72，`s=1` 达 `1424.71` / 41.7% 满帧）**；二轮修复持续流评测隔离 + `pairs=12`（48 独立世界/次，确定性 4 线程加速）后 Flappy 3/3 种子全部学出完整对称撞管规则并准入 `dyadic_view`，`r5–r10` 升至 **`640.9 -> 754.2`**（获批轮达 `1630.4 / 1710.4`），24 局留出 **`448.7 -> 803.9`（1.79×，`s=2` 达 `1106.5`）**；`r10` 3/3 种子两窗合并净增益达 **`+548 ~ +793`** 帧（实验臂折合 `1100–1742` 帧），全部 1/2 窗大胜、仅因非同世界高方差（`SE=205–296`）双窗同时过 `t>=2` 统计功效受限而末轮未批；`cartpole_lag2` 两轮 2/2 种子严格 `+0.00` 零回归、`0` 误批（二轮 `s=1` 满 500 帧 100%） |
| 结构化文本无监督符号等价类 + 自发现锚点 + 条件残差发现（`probes/structured_text_ablation_probe.py`） | ✅ 已落地并验证（默认关闭） | 新增 `discover_symbol_classes` / `symbol_class_offset`、`discover_anchor_tokens` / `anchor_distance` / `anchor_slot`（严格因果）、向量化条件残差打分与 `joint_fit_factors`；T0–T6 全级无监督精准聚出词性类（零标签），T2 留出组合 NLL `1.3713 -> 1.3233`，T6 留出组合 `0.8525 -> 0.7510`（Top-1 `54.0% -> 59.0%`），**变长跨句共享主语 T6b 留出组合 `1.0859 -> 0.9295`（语法合法率 `100.0%`、跨句主语复制 `125/125 = 100.0%`，3/3 种子复现）** |
| 内容无关指针-生成器上下文复制头（`core/arch/context_copy.py` + `probes/wiki_zhihu_text_probe.py`） | ✅ 已落地并验证（默认关闭） | `ContextCopyHead`（多阶后缀匹配复制 + 自发现锚点槽位复制，精确 1D 凹 EM + 贝叶斯收缩，仅十余个标量参数，严格因果+两折验证晋升）；回归 **110 / 110 通过**；零样本未见实体变长跨句复制（`{赵,钱,孙,李}` 训练 0 次）达 **≥98%**、未见 KV 检索 **100%**；**真实 `wiki_zhihu`（`corpus_full.txt` 200k 训 / 25k 测，`vocab=1024`）仅 16.2s 拟合 16 个标量即把 PPL 从 `119.98` 砸到 `90.37`（NLL `4.7873 -> 4.5039`, Top-1 `17.78% -> 21.82%`, Top-5 `37.66% -> 42.79%`）**，远超全局 n-gram `shallow_context`（PPL `110.17`）并自动学出单调阶梯权重 `o4(0.445) > o3(0.170) > o2(0.121) > o1(0.032)` |
| 真实中文文本规则发现与小样本泛化修复（`feature_proposal.py` + `feature_factors.py` + `probes/real_zh_v1_rule_fix_audit.py`） | ✅ 已落地并验证（默认关闭） | ① 条件残差打分改用对称伪计数并与匹配 1-bucket 常量偏置基线作差（消除了未见词列 `-20` 爆负与常量偏置窃分，死特征严格打分 `0.0`）；② 提议排序内新增 opt-in `pre_content_gate` 与 NMI 去重（死/重复候选不占探索预算并落盘拒因）；③ `SparseFeatureFactorHead` 与 `joint_fit_factors` 新增 opt-in 精确泊松经验贝叶斯支持度收缩 `support_shrinkage`（`evidence = where(W>=0, O, E)`）。相关单测 **285 / 285 通过**。冻结 `results/real_zh_v1` 六语料只读复核：**Part A** 6/6 语料 14k 与 56k 均跑通拟合与双段晋升（`short`/`simple`/`tatoeba` 14k 拟合名额从 `0` 恢复至满额、各自直接晋升 2 条原子；56k 晋升最高达 6 原子 + 4 组合，`val_gain` 达 `+0.0084 ~ +0.0347`）；**Part B** 末段留出（`tau=4` vs `0`）：`simple` NLL `+0.00412 -> +0.00477`、正文净命中 `-4 -> +7`（未见 `-11 -> +3`），`tatoeba` NLL `+0.00209 -> +0.00244`、净增首选 `+9 -> +48`（未见正文误改 `-114 -> -24`、降幅 79%），`c3` 净增首选 `+34 -> +49`、Top-1 95% 区间转严格正 `[+0.0003, +0.0034]`、未见正文误改 `-40 -> -6`（降幅 85%）且「麻烦给我留个靠窗」不再错改「户」 |
| 4 层深度三层记忆压缩树零拷贝 BLAS 加速与 165 万字多话题端到端主干验证（`probes/deep_tree_backbone_multitopic_probe.py`） | ✅ 已落地并验证 | ① Profile 定位 `MemoryTreeQKV` 的 52% 热点在段内/前段局部注意力的 4D 拷贝与 `np.add.at`；改用**零拷贝按段切片 BLAS 矩阵乘**后该热路径单点提速 **59×**，长对话 12 线程吞吐从 `5,751` 飙到 **`24,661 tok/s`（4.29×，超 4L Transformer 的 2.2×）**，单测 23/23、回归 **83 / 83 通过**；② 用仅 **`1.29M` 参数（15.5 MB 模型包 `deep_tree_backbone_multitopic_model.pkl`，比 ~9M / 134 MB 的旧浅层 RC-v2 小 7×/8.7×）**的 `dim=128, 4 hops` 端到端主干跑完 165 万字 4 话题 3 轮（仅 2,145 步，末轮 `dev PPL` 仍在陡降 `39.49 -> 29.49 -> 25.21`）：在**长篇故事与 0 训练字未见 OOD 泛化上大胜纯 8M RC 近 2 倍**——`stories` 纯主干 **`75.79 vs RC 131.04`**（叠 16 标量 Copy16 达 **`55.72`**，反超 134 MB 旧全栈 `56.89`）、**未见 OOD `wiki_zhihu` 纯主干 `224.55 vs RC 428.50`**（叠 Copy16 **`177.81`**，以 1/7 参数追平旧 134 MB 全栈）；但在高频训练域（`CrossWOZ 8.28 vs 4.72`、`C³ 50.79 vs 37.38`、`Tianji 31.25 vs 18.60`、`Simple 59.77 vs 38.02`）因仅 2,145 步明显欠训且不带全局 n-gram 查表而落后于旧 9M 全栈。同时定位出短句集训练慢（`3,716 tok/s`）的工程根因（3.5 万条 9 字短句每篇分配 5.2 MB 临时梯度字典）以及开放续写中 `Copy16` 未加 bigram 惩罚导致的自复制循环 |
| 战场 A 复赛：`include_prev_leaves` 工作记忆桥 + 非对称 QK vs 4 层同参数 Transformer（`probes/arena_a_rematch_probe.py`） | ✅ 已落地并验证 | 为 `MemoryTreeQKV` 新增 opt-in `include_prev_leaves=True`（把上一句叶节点纳入局部细粒度 QKV，消除换行切段时的句界失忆，仍保持 $O(T\cdot(2L+S+G))$ 线性复杂度；单测 23/23、回归 **83 / 83 通过**，`<1e-12` 因果零泄漏、`<2e-4` 数值梯度）。在 0.5% 内严格同参数量（`DeepTree+PrevLeaves 609k` vs `4L Transformer 606k`）与同等 1,125 步 AdamW 下复赛 `CrossWOZ` + 2× 长度外推：**相对 4L Transformer 的 NLL 差距骤缩约 10 倍**——同长 PPL 从 `14.41` 砸到 **`5.28`**（对比 `TF 4.95`，差距 `-0.658 -> -0.064`）、2× 超长外推从 `20.05` 砸到 **`7.34`**（对比 `TF 6.77`，差距 `-0.650 -> -0.081`，且推理延迟 **`83.3ms vs 99.9ms` 快 17%**）、超长实体回召单独已统计持平（`PPL 2.78 vs 2.73`，95% CI 跨零 `[-0.045, +0.0038]`）、对称叠 `+Copy16` 后实体回召 Top-1 **`84.87%` 反超 `TF 84.63%`（`+35` 首选）**；开放续写中 `DeepTree+Prev` 跨轮精准召回 11 字酒店名「`7天连锁酒店(北京首都机场...)`」并锁定「价格」，而 `4L Transformer` 彻底遗忘并答非所问 |
| 同参数量硬核擂台：`Deep 3-Level MemoryTreeQKV` vs 4 层标准因果 Transformer（`deep_local_layers=True` + BLAS 唯一字指针散射，`probes/memory_tree_vs_transformer_arena.py`） | ✅ 已落地并验证 | 为 `MemoryTreeQKV` 新增 opt-in `deep_local_layers=True`（段内逐跳回写深化叶状态，实现多层上下文深度）并用文档唯一字 BLAS 矩阵乘替换指针层 `np.add.at`（单测 `test_memory_tree_qkv.py` **19 / 19 通过**，`<1e-12` 因果零泄漏、`<2e-4` 梯度与 `predict_next_probs` 逐位一致；记忆/文本回归 **83 / 83 通过**）。与梯度校验通过（`<2e-4`）的 **4 层 Pre-LN 标准因果 Transformer（ALiBi 距离偏置、参数量略多 5%–6%）** 在同 `float32` / 12 线程 / AdamW 下双战场同场对打：**① 战场 B（`C³` 开放日常对话，4,885 篇 / 1,525 步优化）**：**`DeepTree`（650k 参数）全面胜出 `4L Transformer`（684k 参数）**——训练快 **11%**（`186.9s vs 208.1s`）、留出 `PPL=43.79 vs 44.41` / `Top-1=30.40% vs 30.26%`，且 **200 题 4 选 1 去先验 PMI 对话理解高达 `56.00% vs 36.50%`（领先 +19.5 个百分点！）**；**② 战场 A（`CrossWOZ` 长对话与 2× 长度外推，仅 900 篇 / 224 步优化）**：超长文档（均 676 / 最长 1,134 字）推理延迟 `DeepTree` 快 **26%**（`77.4ms vs 104.1ms`，抗 $O(T^2)$ 膨胀），但准确率与 PPL **`4L Transformer` 明显胜出**（同长 `PPL 7.47 vs 14.41`、外推 `10.46 vs 20.05`、长程回召 `71.5% vs 60.6%`），清晰暴露两大根因：① 仅 224 步梯度更新严重欠训（`DeepTree` 末轮 loss 仍在陡降 `5.43->2.67`）；② 跨段多字精准续抄依赖非对称 $W_Q \neq W_K$ 的 induction head，而 `DeepTree` 开启了 `symmetric_qk=True` 且把整段压成单向量 |
| 多话题低熵均衡全栈训练与三项结构修复对照（v1/v2，`probes/multitopic_balanced_v2_probe.py`） | ✅ 已落地并验证 | 落地 3 项严格 opt-in 底层修复：① `SymbolWorldModel.fit_documents(..., shuffle_pool, interleave_groups)` 跨长度分组交错洗牌消除多话题批间梯度打架（Stage 1 末批 loss 振荡 `3.658 -> 2.578`）；② `MemoryTreeQKV(..., bypass_empty_memory=True)` 空记忆首段严格零旁路（`<1e-12` 零退化 + 数值梯度 `<2e-4`）；③ `ContextualSymbolModel(..., context_entropy_scale)` 基于香农熵的自适应上下文门控；记忆/文本全量回归 **82 / 82 通过**。**Multi-Topic v2 完整包** `results/structured_text/multitopic_balanced_v2_full_stack_model.pkl`（134.2 MB，`hidden_dim=256`，165 万字）**6 话题盲测对照 v1**：`simple` 消除 `-0.0451` 退化至严格 **`+0.0000`**（PPL **`39.37 -> 38.02`**、Top-1 **`34.40% -> 35.51%`**）；记忆树得以干净收敛到第 7 轮（v1 仅 1 轮），在 **`stories`（`+0.1151 -> +0.1471`，PPL `60.04 -> 56.89`）**、**未见 OOD `wiki_zhihu`（`+0.1202 -> +0.1711`，PPL `180.16 -> 177.81`）** 与 **`tianji`（`+0.0162 -> +0.0220`）** 上净增益全部扩大；`RC+Tree+Copy`（关全局 n-gram）在实时续写中彻底治住了 `CrossWOZ`（精准推景点杜莎夫人蜡像馆）、`C³` 买菜/职场（零串台餐馆/酒桌）与 `Tianji` 敬酒问答（条理清晰给出「首先感谢领导…」）。同时也实证了单层 RC 宽度从 `192 -> 256` 对 `c3/tianji` PPL 几乎持平（`37.38 vs 37.34`、`18.60 vs 18.46`），确认已触及 1 层浅层 RC 的深度天花板 |
| 多话题低熵均衡全栈训练与 6 话题泛化对照（`probes/multitopic_balanced_full_stack_probe.py` + `probes/crosswoz_cross_topic_eval.py`） | ✅ 已落地并验证 | 分别保存单域完整包 `results/structured_text/crosswoz_full_stack_model.pkl`（76.1 MB）与 4 话题低熵均衡完整包 `results/structured_text/multitopic_balanced_full_stack_model.pkl`（112.1 MB，`vocab=2,560`，共 162 万字：`CrossWOZ 450k + C³ 366k + Tianji 450k + Stories/Simple 351k`，OpenCL GPU 334s + 三层树 34s）。**单域 vs 多话题 6 域留出盲测**：① 单域 `CrossWOZ` 模型在同域极强（`PPL=3.25 / Top-1=71.79%`），但在 5 个异域话题严重偏科（`PPL=275~774`，续写全拐回北京餐馆/景点），而三层记忆树+复制头在陌生话题的长程实体回召上救场极强（`stories` `3995->23.8`、`wiki_zhihu` `6079->19.7`）；② **多话题均衡模型全面打破单域偏科**：`c3` PPL **`275.6 -> 37.3`（7.4×，Top-1 `17.1%->33.2%`）**、`stories` **`426.3 -> 60.0`（7.1×）**、`tianji` **`663.8 -> 18.5`（36×，Top-1 `44.0%`）**、`simple` **`712.2 -> 39.4`（18×）**、**0 训练字未见 OOD `wiki_zhihu` 也从 `774.2 -> 180.2`（4.3×，Top-1 翻倍至 `18.1%`）**，同时 `crosswoz` 仅用 1/5 数据仍保 `PPL=4.73 / Top-1=66.0%`；三层记忆树在全部 5 个多句域（含未见 OOD `+0.1202`、`stories +0.1151`、`c3 +0.0372`）严格正收益，仅在无前段的单句 `simple` 略负（`-0.0451`）。同步暴露出开放续写跨话题串台的三大清晰根因：① 长度分组训练导致同批话题高度同质与末批振荡；② 单层 `192` 维瓶颈与无话题门控的全局 n-gram 混合；③ `stories` 仅占 1.9% 语料权重 |
| `CrossWOZ` 226 万字低熵多轮对话全栈扩容与四维盲测（`SymbolWorldModel.fit_documents` GPU 逐篇清零 + `ContextualSymbolModel` 完整合体，`probes/crosswoz_full_stack_scale_probe.py`） | ✅ 已落地并验证 | 新增 `SymbolWorldModel.fit_documents`（精确逐篇零电位清零 + OpenCL GPU 驻留 SGEMM/AdamW，CPU/GPU 一致性单测通过，记忆/文本回归 **79 / 79 通过**）。锁定低熵大规模多轮对话 `CrossWOZ`（5,012 篇 / **226 万字**，`vocab=2,238`，留出 `test` 覆盖 **`99.97%`**），`RC (hidden_dim=192, gfx1201 GPU, 400.7s)` + `三层残差 MemoryTreeQKV (dim=64, 3 跳, 12 线程, 125.7s)` + `ContextFeatureModel` + `ContextCopyHead (max_window=512)` 全部合体，在 500 篇未见 `crosswoz_test`（22.6 万预测位）上四维盲测：**① 全量指标**：`RC` `PPL=3.53 / Top-1=70.26%` → `RC+Tree` `3.49 / 70.40%` → `RC+Ctx+Copy` `3.28 / 71.56%` → **完整合体 `NLL=1.1810 / PPL=3.26 / Top-1=71.73% / Top-5=89.12%`**（叠在 `RC+Ctx+Copy` 之上仍稳赚 `+0.00622` `[+0.0055, +0.0071]` / `+376` 首选）；**② 长程上下文实体回召切片（3-gram 间隔 ≥25 字，33,108 位）**：从 `RC` 的 `PPL=1.85 / Top-1=84.15%` 升至 **`PPL=1.65 / Top-1=87.25%`（`+0.11082` NLL / `+1,027` 首选）**；**③ 200 题 4 选 1 对话理解**：裸 NLL `41.5%–42.5%`、去先验 PMI 直跳 **`60.0%–61.5%`**（完整合体 **`61.50%` 最高**，远超 25% 随机）；**④ 48 字多轮开放续写**：彻底实现零 `<UNK>`、无复读死循环、角色切换自然（助理答地址/景点 → 用户追问新约束），但未出现在上下文里的外部实体地址仍会幻觉编造 |
| 记忆压缩树多跳广义 QKV 推理与两层树叶指针原型（`core/arch/memory_tree_qkv.py` + `core/arch/symbol_chunker.py` + `core/arch/contextual_symbol.py` + `probes/memory_tree_*_probe.py`） | ✅ 已落地并验证（默认关闭） | 将 `MemoryGraph` 升级为「内容门控局部编码 + 保结构段落压缩 + 跨句邻接链接 `enable_prev_link` + **三层压缩树 `Section(level=2) -> Passage(level=1) -> Frame(level=0)`** + **段内因果 QKV `enable_local_attn`** + 多跳共享度量投影回写 + 两层树条件指针 + 文档级共享 KV-Cache（严格因果三层路由 + `float32` + 无 GIL 确定性多线程） + 底座残差接口 + `predict_next_probs`」并已正式 opt-in 接入 `ContextualSymbolModel`（`memory_tree` + `copy_head` 同步打通 `predict_stream` / `evaluate_stream` / `generate`）；单测 `tests/test_memory_tree_qkv.py` **14 / 14 通过**（记忆/文本全量回归 **78 / 78 通过**）。**① 短篇多跳与复杂语言**：M1–M4（1,350 题）**`99.78%`**；M5（同性歧义代词+交接+否定+未见房间）**`999 / 1,000 = 99.9%`**；**② 60 句长文档强干扰外推（P1-A）**：平铺 2 层树坍塌在 `loss=2.0975`（`L60=36.0% / L60未见=44.0%`），**三层压缩树 `Tree_3level_S6` 把 loss 压到 `0.0112`，`L20=98.0%`、`L40=91.3%`、`L60=91.3% (+55.3pp)`、`L60未见=87.3% (+43.3pp)`**；**③ 真实开放中文全词表合体闭环（`probes/memory_tree_full_stack_zh_probe.py`，`vocab=2,271` 覆盖 `99.72%`，OpenCL GPU `gfx1201` 97.5s 训全量 `c3` RC 底座 + 14.4s 12 线程三层残差树 + `ContextFeatureModel` + `ContextCopyHead`，814 篇留出 `val` 零泄漏盲测）**：独立 RC `NLL=3.8439 / PPL=46.71 / Top-1=29.18%` → `RC+Tree` **`3.7593 / PPL=42.92`（`+0.08463` `[+0.073, +0.097]`、`+404` 首选）** → `RC+Ctx+Copy` `3.6313 / PPL=37.76 / Top-1=32.55%` → **完整合体 `RC+Tree+Ctx+Copy` 达 `NLL=3.5792 / PPL=35.85 / Top-1=33.13% / Top-5=55.73%`**（在 `RC+Ctx+Copy` 之上仍稳赚 **`+0.05211` `[+0.0458, +0.0590]` / `+310` 首选**；对齐 1k 子集 `NLL=3.4923 / PPL=32.86 / Top-1=33.64%`，大幅超越独立 RC 与独立树）；开放续写显著改善多轮流畅度与话题回召（如「南方工作→在哪儿？/我是在北方凉了」「字是谁写的→写小李这人的风格吗」），但 4 选 1 裸 NLL 判别中 `ContextFeature` 高频先验使准确率从 `32.5%` 略降至 `30.5%`，且 36 万字语料仍是开放域常识上限 |

---

## 2026-12-18　自主规则发现与搜索反省

新架构已接入连续残差规则、条件选择、操作监测和搜索授权。训练先冻结预测，真实动作提交后结算。搜索反省和有限发现预算均需显式启用。参阅[实验记录与复现命令](residual-rule-search-2026-12-17.md#reflection-results)和[下一轮验收](../TODO.md#下一轮验收)。

优先复核规则通过验证时究竟见过多少不同情境，再比较条件切换和固定模式各自带来的回报。当前越界回退只作诊断，跨模块发现预算仍待验证。

<a id="register-next"></a>
## 2026-12-16　内部决策的下一轮验收

**寄存器方向**见[架构与接线图](architecture-2026-12-16.md)和[持续验收](../TODO.md#工作记忆与分层转移的持续验收)。先对照组合所需信息的写入、共同留存和读取，再查价值修正是否泛化。查询失配、递归信用和分层历史地址仍须独立验证。下表按实验先后保留结论。

[两槽轨迹审计](self-monitoring-design-2026-12-14.md#read-audit) 和[历史重解释首轮复核](self-monitoring-design-2026-12-14.md#register-reinterpret) 已完成。限定在直接 FittedQ 的可选寄存器路径。每条训练经历只结算一次实际动作和真实反馈，重建结果不增加外界帧、标签或信用。

| 优先级 | 待验证的改动 | 验收方式 |
| --- | --- | --- |
| P0 已接入，默认关闭 | 保留寄存器版本、决策前 Q 与实际绑定，重建独立的外部动作估值输入 | 三线索同经历多答对 168/3072。从第一轮启用后另有 60 局改错。需跟踪早期保留决策造成的历史混淆和单线索估值误差上升 |
| P0 已接入，默认关闭 | [真实读取残差与来源写入](self-monitoring-design-2026-12-14.md#register-feedback) | 可沿读取来源回溯已消费的写入。读写修正合用在 512 局训练后少答对 51 局，768 局后多答对 13 局，未证明稳定收益。停止只统计实际误差 |
| P1 已接入，默认关闭 | [按保留内容比较新旧写入](self-monitoring-design-2026-12-14.md#register-pairs) | 独立 48 种子改对 163 局、改错 136 局。净增 0.22 个百分点，区间跨零。忽略另一槽内容的对照还多答对 23 局 |
| P1 已诊断，保持影子模式 | [按时间留出真实经历，检查同一动作的压缩损失](self-monitoring-design-2026-12-14.md#register-compression) | 分组误差筛选后，新三线索改对 35 局、改错 0 局，五线索改对 80 局、改错 65 局。两组均未证明稳定收益 |
| P1 已复测，未启用 | [迁出、迁入和留在原组的历史](self-monitoring-design-2026-12-14.md#register-impact) | 新五线索上，保护留在原组的历史使改错从 81 降到 14，改对也从 100 降到 28。相对上轮筛选净少 5 局，未证明稳定增益 |
| P1 已诊断 | [第五步拒写和共享 Q 的跨组影响](self-monitoring-design-2026-12-14.md#register-collision) | 五线索评测路径记录经历树，未启用概念生长、阶段桥或节点分裂。排除相同前缀后，决策前的均值摘要仍让实际动作回报 MSE 从 0.2695 降到 0.1142。这是离线读出结果 |
| P1 已诊断 | [相同观测、不同反馈下的特征与读写](self-monitoring-design-2026-12-14.md#register-transfer) | 串行末条线索，单节点估值 51.16%，只改写入 90.71%，读写都按记录估值 100%。分坐标多数判断从 76.99% 到 76.06%。保持原默认 |
| P1 已接入，默认关闭 | [寄存器组合估值与共享候选池](self-monitoring-design-2026-12-14.md#register-shared) | 世界预测与动作价值独立验收。同分布串行多数从 2111 升至 2893/3072。整组留出后只从 56 升至 59/96，联合收益区间跨零。额外历史窗口可单独提供线索 |
| P0 已诊断 | [概念来源和跨轮递归](register-symbol-check.md) | 后续 192 个价值根位置保留 120 个旧根，72 个新根没有直接复用前轮价值根作为子式。价值旧根在候选生成后才参与竞争。串行多数的未见组合三轮分别答对 59、66、65/96 |
| P1 已诊断 | [两槽长延迟](register-symbol-check.md) | t=64 首条、末条、多数各答对 336、195、257/384。末条只写入 5 次，写入后均未淘汰。窗口外线索主要在准入时丢失 |
| P0 已接入，默认关闭 | [价值侧递归组合](recursive-value-check.md) | 新种子第 2、3 轮实际晋升 88 个递归根，其中 34 个在决策时提供旧列线性组合无法表达的变化。第三轮分坐标未见组合从 64 升至 69/96，串行从 63 降至 61/96。世界模型和实际操作信用头未变 |
| P0 已接入，默认关闭 | [跨时间写入与读取信用](register-delayed-credit.md) | 64 步末条写入从 5 升至 332/384，答对从 195 升至 336。新种子首条从 320 升至 384，末条从 192 升至 360，多数从 255 降至 234。新种子多数任务两槽全为后段观测从 2 次增至 173 次 |
| P0 已接入，默认关闭 | [完整前缀与双读条件信用](register-joint-credit.md) | 新种子 64 步首条、末条、多数答对 384、384、271/384。完整前缀匹配已拿到这些结果，双读条件没有净增益。多数的两槽上限 294，实际 Q 输入上限 272。异或 64 步仅 4/6144 局训练在决策时同时读到首尾，冻结后答对 192/384 |
| P0 已接入，默认关闭 | [组合探索与槽内递归累加](register-combine.md) | 64 步新种子，组合探索单开使异或从 65 到 128/128，首条末条均保住。合用使多数从 88 到 127/128，但末条降至 85，异或只有 71。两批多数合用中，四条打平时 96 次全部双读，其余 160 次都只读一个槽。调度器可见两槽内容 |
| P0 已诊断 | [查询、信用与压缩轨迹](register-architecture-audit.md) | 单维扰动可使双读失配。多数任务的单种子追踪中，267 个有历史对照的中间写入对应的累计即时误差改善均为 0。末条任务的 128 次决策中，122 次原记录评分比原槽和累加结果都高出至少 0.01，仍触发累加 |
| P0 待修复 | 解耦匹配与写入，沿真实操作数回溯 | 固定读出隔离调度误差，比较有效与无关维度扰动。追踪每次真实消费的直接和继承信用，共享来源不得重复结算 |
| 已接入，默认关闭 | [按后续经历验证整轮累加、识别冗余](register-validation.md) | 固定记录可让位。撤销可变记录的正信用保护会损伤多数判断。整轮决策仍需复核弱证据下的撤销 |
| 已接入，默认关闭 | [组合读取与局部估值](register-validation.md) | 448 次留出中从 413 提至 427。64 步仍为 63/64。新增答对的样本仍须核对实际读取 |
| P0 待诊断 | 单次写入竞争与局部估值覆盖 | 在两槽两次操作下，用同一已执行动作的真实反馈区分准入、替换、合并和读出损失。复核未见组合、顺序变化和噪声 |

验收同时报告全体成功率、操作数与失败轨迹。离线读出能区分样本，仍需在新世界验证实际策略。禁止用任务字段、答案、槽号或固定改选顺序决定读写。

## 2026-12-11 本轮改进方案与状态

> 详细结论：[perf-vs-logic-evaluation-2026-12-10.md](perf-vs-logic-evaluation-2026-12-10.md)。
> 设计：[prediction-failure-memory-design.md](prediction-failure-memory-design.md)、[association-recall-design.md](association-recall-design.md)。

| 方向 | 本轮结论 / 状态 |
|---|---|
| 评估方法论 | ✅ 性能优化与逻辑优化已分开；性能路径固定为逐位一致构建器 + Numba OFF；先只读审计，再短轮次接入 |
| 逐位一致构建器 | ✅ 3/3 seed 逐轮复现 y50；单次 fit 2.5×，端到端 1.1–1.8× |
| Numba | ✅ 同构建器/同 venv 三 seed：mean 与 cap 3/3 下降；确认默认关闭 |
| 旧向量化构建器 | ✅ 6 seed 配对 4 正 2 负，95% CI 含 0，符号检验 p=0.34；判定偶发结构漂移，不采用 |
| 逻辑优化（gate-off boost） | ✅ 四任务 20R / Flappy 10R 均完成；s0/s1 有增益、s2 退化，未通过三项验收；50R 结论保留为历史基线 |
| 代码审查与修复 | ✅ streak/quality_gate 解耦、未激活规则 addition gain、probe 准入否决、旧 pickle getattr；全量 1197 tests OK |
| 预测失败记忆 V1 | ✅ `PredictionFailureMemory` + 只读审计探针 + 10R 接入完成；s0/s1 有信号，s2 退化；hybrid 无额外收益 |
| 连续流 + 每步反馈 | ✅ 5000 步连续 world + online TD 残差，3 seed 完成；r5–r10 均值 1928.8 / min 均值 1754.1 / cap 0.72（10R failure 为 1344.8 / 712.6 / 0.33） |
| 共现 / 联想方向 | ✅ 设计文档完成：Jaccard、多跳扩散、association value、propose/judge、stage 级联想；尚未实现 |
| 并行与评测 | ⚠️ 当前连续流按 run 并行，但每个 run 的 checkpoint 评测串行；下一轮需 eval pool / 流水线 |
| readout 架构收敛 | ✅ Phase A/B 完成：`ReadoutBank` 成为唯一 value/risk 读出头；forest 只是其慢速 field；fast value head 由 bank 内部管理，factory 不再产生 wrapper |
| 节点特征批量路径 | ✅ `NodeFeatureMap.transform_batch` + edge cache：full node/region/edge/RBF 1000 步 801s→101s，r2 不变；`node-normalize=off` 5000 步 late 1592.8（normalize on 为 1049.6） |

### readout 架构收敛（2026-12-11）

- `System.value` 统一为 `ReadoutBank`：`value_head` / `risk_head` 是同一特征空间上的 sibling heads，`LocalForestValue` 只作为慢速 field 实现。
- fast value head 通过 `ReadoutBank.enable_fast(...)` 内置，承担 per-step TD 残差、trust-region cap 和可选 gate；`OnlineResidualValue` 仅保留为旧调用兼容，不再出现在 factory 路径。
- `feature_readout="node"` 时，慢/快头共用 `NodeFeatureMap` 特征；factory 负责构造 head 和 transform，probe 不再外挂 wrapper。
- 性能：batch transform + edge cache 后 full feature 1000 步约 101s；Flappy 5000 步 node/region raw late 1592.8、min 1403.2，normalize on 为 1049.6 / 312.0。
- 验证：全量 `1243 tests OK`（1 skipped）；state / node fast smoke r2 90.0 / 125.4 与折叠前一致；旧 pickle 字段自动补齐。
- **内置输入节点（Phase C 第一刀）**：`NodeBank.input_nodes` 固定为 `pain(world)`、`value(internal)`、`risk(internal)`；值写入 `State.node_values`，planner 通过 `ReadoutBank.decision_batch()` 直接消费 risk/value 节点，plan 的 root 输入进入 `components`，chosen state 自动回填节点值。
- 输入节点 smoke：state 路径 r2 `89.6`（与改造前一致）、node+fast 路径 r2 `125.4`（与改造前一致）；旧 pickle/NodeBank summary 均已覆盖。
- **输入节点接入图与生长**：`EdgeBank` 为 pain/value/risk 记录显著变化时的 self action/transition 边，并在 pain/risk 高时与变化的/observed 节点记录 association；`NodeRegions` 维护每个输入节点的 count/mean/std/terminal_hits，并用 `max(pain, risk)` 作为 birth pressure 参与 region 生长判断。
- 为避免 replay 重新预测，`collect_round` 把 `input_values` / `next_input_values` 存入 `Transition.info`，`encode_transitions` 直接恢复；legacy transition 缺失时回退到读出头补算。
- **Phase A 静态特征提取剥离**：新增 `StaticStateFeatures`，把 drift/clock 选择、abs 和 quadratic 展开从 forest 内部移到独立模块；factory 创建一个 extractor，由 forest 与 `ReadoutBank` 共享。`build_search_system` 默认不再启用 forest 内部 boundary/doom 规则，规则学习保留为显式 opt-in。
- Phase A 验证：`172` 条相关测试通过；Flappy 1000 步 state smoke r2 `89.6`，耗时 28s。
- **Phase B 读出所有权与目标/打分剥离（本次提交）**：
  - 新增 `core/arch/targets.py`（`TargetBuilder` / `TransitionTargets`），将按 episode 构造 `returns / precursor / discounted / doom / ignore / has_next` 从 `LocalForestValue` 剥离；`ReadoutBank.fit()` 统一完成 `feature_extractor.fit` 与 `target_builder.build`，`LocalForestValue` 只做回归拟合。
  - 新增 `core/arch/score_policy.py`（`ScorePolicy`），将 `risk_stat`、`value_aggregation`、`stage_bonus` 与 `curiosity` 打分策略从 `SequenceSearchPlanner.plan()` 拆出（均对旧 pickle 自动回填兼容）。
  - 验证：全量测试 `python -m unittest discover -s tests -t .` → **`1246 tests OK`**（`160.43s`）。
- **Phase C 剩余特征/读出迁移完成（本次提交）**：
  - `StaticStateFeatures.interaction_design` 接管线性/二次交互特征展开，`LocalForestValue._risk_design` 统一委托给共享特征层，并新增 `LocalForestValue.predict_ensemble_std` 暴露跨快照集成不确定性。
  - `NodeFeatureMap` 新增 `include_input_edges: bool = False`（默认 opt-in，兼容旧维度），支持将 `NodeBank.input_nodes`（`pain` / `value` / `risk`）的边统计并入节点特征，`build_search_system` 透传 `node_include_input_edges`。
- **链式多跳搜索与双向虚拟节点 DAG 迁移（2026-12-12）**：
  - `SequenceSearchPlanner` 新增 `hop_steps: int = 0`（默认 `0` 保持单步逐层剪枝向后兼容；`hop_steps > 1` 时在每个 hop 内部全量展开，仅在 hop 边界按 `beam_width` 剪枝），`build_search_system` 透传 `hop_steps`。
  - 新增 `core/arch/virtual_nodes.py`（`VirtualNode`、`BidirectionalVirtualNodeDAG`）并在 `core/arch/__init__.py` 导出，支持前向 `Post(x)` / 后向 `Pre(y)` 转换像概念节点、包含边、交集/差集派生、2-step 双模拟分裂细化以及双向桥接 `Post(start) ∩ Pre(goal)`。
  - 验证：新增 4 条单元测试（`tests/test_arch_chained_and_virtual_nodes.py`），全量 `1259 tests OK`（`163.24s`）；Flappy 2 轮快速检查 `hop_steps=0/2` 均正常完成。
- **稀疏期转移特征保留与双向虚拟节点闭环桥接（2026-12-12）**：
  - `StaticStateFeatures` 新增 `min_next_corr: float = 0.0`（`build_search_system` 透传 `node_min_next_corr`），在保留核心列外，额外保护对下一状态转移残差 `next_core - core` 有解释力的派生/电路列不被稀疏无回报期裁剪。
  - 新增 `VirtualBridgeAdvisor`（`core/arch/virtual_nodes.py`）并在 `System.fit`、`SequenceSearchPlanner` 与 `build_search_system` 接入（默认 `virtual_bridge=False, virtual_bridge_weight=0.0` 向后兼容），通过 `Post(start) ∩ Pre(goal)` 与 `Pre(goal)` 为单步推演提供长程时序桥接打分。
  - 验证：全量 **`1262 tests OK`**（`164.80s`）；2 种子 A/B 评测显示 CartPole `kept_cols` 4→59（`s0/s1`: 500.0/414.2 vs 374.8/500.0）、MountainCar `vb_nodes` 达 92–101（`s0/s1`: `succ=0.50/0.10` vs `0.40/0.10`），默认关闭以保持基线稳定。
  - `ReadoutBank` 新增对称 `fast_risk` 在线残差头（`enable_fast_risk`、`observe_transition` TD 更新、bounded residual、`reset_head`、`stats` 与旧 pickle 自动回填）以及 `risk_ensemble_uncertainty_weight`（联合 `predict_ensemble_std` 注入 risk 不确定性），并在 `build_search_system` 暴露对应参数。
  - 验证：针对性测试 `32` 条（`test_static_features` / `test_input_nodes` / `test_readout`）全部通过；全量测试 `python -m unittest discover -s tests -t .` → **`1249 tests OK`**（`194.69s`）。
- **Phase D 节点图电路、统一筛选与全栈 GPU 默认化（`4916bf9`..`b96d327`）**：
  - 新增 `core/arch/node_circuit.py`（`NodeCircuitField`）：把旧版 RC 积分-差分电路作为节点图派生节点挂在 `NodeBank.circuit_field` 上，保留 `State` / `RidgeWorldModel` 为纯粹 `obs` 维度；每步记录 `State.info["circuit"]` 与 `Transition.info["circuit_values" / "next_circuit_values"]` 对齐历史回放，并通过 `StaticStateFeatures(core_cols=..., min_extra_corr=0.10)` 与 `ReadoutBank._mask_fast_features` 做正交增量准入筛选。
  - 接入 `OpenCLAccelerator`（`gfx1201` 共享进程单例，`gpu_min_batch=1024`）加速 `NodeCircuitField`、`LocalForestValue`（新增 `forest_traverse_kernel`）与 `RidgeWorldModel`（`launch_sgemm`），并已在 `build_search_system` 切换为默认栈（`feature_readout="node"` + 边 + 输入边 + 电路 + GPU + 筛选）。
  - 接入每步预测误差驱动的 `adapt_rc(lr=0.005)` 慢速巩固、训练期 `InputNovelty(auto_scale=True)` + `curiosity_decay=0.65` 退火探索（评测期 `evaluate()` 自动归零）。
  - 实测（5000 步 3 种子连续流，当前默认栈 `b96d327` / `f34bb40`）：`pendulum = 400.0`、`pendulum_lag2 = 400.0`、`cartpole = 491.9`、`cartpole_lag2 = 433.1`、`flappy = 1818.0`（`s0/s2` 全满 `2000.0`，`s1` 末轮 `2000.0`）；`mountaincar_lag0`（`goals=0`, `max_pos=-0.014`）与 `cue_match_visible`（`5.78`）仍受限于冷启动零正样本及线性世界模型双线性匹配。
  - 验证：全量单元测试 `python -m unittest discover -s tests -t .` → **`1255 tests OK`**（`176.72s`）。
- 下一步：接回 `virtual_node_dag` / `graph_memory` 共现联想与 `chained_search`（攻克 `MountainCar` / `CueMatch` 等长程稀疏/非线性任务），并推进 `PredictionFailureMemory` 正式接入与 `25,000` 步长程验证。

### 本轮待继续

- [ ] **长程验证**：Flappy 连续流 25,000 步（50 fits），r10–r50，确认 s2 的 cap 能否继续上升。
- [ ] **多任务连续流**：4 tasks × 3 seeds × 5000 步，continuous on/off，检查 CartPole s2 异常与 lag2 回退。
- [ ] **online 头消融**：scale 0.25/0.5/1.0、lr 1e-3/3e-3；必要时接 risk 头或只用于 proposal/judgment。
- [ ] **prediction failure memory 正式接入**：per-head 分层配额、replay 顺序、旧 pickle 兼容；不再用简单 top-score 截断。
- [ ] **association 落地**：active set/region/stage 共现、Jaccard/PMI、`associate/propose/judge`、只读审计后再接 planner。
- [ ] **条件门控**：只在 forest 不稳定/低置信区域启用规则修正；避免全局 boost 损伤健康 seed。
- [ ] **评测并行化**：checkpoint 级 ProcessPool + 训练/评测流水线，避免 6 个 run 只占约 6 核。
- [ ] **提交整理**：`online_value`、`online_stream`、memory/association 设计、测试与结果按 `HX370:` 前缀提交。

---

## 当前状态速览

| 任务 | 当前默认（mc+blend, r4） | 最优已知配方 | 状态 |
|---|---:|---:|---|
| CartPole | 456.3 | **496.0**（td+bootstrap+adaptive） | ✅ 稳定 |
| Flappy | 1550.4 | **2000×4**（td+bootstrap, r8） | ✅ 稳定 |
| Pendulum | **400/400/400** | 400（td+bootstrap 回归 299） | ⚠️ adaptive 配方回归 |
| DelayedCartPole lag2 | 394.6 | **476.7**（td+bootstrap+adaptive） | ✅ 稳定 |

**默认栈**：`value_target=mc + blend .25 + alternate cold start + gated risk .8 + 固定 r4`；全量测试 **`1243 tests OK`**（2026-12-11，1 skipped，正确命令 `discover -s tests -t .`）。

---

## 进行中

1. [x] **训练期探索机制验证**（完成，opt-in 保留）
   - 四任务（默认栈 + 探索）：CartPole `426.8`（-29.5）、Flappy `1575.5`（+25.1）、Pendulum `400×3`（0）、**lag2 `497.5`（+102.9）**；
   - 2×2 消融归因：**curiosity 管覆盖型（Flappy +101 / lag2 +105），noise 管决策型（CartPole +25）**，互相伤害对方地盘；
   - 叠加验证：CartPole `adaptive terminal + noise .3` → **500.0**（新最优，全满零疼痛）；Flappy/lag2 上 curiosity 叠到 adaptive 配方反噬（1372.8 / 458.5）；
   - **最终逐任务最优表**（见 `docs/current-status-and-config.md` 7.1e）：
     - CartPole: `td+boot+terminal+adaptive + noise .3` = **500.0**
     - Flappy: `td+boot+terminal+adaptive` = **1898.8**
     - Pendulum: `td+boot+blend .25+adaptive` = **400/400/400**
     - lag2: `mc+blend .25+固定 r4 + curiosity .5` = **500.0**

2. [x] **公平收敛协议验证**（完成）
   - 基线（4 任务 × 3 seeds，30 轮上限）：**全部收敛**（r10–16）——CartPole 500×3 / Flappy 2000/1806/2000 / Pendulum 400×3 / lag2 500×3；
   - 机制变体：**mc 在 Flappy seed0 30 轮不收敛**（osc .37，1561）；**sum 在 lag2 收敛到坏解 118–171**；td 全任务稳定收敛；
   - **重审**：Flappy 的 blend 崩溃（900）与 Pendulum 的 terminal 回归（299）均为**截断/崩溃检查点伪影**（r12 恰在崩溃中段）；
   - **通用候选 `td + blend + 收敛协议`**：CartPole 500 / Flappy 2000 / Pendulum 400 / lag2 500——四任务全部收敛验证通过；旧默认（mc+blend r4）456.3/1550.4/400/394.6；
   - **50 轮单 seed 震荡审计**：Pendulum 平台 98%、CartPole 83%、lag2 76%（短暂跌落均恢复）、**Flappy 61%（震荡度 0.29，长段跌落）**；
   - **新失效模式**：收敛到塌陷平台（Flappy seed2 81/82/82 被误判收敛）→ `convergence_min_ratio=0.9` 质量护栏 + 建议取验证最好轮次检查点；
   - 剩余：核心默认栈切换决策（待 50 轮数据复核后）。

3. [x] **机制地图应用与 `StateTaxonomy` 方向二落地**（已提交 `c120dd7`）
   - `TaxonomyWorldModel` 增加 `history_dim` / `select_history` 与 `robust_mad` 动作保真，`StateTaxonomy.diagnostics()` 增加 `served_precision`；
   - 极性切换闭环探针（`probes/architecture_state_taxonomy_switching_closed_loop.py`）：`switching` 基线均值 `78.5` → `Taxonomy` **`300.0`**，延迟任务 `cartpole_lag2` 持平并自动选出 `hist=4`。

4. [x] **Flappy 震荡根因定位与独立分裂生长价值规则 `value_model="rules"`**（`seed=0` 验证通过，多 seed 进行中）
   - 反事实组件互换定位：`r=13 (2000.0)` → `r=14 (658.7)` 100% 源自 `val_packed` 在 `|dy|>=0.15` 塌平并高估（`world` 与 `BoundaryRuleSet` 完全一致）；
   - 在 `core/arch/value_rules.py` 实现 `ValueRuleSet` / `EnsembleValueRuleSet`（独立条件规则 + 从高残差父规则分裂生长微调 + 慢速巩固 `cand_credit=0.20` + 候选观察窗保护），接入 `LocalForestValue(value_model="rules")`；
   - Flappy（`seed=0`, `r=10..20`）：基线均值 `1624.5`（`r=14..16` 跌至 `658.7/658.7/552.0`）→ `value_model="rules"` **`11/11 × 2000.0`**（均值 **`2000.0`**），`173/173` 核心单测通过。

---

## 待认领

4. [ ] **held-out 配置选择器**（长期方向）
   - 每任务用少量验证 rollout 在 `value_target(mc/td) × value_td_truncated(bootstrap/mc) × value_aggregation(sum/terminal/blend) × cold_start(first/random/alternate) × adaptive(on/off)` 中自动选择；
   - 不读任务名、不加手工特征；这是"固定默认 vs 任务适应"矛盾的最终解法；
   - 验收：四任务在自动选择的配置下均不低于各自已知峰值。

5. [ ] **adaptive 默认切换决策**（**两次验证均失败，保持按任务 opt-in**）
   - Pendulum 根因已定位：`terminal` 在扁平值场上丢失动作区分度；`blend` 修 Pendulum；
   - 但 blend 三任务验证失败：CartPole 478.1（<496）、Flappy **900.3**（<1550）、DelayedCartPole **341.7**（<394.6）；
   - 聚合机制矩阵（诊断收口）：Flappy 两端点都好、混合崩（破坏性干涉）；lag2 单调（mean 有毒）；Pendulum terminal 无信息量——**三任务失败模式不同构，固定聚合不可能全优**；
   - 下一步：实现 dispersion-gated `value_aggregation="auto"`（per-frame 按候选离散度在 terminal/mean 间二选一，永不混合，无阈值变体优先），四任务验证后决定是否设为默认。

6. [ ] **`value_td_truncated` 默认值复核**（依赖 #1）
   - 若诊断表明自环 bootstrap 是 Pendulum 回归根因，考虑把默认改为 `mc` 并重验四任务；
   - 注意：`bootstrap` 是 Flappy r8 全 cap 的必要条件（mc 只有 1481）；切换需谨慎。

7. [ ] **residual value model 的支持度门控**
   - `value_model="residual"` 在 Flappy r12 提升到 1597.3，但在 DelayedCartPole 因 44 维二次特征外推发散（394/500/284）；
   - 需要按特征维度/support 自动门控或降维。

---

## 已关闭 / 已验证（本轮）

- value 聚合 bug（sum → terminal/blend，CartPole 303→456/485/496）— `2d57af8`
- risk 根因（rules 替换 forest、ridge intercept、cold start 固定偏向、early break 泄漏）— `e9aa522`
- eval 副作用（stage `read_only`、boundary rule `uses` read_only）— `899dda6` / `592c5da`
- boundary rule credit 衰减/派生精化（Flappy 高轮次坍塌修复）— 远端 `ddda8dc`
- adaptive 轮次停止判据（Bellman 残差 + patience + max_rounds）— `9410dc7`
- 跨任务回归验证（四任务无回归）— `e737afe`
- 远端 5 项修复已拉取（boundary credit、TD value、residual、td_risk 截断、taxonomy/cold-start）
- `StateTaxonomy` 方向二（延迟历史维自动选择 + `served_precision` + 极性切换闭环探针）— `c120dd7`
- `value_model="rules"` 独立分裂生长与慢速巩固价值规则接入与单测（Flappy `seed=0` `r10..20` 全满 `2000.0`）— 本次提交

---

## 搁置 / 低优先级

- taxonomy precision 统计 oracle edges / selection 复用 validation / parent 目标不一致（`docs/logic-bug-audit.md` E-3/E-6/E-7）
- history context serve 时 zero-pad（E-8）
- `replay_size<=0` 语义（B-7）、region learning 空转（B-11）
- risk 项折扣仍用 planner gamma 而非 `pain_gamma`（A-9 部分）
- `augment_quadratic` 同时改 value/risk forest（P1-6）
