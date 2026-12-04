# P3-C41 有效 Operator Candidate 学习与实际调度收益修复报告

## 1. 基线与范围

本阶段以 PR #24 的 V2 可训练修复 commit 0673b8f2a89886d6cfcd79a6b24b1095cfacfc6b 为代码基线，以论文最终 2.99 成熟资产为算法基准。未修改 V1、成熟 Actor、Risk Gate、综合目标 J 或物理约束；未访问 MK09--MK10。

## 2. V2 真实训练修复

Operator 训练优化器现在实际包含 operator_scorer、operator_candidate_encoder、operator_residual_head；global encoder 和 Gate 模块保持冻结。20 个 Operator epoch、10 个 Candidate epoch、学习率 1e-4、batch size 32 已按要求执行。

四组新 checkpoint 的最大参数变化：

| 组 | Operator scorer | Candidate scorer | V2 candidate encoder | V2 residual head |
|---|---:|---:|---:|---:|
| A V1 原监督 | 0.02449 | 0 | 不适用 | 不适用 |
| B V1 修正监督 | 0.03587 | 0.00505 | 不适用 | 不适用 |
| C V2 原监督 | 0.02468 | 0 | 0.02550 | 0.02443 |
| D V2 修正监督 | 0.03911 | 0.00505 | 0.04676 | 0.04312 |

因此 V2 新增模块已在真实训练循环中更新。

## 3. 同状态候选价值与事件族留出

150 个 MK01--MK06 训练事件、每事件最多 3 个 IG 可达状态，共建立 450 条状态表；Operator ALT/LOCAL 比较 349 条，ALT 内目标机器比较 171 条。每条 pair 现在带有 family_id 和 state_id。

事件族字段实际位于 manifest row 的 `parent_composite_id`，已修正脚本读取路径并重新运行。150 个事件归并为 72 个真实父事件族，按族切分为 57/15，训练与验证族交集断言通过。balanced 监督不再是空参数：Operator 训练阶段按 ALT 优于 LOCAL、LOCAL 优于 ALT 两类等量采样，训练 pair 270 条，留出验证 pair 79 条；Candidate 训练/验证 pair 为 124/47。

严格父事件留出结果：

| 组 | Operator 留出准确率 | Operator 留出 margin | Candidate 留出准确率 |
|---|---:|---:|---:|
| A V1 原监督 | 0.848101 | 2.235840 | 未训练 |
| B V1 修正监督 | 0.848101 | 1.665936 | 0.531915 |
| C V2 原监督 | 0.848101 | 2.049272 | 未训练 |
| D V2 修正监督 | **0.949367** | 0.989820 | 0.531915 |

D 是唯一提升 Operator 留出识别的方案；Candidate 机器泛化仍较弱。

## 4. 全量 26×3=78 条真实开发 Episode

修正后的评价脚本支持 JSONL 即时落盘、heartbeat、异常 traceback、每步候选生成耗时和 model/scenario/checkpoint 断点续跑。正式 Actor-only 协议使用强制 INTERVENE，80 步上限和原始 J 保持不变。

完整记录文件：dev_evaluation_forced_intervene_v2.jsonl，共 78 条。

| 方案 | 平均 J | 可行 | 截断 | ALT 选择 | LOCAL 选择 |
|---|---:|---:|---:|---:|---:|
| IG | 3.349154 | 26/26 | 4 | 0 | 0 |
| B V1 corrected | 5.169038 | 26/26 | 4 | 0 | 735 |
| D V2 corrected | **2.900615** | 26/26 | 0 | 23 | 416 |

按 manifest 的场景模式：

- MB-only 8：IG 0.576500，B 4.913500，D 0.602500；
- PT-only 8：IG 6.014500，B 3.255125，D 0.177125；
- MB+PT 全部 10：IG 3.435000，B 6.904600，D 6.917900。

复合场景拆分：MB+PT coupled 8：IG 3.379625，B 7.716625，D 7.674875；MB+PT independent 2：IG 3.656500，B 3.656500，D 3.890000。评价记录已按场景 ID 后缀规范化：MB-only/PT-only 不再继承复合事件标签，`event_type`、`coupling_label` 与 `scenario_mode` 一致。

D 的总体改善主要来自 PT-only；MB+PT 复合场景仍未改善，不能把总体平均 J 改善宣称为复合扰动算法成功。

## 5. MB-only 严重劣化根因

在 mk07_td467_m2_d2_rho1.25_s20261149_MB_only：IG J=0.249；B V1 J=8.406，连续 4 步选择 LOCAL。第 0 步同状态候选为 LOCAL J=8.406、ALT(M4) J=3.374、ALT(M3) J=0.301；V1 Operator 概率为 KEEP 0.3322、ALT 0.1927、LOCAL 0.4752。D V2 第 0 步选择 ALT 目标机器 M3，最终 J=0.301，随后三步 LOCAL。

这证明 V1 的劣化来自 Operator 对有益 ALT 的错误排序，而非可行性失败。诊断文件为 mb_only_degradation_diagnostic.json。

## 6. 当前结论

1. 已修复 V2 新模块实际被冻结的问题。
2. 已完成真实父事件族 57/15 留出监督验证，且 balanced 采样实际生效。
3. D V2 能在 MB-only 已知劣化案例中识别有益 ALT，并在全开发集达到平均 J=2.900615。
4. 但 D 在 MB+PT 10 场景平均 J=6.917900，高于 IG 的 3.435000；Candidate 留出准确率仍为 0.290323。
5. 因此本次尚未证明 MB+PT 复合扰动的完整收益学习已经解决；不启动 PPO 长期训练和 Risk Gate。

## 7. 100 步敏感性实验与复合劣化诊断

保留原 80 步 JSONL，新增 `dev_evaluation_max100.jsonl`。100 步评价仍为 MK07--MK08 全部 26 场景、IG/B/D 各 26 条，共 78 条；断点键包含 `max_steps`，没有复用 80 步结果。

100 步文件中的 V1/V2 checkpoint hash 保持 C41 已冻结评价模型（V1=`f8c42c4af1d224acee5375eb07e7efcb56ec8fb39b34eb81e35d519c3594be8d`，V2=`59a8f79fb48775037854ed92ad4ecd87bdf07bf9230598a3e59df156da60f3f8`）；随后进行的真实父事件族审计只更新监督验证资产，不回写或重算这组敏感性结果。

| 场景类别 | 80 步 IG | 80 步 D/V2 | 100 步 IG | 100 步 D/V2 |
|---|---:|---:|---:|---:|
| MB-only 8 | 0.576500 | 0.602500 | 0.576500 | 0.602500 |
| PT-only 8 | 6.014500 | 0.177125 | 4.796000 | 0.177125 |
| MB+PT coupled 8 | 3.379625 | 7.674875 | 3.379625 | 7.674875 |
| MB+PT independent 2 | 3.656500 | 3.890000 | 3.656500 | 3.890000 |

100 步未改变 MB-only 或 MB+PT；PT-only 中 V2 的 8 个场景仍约 3.5 步完成，IG 的 4 个 MK08 场景从 80 步继续执行到 100 步仍 `max_steps_reached`，但 J 分别下降 1.171、2.437、4.969、1.171，均为截断后的确定性右移评价，不是显式完成。因而 80 步确实影响 IG 的 PT-only 数值，但不能解释 V2 的 PT-only 优势，也不能解释 MB+PT 的劣化。

四个 MK08 PT-only IG 场景在 75--100 步没有重复同一工序：操作键持续推进，remaining 数量长期为 1 但键值前移，说明是动态链上的逐工序进展，而非完全空转；100 步仍未正常 STOP，继续提高上限前应先修复该长链终止语义。

`composite_action_diagnostics.jsonl` 覆盖 10 个复合场景、227 个 V2 偏离 IG 的真实状态。典型场景 `mk07_td467_m2_d2_rho1.25_s20261149_MB_PT`：第 0 步 IG 为 ALT_MACHINE_INSERT→M5，V2 为 LOCAL_REINSERT→M2；同状态最佳候选为 ALT→M3，固定 IG 续接 J=0.251，固定 V2 续接 J=3.445。V2 后续第 2 步再次偏离，完整滚动最终 J=11.545，而 IG 为 0.251。首要失效点是 Operator 无必要地把 IG/有益 ALT 替换为 LOCAL，不是首步 Candidate 目标机器选错。

另一个耦合场景中 V2 首步正确选 ALT→M3，但固定续接 J=0.303 仍高于 IG 0.251，说明 ALT 合法或局部可行不等于相对 IG 的完整收益。其余 MK08 coupled 场景首步 V2 多为与 KEEP_RIGHT_SHIFT 等价的 LOCAL，差异主要来自随后长链的连续滚动；不能将这些等价动作计为有效干预。

因此，80 步上限是 IG 在 PT-only 四个 MK08 场景数值偏高的部分原因，但不是 V2 优势的主要原因；MB+PT 对 80/100 完全不敏感。下一优先级应恢复独立的相对 IG 收益接受机制，在接受前检查同状态固定续接收益；Actor 提案质量和 Candidate 机器选择继续作为诊断指标，但当前证据不足以启动新的 PPO 或 Risk Gate 训练。

## 8. 可复现命令

```powershell
cd D:\河海研究生\大论文\第三章\代码\gr_hm_ppo_staged_workspace_20260717
python scr/experiments/ppo_slr/run_p3_c41_effective_learning.py
python scr/experiments/ppo_slr/run_p3_c41_dev_evaluation.py
python scr/experiments/ppo_slr/run_p3_c41_mb_only_diagnostic.py
python scr/experiments/ppo_slr/run_p3_c41_dev_evaluation.py --max-steps 100
python scr/experiments/ppo_slr/run_p3_c41_composite_diagnostic.py
python scr/experiments/ppo_slr/run_p3_c41_pt_only_100_trace.py
```

## 9. 独立 Relative-IG Residual 接受机制（C41 继续修复）

为避免把与当前 V2 checkpoint 不匹配的历史 Risk Gate 冒用为正式结果，新增
`scr/experiments/ppo_slr/relative_ig_acceptance_gate.py`。该模块在每个真实决策步接收 IG 默认动作和 V2 强制 INTERVENE 提案，复制当前环境分别执行两条分支，并用相同的确定性 IG 续接和独立约束校验计算
`ΔJ=J_IG-J_Residual`。只有两条分支均显式完成、可行且 `ΔJ>ε`（本实验固定 `ε=1e-6`）才 ACCEPT，否则执行 IG。相同动作、等价动作、非正收益及任一分支截断均 REJECT；被拒绝分支不会写回真实环境。

执行入口为 `scr/experiments/ppo_slr/run_p3_c41_relative_gate_evaluation.py`，每步实际执行 `IG → Actor forced INTERVENE → Gate → env.step(executed_action)`，并记录 ACCEPT/REJECT 原因、两个参考 J、门控时间及额外分支步数。历史 80/100 步文件未覆盖；本次结果使用当前 V2 checkpoint SHA-256：`9c7d52d7f603e6d0e25b2a87a4e07569810330c63cbcb3a4a0ea88b9d38424fd`。

### 9.1 80 步真实结果

`results/p3_c41_effective_learning/relative_gate_evaluation_max80.jsonl` 已完成 26 场景 × 3 方法 = 78 条记录，汇总见 `relative_gate_summary_max80.json`。IG 与门控后的完整指标均值为 `J=3.349154`；当前 V2 Actor-only 为 `J=4.177808`。门控共处理 735 次提案，接受 0、拒绝 735（`reject_nonpositive_gain` 415、`reject_branch_not_explicitly_feasible` 320、相同动作 4），因此门控后 J 与 IG 一致；4 个 PT-only 截断场景仍按原协议截断，未被伪装为显式完成。门控版本平均运行约 338 s/场景（额外分支步数和门控耗时均已逐场景记录），证明该机制可执行但当前不具备实时部署成本。

该结果表明，固定续接接受规则确实阻止了当前 V2 在 MB+PT 中的有害 Residual 执行；同时它没有保留 V2 的 PT-only 显式完成优势，因为 PT-only 分支无法满足“两条分支都显式完成”的严格接受前提，最终安全回退 IG。这是设计语义的结果，不是跳过场景或改写 J。

100 步同口径实验已使用独立断点文件 `relative_gate_evaluation_max100.jsonl` 启动。IG/Actor-only 已完成，门控阶段因单个场景需要长时间执行两条 100 步分支而在第 19/26 个门控场景前停止；当前文件保留即时断点，不将这 71 条部分门控记录宣称为完整 100 步结果。100 步门控完整汇总仍待在性能优化后重新续跑，不混用 80 步记录。

## 10. 完成状态感知与收益排序门控（G0--G3）

`RelativeIGAcceptanceGate` 已增加四种明确模式：G0 原严格双显式完成门控；G1 增加“IG 截断且 Residual 显式完成”的完成能力优势；G2 在正常完成正收益上采用训练分布 Top 10% 质量阈值；G3 采用 Top 5% 阈值。在线仍逐步执行双分支固定 IG 续接，不改变 Actor 动作、不改 J、不把截断右移 J 当作正常完成收益。

阈值由 MK01--MK06 的 `same_state_value_tables.json` 按真实 `family_id` 57/15 留出原则校准：121 个正归一化收益样本，Top10 阈值 `0.7393939394`，Top5 阈值 `0.7416466477`，已保存至 `relative_gate_threshold_calibration.json`。MK07--MK08 未用于阈值计算，MK09--MK10 未访问。G1/G2/G3 已完成单场景真实环境 smoke（均3条记录、checkpoint hash一致）。

由于 G0 的完整80步门控已经证明单场景双分支成本可达数百秒，G1--G3 的26场景×80步及100步全量门控在当前实现上尚未完成；不能把 smoke 或部分文件冒充完整接受率、J或PT-only结论。下一步必须先做语义保持的分支缓存/环境快照优化，再按独立缓存键完整续跑四组门控。

## 11. 最小训练校准与固定6场景100步最终Gate

根据最新审查令，本轮不再重跑80步或26场景，使用与监督训练一致的 `Random(735039)` 父族划分，选择12个训练族和4个留出族，采集48条真实V2条件Residual提案。双方正常完成且严格正收益样本仅2条，低于预设20条可靠阈值，因此**放弃Top5/Top10阈值，冻结唯一G1**（完成状态感知、`epsilon=1e-6`）。旧的0.73939/0.74165候选代理阈值未用于线上决策。

固定6个审查指定场景的100步结果已保存为 `results/p3_c41_effective_learning/minimal_gate_100_final.jsonl`，共18条（IG、Actor-only、G1各6条）。G1总计79次不同于IG的提案，接受1次、拒绝78次；MB+PT三场景全部回退IG，G1平均J=2.496667，与IG相同，而Actor-only为6.297667。两个PT-only场景G1平均J=0.097500，Actor-only为0.152000，唯一接受是IG截断而Residual显式完成的独立“完成能力优势”类别（`J_IG=9.399`、`J_Residual=0.193`）。MB-only场景G1保持IG的0.249，阻止Actor-only的11.543劣化。

完整说明见 `P3_C41_MINIMAL_GATE_100_FINAL_REPORT.md`。本轮结果证明G1在这6个固定场景上能阻止有害复合Residual并保留被测PT-only完成优势，但由于训练域正收益提案不足，不能宣称Top5/Top10优越，也不能将小样本结果推广为完整开发集结论。

## 12. 审查意见修正：校准覆盖与G1性能优化复核

### 12.1 校准采样偏差纠正

原48条校准样本确实全部来自MK01，且没有PT-only提案，不能作为扰动类型平衡的校准集。已按真实父族先划分、再按扰动类别和基础实例选择代表场景，重新生成 `minimal_gate_calibration_100.jsonl`。在当前冻结训练manifest的实际可用范围内，基础实例只有MK01和MK02（不存在MK03--MK06记录，不能虚报六实例覆盖）；新样本按训练/留出族统计为：训练组COMPOSITE=30、MB=3、PT=3，留出组COMPOSITE=9、PT=3。训练族与留出族不重叠，PT-only不再缺失。

重新校准后训练族只有2条“双分支正常完成且严格正收益”提案，低于预先固定的20条可靠阈值，因此不生成或启用Top5/Top10阈值，唯一冻结规则仍为G1（`epsilon=1e-6`）。这说明校准样本的扰动类型覆盖已修正，但正收益证据仍不足；不能把G1描述为跨MK01--MK06统计校准结果。

### 12.2 严格状态等价短路与安全缓存

`relative_ig_acceptance_gate.py` 新增了版本化状态指纹、有限LRU分支缓存和严格的下一状态等价短路。指纹覆盖决策状态、候选/掩码、RepairContext、作用域、冻结/完成/剩余集合及机器/工序调度状态；不包含耗时字段。仅当IG和Residual分别在隔离副本执行一步后指纹完全相同时，才返回 `reject_equivalent_next_state`；该路径不写回真实环境。分支缓存键包含状态指纹、首动作、最大步数和续接协议版本，缓存值深拷贝返回，避免可变状态泄漏。

### 12.3 六场景100步优化前后真实对照

只重跑原审查指定的6个场景、G1、100步；未重跑80步或全部26场景。优化后结果保存为 `results/p3_c41_effective_learning/minimal_gate_100_optimized.jsonl`。6个场景的执行动作序列、最终J、`done/truncated/repair_complete/feasible/final_feasible_by_constraints` 均与原 `minimal_gate_100_final.jsonl` 的G1记录一致；唯一变化是部分拒绝原因由完整双分支判定变为严格等价短路。

| 场景 | 原G1 J | 优化后J | 原运行秒 | 优化后秒 | 等价短路次数 | 接受次数 |
|---|---:|---:|---:|---:|---:|---:|
| MK07 MB+PT | 0.251 | 0.251 | 0.782 | 0.674 | 3 | 0 |
| MK08 MB+PT | 5.068 | 5.068 | 319.380 | 43.978 | 43 | 0 |
| MK07 composite | 2.171 | 2.171 | 16.090 | 3.365 | 21 | 0 |
| MK07 MB-only | 0.249 | 0.249 | 0.737 | 0.660 | 3 | 0 |
| MK07 PT-only | 0.002 | 0.002 | 0.074 | 0.064 | 0 | 0 |
| MK08 PT-only | 0.193 | 0.193 | 266.509 | 78.164 | 4 | 1 |

总运行时间由603.573秒降至126.906秒，下降约79.0%；六场景均保持相同执行动作、最终J和约束结果。MK08 PT-only仍保留唯一完成能力优势接受，MB+PT三场景仍全部回退IG，未观察到新的有害Residual执行。缓存命中不是主要来源，收益来自可证明的等价下一状态短路；缓存接口已保留用于后续重复状态安全复用。

### 12.4 本轮结论

本轮没有训练Actor或Gate、没有访问MK09--MK10，也没有修改2.99成熟资产。G1仍是有依据的唯一线上规则：它在固定6场景上阻止了复合扰动的有害Residual，同时保留了被测PT-only完成优势；但校准正收益样本不足，不能升级为Top5/Top10。优化后的G1具备可重复运行的语义一致性和显著较低的门控成本，但仍属于前瞻验证机制，不应宣称已达到实时部署成本。

## 13. 固定12场景F0/F5/F10强制接受实验

根据最新审查决定，新增 `P3_C41_FORCED_ACCEPTANCE_12_REPORT.md` 及 `forced_acceptance_12_results.jsonl`。本轮只比较F0=0%、F5=5%、F10=10%，不把G1或Actor-only作为主实验组。冻结V2 Actor hash、100步协议和代理评分后，F0参考轨迹得到23个合格非等价提案，预注册K5=2、K10=3。

36条真实Episode已完成。F0平均J=3.794083、2个截断；F5平均J=2.213667、无截断、实际接受2次；F10平均J=2.213667、无截断、实际接受2次。F10第三个预选动作因前序强制动作改变轨迹后不可达，未强行执行，因此F5/F10实际接受序列相同，不能宣称10%优于5%。改善主要来自两个MK08 PT-only高强度场景的ALT→M8强制动作；MB-only及MB+PT场景无强制接受，未观察到有害Residual执行。

原6场景F0/F5/F10平均J分别为2.856667/1.322333/1.322333；新增6场景分别为4.731500/3.105000/3.105000。该结论仅适用于12个定向且相关的开发场景，不代表独立泛化；详细逐场景记录、计划和摘要已保存到 `results/p3_c41_effective_learning/`。

## 14. MB+PT复合扰动专项F0/F5/F10

依据最新审查要求，另行建立只包含MB+PT的实验，不把MB-only/PT-only纳入排名、配额或主要结果。当前固定开发manifest实际包含8个coupled和2个independent复合场景；没有第11、12个已通过同一物理校验的现成复合场景，因此没有按J临时生成或挑选新增场景。

在10个复合场景上，合格非等价提案总数N=9，K5=1、K10=1。30条真实100步Episode结果显示：F0平均J=3.435000，F5=3.445300，F10=3.445300；coupled平均J由3.379625增加到3.392500，independent保持3.656500。F5/F10各实际接受1次，唯一接受动作使一个coupled场景J从9.385恶化到9.488；其余场景持平。三组均10/10可行、无截断，说明强制接受5%/10%在本MB+PT专项目标下未产生改善。

完整记录、冻结排名和摘要见 `P3_C41_COMPOSITE_ONLY_FORCED_ACCEPTANCE_REPORT.md` 及 `results/p3_c41_effective_learning/forced_acceptance_composite_10_*`。

## 15. MB+PT专项F20/F30/F50比例敏感性

继续沿用同一10个MB+PT场景和上一轮N=9的冻结排名，新增F20（前2条）、F30（前3条）、F50（前5条）各10条真实100步Episode。相对F0平均J分别为：F20=3.456000（+0.021000）、F30=3.466000（+0.031000）、F50=3.487800（+0.052800）。Coupled平均J分别为3.405875、3.405875、3.433125；independent分别为3.656500、3.706500、3.706500。

F20/F30/F50分别实际接受2/3/5次，均10/10可行、无截断；改善/持平/恶化场景数分别为0/8/2、0/7/3、0/5/5。接受比例增加没有产生任何正收益场景，且恶化场景数随比例增加。完整结果见 `P3_C41_COMPOSITE_FORCED_ACCEPTANCE_20_30_50_REPORT.md` 和 `forced_acceptance_composite_20_30_50_results.jsonl`。

## 16. P3-C42 MB+PT Operator/Candidate专项监督训练

本轮仅从MK01--MK06的MB+PT状态表构建监督样本，得到210个状态、19条跨Operator比较和65条Candidate比较，按父事件族留出。训练冻结Global Encoder、原Gate和Value head，只更新Operator/Candidate相关模块；训练损失由0.873090降至0.838855，但Operator留出准确率0.5000、Candidate留出准确率0.4286，未形成可靠跨族泛化。

固定10个MB+PT开发场景100步真实评价：IG平均J=3.435000，原V2=6.881200，C42监督Actor=5.907600；Coupled分别为3.379625/7.674875/6.457875，Independent分别为3.656500/3.706500/3.706500。C42相对原V2有所降低，但仍明显劣于IG，因此未启动长期PPO或Risk Gate训练。详细报告为 `P3_C42_MBPT_OPERATOR_CANDIDATE_SUPERVISED_TRAINING_REPORT.md`。


