# P3-C53 Hurink-Rdata 十二组 MB+PT 复合扰动实验报告

## 1. 数据与协议

本实验固定使用 SchedulingLab/fjsp-instances `hurink/rdata` 提交
`ac4c3402312bfbeafcf4472d78be567d4e6b46ab` 的 LA01、LA03、LA06、LA08、LA16、LA18、LA21、LA23、LA26、LA28、LA36、LA38。上游 JSON 的机器编号为0-based，适配器显式转换为环境所需的1-based；LA 编号未伪装为 MK 算例。上游许可证记录为 MIT（SchedulingLab，2022）。

每个实例生成轻度10个、重度10个，共240个固定场景，种子为202653；四种方法均使用同一场景、同一复合事件、同一初始调度、同一100步上限和同一完整性校验。结果由真实 `env.step()` 产生，未使用代理目标值替代最终 J。

## 2. 完整性

| 项目 | 数量 |
|---|---:|
| 期望记录 | 960 |
| 实际记录 | 960 |
| IG / RS / Masked DQN / GR-HM-PPO | 各240 |
| 成功记录 | 960 |
| 错误 / 截断 / 不可行 | 0 / 0 / 0 |

正式结果文件为 `formal_results.jsonl`。运行开始时冻结 manifest SHA-256 为 `2e8ca473005ffbc636f350025b59420ca4939a2a4f53d12ea51ba20971a1db3e`；当前工作目录中后来重新生成的 manifest SHA-256 为 `68d53741a52364c261f28c525b167840d0c240b03fa184269de8e32bbb6cc600`，两者不混用，见第7节版本链说明。

## 3. 总体真实结果

| 方法 | 平均J | 平均运行时间(s) | 可行率 |
|---|---:|---:|---:|
| IG | 8.743758 | 1.700 | 1.000 |
| RS | 15.193233 | 1.554 | 1.000 |
| Masked DQN（C50 Seed 2） | 13.436867 | 1.480 | 1.000 |
| GR-HM-PPO（C48-RP1冻结模型） | 1.848225 | 6.218 | 1.000 |

GR-HM-PPO 记录中232条为既有接口状态 `INTERFACE_BLOCKED`，8条为 `NO_STRICT_IMPROVEMENT`；这些状态未被静默删除，实际执行记录仍按统一环境与约束完成并纳入统计。C48 的 MK 特征槽位采用 `mk00` 外部数据哨兵，仅为兼容旧输入接口，不能解释为 LA→MK 重命名。

在逐记录的冻结结果中，227/240条含有非空 `solver_plan_placements`（共25,731个计划工序位置）；其余13条没有可提交的协同计划，保留为原始状态记录，不将接口阻塞误报为策略成功。

## 4. 扰动强度结果

轻度（120条/方法）：IG 8.188217，RS 14.462917，Masked DQN 12.585850，GR-HM-PPO 1.906800；重度（120条/方法）：IG 9.299300，RS 15.923550，Masked DQN 14.287883，GR-HM-PPO 1.789650。详细数值见 `summary_by_severity.csv`。

## 5. 实例级结果与图表

`summary_by_instance.csv` 给出12个实例的均值、标准差、可行率和运行时间，`paired_comparison.csv` 给出同一场景的配对比较。论文图为：

- `fig1_severity_paired_boxplot.png/.svg`：轻度/重度相对IG配对J差值；
- `fig2_instance_mean_J.png/.svg`：LA01—LA38十二组算例均值趋势；
- `fig3_typical_mbpt_gantt.png/.svg`：真实GR-HM-PPO记录对应的初始/重调度甘特图。

## 6. 复合耦合覆盖限制

本次固定生成器在分类器的结构性判据下，240个场景均标记为 `composite-independent`，未形成 `composite-coupled` 样本。因此本报告不把这些结果宣称为“已覆盖真实耦合传播”的证据；它们只能支持 Hurink MB+PT 复合事件的接口、约束和独立影响基准。后续若研究耦合传播，应在不改动本次冻结结果的前提下，单独设计并冻结具有共享机器/后继传播的场景族。

## 7. 资产与可复现性

原始 JSON/TXT、源文件哈希、manifest、pilot、逐场景 JSONL、CSV、PNG、SVG 和入口脚本均保存在本目录及 `data/hurink_rdata_12/`。C48、C50、C51、C52 历史资产未覆盖；本实验未使用 Brandimarte MK 数据替代 Hurink 数据。

注：pilot 之后曾再次运行场景准备脚本，导致当前 manifest 的场景 ID 与正式 JSONL 中冻结运行时的 ID 不同；正式结果本身完整保留。甘特图通过固定实例/强度序号映射并在 `gantt_selection.json` 明确记录 `manifest_id_exact_match=false`，因此不把重新生成的事件参数冒充为正式运行时事件。后续正式论文引用应优先使用逐记录的正式结果与对应原始快照，修复这一 manifest 版本链后再作耦合传播结论。

当前实验完成标志：`COMPLETE_960_RECORDS`。
