# MB / PT / MB+PT 候选修复动作专项审计

## 范围与协议

本次审计为只读检查，使用固定开发集 `results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json` 中的 26 个场景（MK07–MK08：MB-only 8、PT-only 8、MB+PT 10，其中复合场景为 8 个 coupled、2 个 independent）。未读取正式 test，未训练 Actor/Gate，未修改成熟 MB 逻辑。

脚本与原始结果：

- `scr/experiments/ppo_slr/run_candidate_generation_audit.py`
- `results/candidate_generation_audit/candidate_generation_audit.json`
- `results/candidate_generation_audit/candidate_generation_summary.json`

审计沿确定性 IG 路径逐步运行环境（最多 40 步），记录每步生成候选、掩码合法性、实际执行动作、remaining/scope/locked 集合、PT 源不变量及最终可行性。

## 1. 源码调用链

| 机制 | 实际代码位置 |
|---|---|
| PT 事件生成、`ceil(P*rho)`、检测时刻和执行源校验 | `scr/experiments/ppo_slr/processing_time_disturbance.py:20` `create_processing_time_extension_event` |
| PT 执行覆盖（只改源工序 `proc_time/end_time`） | 同文件 `:61` `build_execution_overlay` |
| PT 直接冲突、后继传播、冻结/可调集合 | 同文件 `:89` `classify_processing_time_extension` |
| PT 源机器/开始/时长/结束不变量 | 同文件 `:165` `validate_pt_source_invariants` |
| 复合事件结构与一致性验证 | `composite_disturbance.py:16`、`:73` `validate_composite_event` |
| 复合 DisturbanceView 和联合集合分类 | 同文件 `:102` `build_disturbance_view`、`:126` `classify_composite_event` |
| 场景加载及 explicit 联合集合传入环境 | `run_p3_c11_v1_preservation.py` 的 `scenario`/`env` |
| reset、一次性建立 RepairContext、候选刷新 | `local_rescheduling_env.py:199` `reset`、`:683` `_refresh_candidates` |
| step 后应用动作并刷新同一 context | `local_rescheduling_env.py:301` `step` |
| 候选生成与 STOP 规则 | `candidate_move_generator.py:459` `generate_candidate_moves` |
| Repair Move 应用、完成/剩余集合和动态作用域扩张 | `candidate_move_generator.py:631` `apply_repair_move` |

## 2. PT 源工序与传播检查

`build_execution_overlay` 深拷贝原始方案，仅对 PT 源工序写入实际加工时长和实际结束时间；机器和开始时间保持原值。`validate_pt_source_invariants` 对每个 reset/step 轨迹均通过。本次 26 个开发场景的 PT 源不变量失败数为 **0**，原始调度哈希也全部保持不变。

PT 分类先把源工序加入冻结/锁定集合，再按延长后的实际区间查找同机冲突，并通过同机重叠或前驱延迟传播到后继。严格检查“初始可调整集合是否在轨迹中实际出现为 remaining_key”：26/26 场景通过，缺失场景 0、缺失工序 0。

代表性 PT-only 日志（来自 `candidate_generation_audit.json`）：

- `mk07_td467_m2_d2_rho1.25_s20261149_PT_only`：源工序 `[19,2]` 锁定；无直接/传播后的可调冲突，初始 `remaining_key=null`，第 0 步仅 `STOP`。
- MK08 PT-only 场景：源工序 `[1,5]`，直接受影响包括 `[1,6]`、`[2,2]`；其余工序按同机/前驱延迟逐步进入作用域，候选随 remaining 集合变化。

## 3. 候选生成条件

`generate_candidate_moves` 先取 `next_repair_key`：

- 没有待修复工序时只生成 `STOP`；
- 当前工序存在原机器可行槽时生成 `KEEP_RIGHT_SHIFT`，并生成 `LOCAL_REINSERT`（扩展模式下可能有多个插入槽）；
- 存在可行替代机器时生成 `ALT_MACHINE_INSERT`；
- 最终候选再经过环境的双层 mask 和故障窗口检查。

因此，PT-only 不是固定只生成一种动作：无可调冲突时只剩 STOP；有可调工序且原机可行时出现 KEEP/LOCAL；存在其它可选机器且满足联合约束时出现 ALT。PT 源本身因 locked 不会成为主动 Repair Move 对象。

## 4. 固定 MK07–MK08 统计

下表是确定性 IG 路径上所有决策步的累计数；“生成/合法”分别表示进入候选列表和通过当前 action mask，“执行”表示实际由 IG 选择并经 `env.step` 执行。不是 Actor/Gate 性能统计。

| 模式 | 场景 | 步数 | KEEP 生成/合法/执行 | ALT 生成/合法/执行 | LOCAL 生成/合法/执行 | STOP 生成/合法/执行 | 最终可行率 | 截断 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MB-only | 8 | 176 | 176/176/172 | 28/28/4 | 176/176/0 | 0/0/0 | 1.00 | 4 |
| PT-only | 8 | 164 | 160/160/160 | 68/68/0 | 160/160/0 | 4/4/4 | 1.00 | 4 |
| MB+PT | 10 | 211 | 211/211/207 | 77/77/4 | 211/211/0 | 0/0/0 | 1.00 | 4 |

本次轨迹中所有已生成候选均通过 mask，未观察到“已生成但被判非法”的条目。KEEP/ALT 的执行数反映 IG 的确定性选择；LOCAL 经常是合法备选但未被 IG 选中，不能据此判断 Actor 不会选择它。

## 5. MB+PT 是否为一次联合修复

是。`classify_composite_event` 一次性合并 MB 直接/中断/冻结集合、PT 直接/锁定集合及联合作用域；`LocalReschedulingEnv.reset` 创建一个 RepairContext，PT overlay 与 MB 故障窗口同时进入该 context；每次 `step` 只调用一次 `apply_repair_move`、一次动态扩张和一次 `_refresh_candidates`。审计轨迹没有先运行 MB episode 再运行 PT episode 的调用或状态切换。

代表性复合日志：

- `mk07_td467_m2_d2_rho1.25_s20261149_MB_PT`：联合初始直接集合含 `[17,2]`、`[19,2]`，PT 源 `[19,2]` locked，`remaining=[17,2]`；首步同时受到 MB 窗口与 PT 源占用约束，候选为 KEEP/LOCAL/ALT（ALT 为多个机器槽）。
- `mk08_td47_m1_d2_rho1.25_s20261153_MB_PT`：PT 源 `[1,5]` locked，联合 remaining 先为 `[1,6]`，随后 `[2,2]` 进入；候选在同一 episode 中从 KEEP/LOCAL 扩展到包含 ALT，未创建第二个事件环境。

需要记录的代码风险：`local_rescheduling_env.py:626-665` 在调用方显式传入 affected/frozen/adjustable 时，会在返回前把 `operation_classification` 元数据设置为 MB 分类器；本审计使用的实际 context 集合仍是调用方传入的联合集合，候选和约束行为未因此变为串行 MB 修复，但该字段不适合作为复合事件审计标签。后续若需要修复，应只改元数据记录并新增回归测试，不改候选物理约束。

## 6. 是否存在应调整但未进候选集合的工序

用两种检查交叉验证：

1. 初始联合 `adjustable_keys` 与整个轨迹中出现过的 `remaining_key` 做集合差集；
2. 每次动作后的 remaining、completed、locked 与候选当前 key 做一致性检查。

结果为 **26/26 场景无缺失工序、无 PT 源进入主动修复、无已完成工序重新进入 remaining**。在本固定开发集上没有证据表明候选生成器漏掉了应当调整的工序。由于当前 mask 只额外屏蔽 locked 和 MB 故障窗口，后续若出现“有工序但只有 STOP”，应先检查分类器是否把它归入冻结/锁定，而不是直接归因于候选生成器。

## 7. 结论

1. PT 源保持原机器和开始时间，仅延长实际加工时长/结束时间；开发集不变量全部通过。
2. PT 延长能传播到同机冲突和工艺后继；MK08 PT-only 明确观察到后继/竞争工序进入动态作用域，MK07 的四个 PT-only 场景因没有可调冲突而合法地只有 STOP。
3. PT-only 的 KEEP/LOCAL/ALT 生成取决于当前 remaining 工序的原机槽、替代机器和联合约束；无 remaining 时只生成 STOP。
4. MB+PT 在一个 reset/RepairContext/step 序列中联合生效，不是两个串行 episode。
5. 固定 MK07–MK08 轨迹中四类动作的生成、合法、执行统计如表所示；未发现应调整工序漏入候选的证据。

复现命令（只读审计）：

```powershell
Set-Location 'D:\河海研究生\大论文\第三章\代码\gr_hm_ppo_staged_workspace_20260717'
python scr/experiments/ppo_slr/run_candidate_generation_audit.py
```

本报告不包含训练结果，不代表 Actor/Gate 性能结论；所有“执行”统计均为审计脚本中的确定性 IG 路径。
