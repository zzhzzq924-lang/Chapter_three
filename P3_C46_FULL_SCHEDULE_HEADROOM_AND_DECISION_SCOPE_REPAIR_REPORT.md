# P3-C46：完整调度优化空间与决策范围报告

## 任务边界

本轮停止 C45 局部候选算子迭代，未训练 PPO/Actor/Risk Gate，未访问 MK09–MK10，未修改原 J、成熟 2.99 权重或硬物理约束。独立 CP-SAT 参照不是部署策略，也不冒充 PPO episode。

## 原 IG 基准

运行入口复用 `run_p3_c35_operator_candidate_reward_joint_fix.make_env` 与原 `greedy_residual_observation`/IG 路径；固定 10 个 MB+PT 开发场景，100 步。IG 均值为 3.435000，coupled 为 3.379625，independent 为 3.656500。每个记录同时保存 `final_schedule`、original schedule、event、RepairContext 的 all/remaining/frozen/locked/completed 集合和 J 分量。

## 独立完整调度参照

新增 `scr/experiments/ppo_slr/gr_c46_global_repair_reference.py`，使用实际 `evaluate_repair_metrics`、`objective_value` 和 `schedule_feasibility_errors`。模型包含：

- 每个工序的机器资格选择、开始/结束时间和非抢占区间；
- 工件工艺前后约束；
- 机器互斥；
- MB 不可用窗口；
- PT 源机器、原开始时间和实际延长时长；
- RepairContext 冻结/锁定边界。

新增 `run_p3_c46_full_schedule_headroom.py`，对固定 10 个场景分批写入 `results/p3_c46_full_schedule_headroom/records.jsonl` 和 `summary.json`。

## 求解结果

在把 release、冻结和 PT 实际加工时长约束纳入后，10 个场景均返回 `INFEASIBLE`。这不是“IG 最优”结论，而是说明当前独立模型尚未证明包含原 IG incumbent，不能使用其 infeasible 状态宣称不存在优化余量。此前未包含完整 release/freeze 语义的负 J 结果已明确作废，不纳入结论。

根因定位：原环境的 PT 执行覆盖使用 `RepairContext.repaired_map` 中的 overlay 工序（实际时长不一定属于 instance 的计划加工选项），而 CP-SAT 参照同时需要保留该 overlay、原机器资格和冻结边界；若简单将 PT 源替换为 instance option，会错误丢失 actual duration；若固定所有冻结工序，又必须复现原环境对支持工序的状态覆盖。当前模型尚未通过“IG 完整 schedule 作为可行 incumbent”的强制先决条件，因此没有生成可用于反向修复的可信优于 IG 完整方案。

## 结论与停止条件

本轮没有找到经过原 guard/J 复核的完整优于 IG 方案，也没有得到与 IG 一致的严格全局下界。结果是“优化空间未判定”，不是“IG 已最优”。按照工单要求，停止继续盲目修改 C45；下一步只有在先修复 CP-SAT 对原 IG schedule 的精确建模、使 IG incumbent 可行之后，才允许继续做完整调度 headroom 分析。

## 产物

- `scr/experiments/ppo_slr/gr_c46_global_repair_reference.py`
- `scr/experiments/ppo_slr/run_p3_c46_full_schedule_headroom.py`
- `results/p3_c46_full_schedule_headroom/records.jsonl`
- `results/p3_c46_full_schedule_headroom/summary.json`

MK09–MK10 未访问；无训练、无消融、无目标函数或物理约束修改。

