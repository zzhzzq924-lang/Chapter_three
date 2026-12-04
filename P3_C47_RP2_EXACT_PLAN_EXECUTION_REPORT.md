# P3-C47-RP2：精确计划执行与关联工序状态转移验收

## 范围

本轮只修改计划执行链，不修改 C45/C46 候选搜索、原目标函数、物理约束、PPO 或 Risk Gate。求解计划模式通过 `enable_solver_plan()` 显式开启，默认 `solver_plan_mode=False`，因此旧 MB/IG 路径保持不变。未访问 MK09–MK10。

## 实现

- `scr/experiments/ppo_slr/local_rescheduling_env.py`
  - `enable_solver_plan` 保存完整 placement 计划、活动计划和计划日志。
  - `_complete_solver_plan_until_decision_ready` / `_ensure_solver_plan_ready` 按工艺前驱和机器保留区拓扑完成 support/future 工序；不替换 context/table，不手工修改 `done` 或 `step_count`。
  - `step` 在计划模式调用上述保留区机制；默认模式仍调用原 support 完成函数。
  - `final_result` 在计划模式调用 `_complete_solver_plan_all`，返回 `solver_plan_reservation_exact`；默认模式仍是 `deterministic_right_shift_copy`。
- `scr/experiments/ppo_slr/run_p3_c47_rp2_exact_plan_execution.py`
  - 复用 C46 求解与 C47-RP1 搜索，仅把 active action 按 operation、move type、machine、start、end 全字段精确匹配。
  - 已由 support 计划预先完成的 key 显式记为 `support_preapplied`，不再重复执行或静默替换。
  - 记录 active/support keys、完整 placement 数、计划 hash 和逐步执行轨迹；支持 JSONL 断点续跑。

## 训练侧真实复合事件审计

运行 `--train-audit`，只保留事件对象同时包含 `composite_mb_pt`、`mb_event`、`pt_event` 的 MK01–MK06 场景。24 个独立父事件族中：13 个 coupled、11 个 independent；状态为 POSITIVE 14、INTERFACE_BLOCKED 6、NO_STRICT_IMPROVEMENT 2、NO_CAUSAL_BLOCK 2。旧 RP1 中由 row 字段造成的 PT-only/MB-only 混入不再进入 RP2 复合训练审计。

## 固定10场景、100步真实评价

命令：

```powershell
python scr/experiments/ppo_slr/run_p3_c47_rp2_exact_plan_execution.py --dev
```

结果保存在 `results/p3_c47_rp2_exact_plan_execution/`，包括 `dev_results.jsonl`、`dev_summary.json`、`train_candidates.jsonl`、`train_composite_audit.json` 和 heartbeat。全部10个场景均使用独立新环境、同一100步上限和同一 IG 评价协议；C47-RP2 不可执行时保守回退该场景的真实 IG，不伪造候选结果。

| 类别 | 数量 | IG平均J | RP2平均J | RP2严格改善场景 | RP2可行 | RP2截断 |
|---|---:|---:|---:|---:|---:|---:|
| MB+PT coupled | 8 | 3.379625 | 0.217000 | 4 | 8 | 0 |
| MB+PT independent | 2 | 3.656500 | 0.206500 | 2 | 2 | 0 |
| 全部 MB+PT | 10 | 3.435000 | 0.214900 | 6 | 10 | 0 |

RP2 实际执行计划 6/10，4/10 因求解器未找到严格优于 IG 的方案而保守执行 IG。正计划场景的 `finalization_mode=solver_plan_reservation_exact`；IG 回退场景保持旧 `deterministic_right_shift_copy`。执行计划的显式 active action 与 support placement 均有轨迹和 hash；不使用最近时间映射。

## 代表性证据

- `mk02_td39_m1_d2_rho1.5_s20261130_MB_PT`：RP1 的已知正例在精确计划模式中成功执行，IG J=3.676，求解 J=0.071，真实计划执行 J=0.165，`explicit_valid=true`，support placement 30 条。
- `mk08_td47_m1_d2_rho1.25_s20261153_MB_PT`：IG J=5.068，求解 J=0.102，精确计划真实执行 J=0.193，171 条 placement，48 个显式环境步，最终可行且未截断。

求解器 J 与真实执行 J 的差异是“计划动作/保留区真实回放”与 CP-SAT 完整日程之间的接口差异，不能把求解器目标值直接当作算法执行结果。所有表格使用 `actual_execution` 的完整可行调度 J。

## 测试

```powershell
python -m py_compile scr/experiments/ppo_slr/local_rescheduling_env.py scr/experiments/ppo_slr/run_p3_c47_rp2_exact_plan_execution.py
pytest -q tests/test_p3_c47_rp2_exact_plan.py
```

测试覆盖：计划 hash 稳定性、最近时间映射拒绝、默认计划模式关闭。历史 C47-RP1 文件和结果未覆盖。

## 结论

C47-RP2 已将计划动作从“近似时间匹配”改为 exact semantic replay，并把后续关联工序作为显式 reservation/support DAG 执行；确定性补全在计划模式不再右移覆盖计划。固定10个 MB+PT 场景的100步真实评价中，6个场景执行了完整计划并均可行，4个场景没有严格优于 IG 的求解方案而保守回退 IG。结果证明优质 CP-SAT 候选可以真实进入环境，但求解 J、候选执行 J 与 IG 的差异仍需按逐场景轨迹解释，不能据此声称全局最优或 PPO 学习收益。

