# P3-C22：局部重调度最大决策步数 40/80 对照报告

## 1. 实施范围

本次仅调整单个 episode 的最大修复决策步数。没有修改 PPO 的 6-step rollout、4 次 PPO epoch、网络结构、动作空间、奖励函数、Risk Gate 或物理约束；没有访问 MK09–MK10 正式 test，也没有重新训练 Actor/Gate。

固定开发集为 `p3_c15_dev_manifest.json` 的 26 个 MK07–MK08 场景：MB-only 8、PT-only 8、MB+PT 10。两组均沿确定性 IG 路径运行，最终方案均由相同的 `final_result()` 协议检查。

## 2. 代码修改

- `scr/experiments/ppo_slr/local_rescheduling_env.py:84-116`
  - 新增可配置参数 `max_repair_steps`；`max_steps` 保留为兼容别名。
  - 默认上限调整为 80；终止判断仍使用同一环境步计数和 `max_steps_reached` 语义。
- `scr/experiments/ppo_slr/run_p3_c11_v1_preservation.py:30-37`
  - `env(s, max_repair_steps=80)` 将上限显式传入环境。
- `scr/experiments/ppo_slr/run_p3_c14_mature_restoration.py:249-253`
  - `run_episode(..., max_repair_steps=80)` 与环境上限同步。
- `scr/experiments/ppo_slr/run_p3_c19_actor_quality_diagnosis.py:18`
  - 反事实 `DECISION_CAP` 调整为 80。
- `scr/experiments/ppo_slr/run_p3_c20_protocol_consistency.py:15`
  - 协议一致性诊断循环调整为 80。
- `scr/experiments/ppo_slr/run_candidate_generation_audit.py`
  - 增加 `MAX_REPAIR_STEPS=80`，环境和外层循环均使用该参数；结果 schema 升级为 v2。
- 新增 `scr/experiments/ppo_slr/run_p3_c22_step_limit_comparison.py`，生成 40/80 对照 JSON、CSV 及前 40 步动作前缀检查。

PPO 训练配置中的 rollout 长度没有改动；本报告不是训练结果。

## 3. 40/80 实际结果

结果文件：

- `results/p3_c22_step_limit_80_comparison/step_limit_comparison.json`
- `results/p3_c22_step_limit_80_comparison/step_limit_comparison.csv`
- `results/p3_c22_step_limit_80_comparison/prefix_action_checks.json`

| 模式 | 场景数 | 40 步截断 | 80 步截断 | 40 步可行率 | 80 步可行率 | 平均 J(40) | 平均 J(80) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MB-only | 8 | 4 | 0 | 1.00 | 1.00 | 0.5765 | 0.5765 |
| PT-only | 8 | 4 | 4 | 1.00 | 1.00 | 3.255125 | 6.0145 |
| MB+PT | 10 | 4 | 0 | 1.00 | 1.00 | 3.4350 | 3.4350 |
| 合计 | 26 | 12 | 4 | 1.00 | 1.00 | — | — |

平均实际决策步数：

- MB-only：22.0 → 23.5；
- PT-only：20.5 → 40.5；
- MB+PT：21.1 → 22.7。

40 步组在截断前的确定性补全工序均值分别为 MB-only 17.0、PT-only 98.0、MB+PT 16.8；80 步组分别降为 2.5、77.0、2.0。这里的“确定性补全工序数”是调用 `final_result()` 前 context 中剩余决策工序与 completion 工序之和，不是 PPO policy step。

## 4. 截断场景

40 步截断共 12 个：

- MB-only：MK08 的 4 个场景；
- PT-only：MK08 的 4 个场景；
- MB+PT：MK08 的 4 个场景。

80 步后仍截断 4 个，全部是 MK08 PT-only 场景：

- `mk08_td47_m1_d2_rho1.25_s20261153_PT_only`
- `mk08_td47_m1_d2_rho1.5_s20261154_PT_only`
- `mk08_td47_m1_d2_rho2_s20261155_PT_only`
- `mk08_td47_m1_d4_rho1.25_s20261156_PT_only`

这 4 个场景在 80 步时仍各有 1 个未完成决策工序；不是通过无限步数或放宽约束强行结束。80 步下它们的最终方案仍通过统一可行性检查，但 episode 状态标记仍保留 `truncated=true`，不能当作正常显式完成率。

## 5. 动作轨迹一致性

对每个场景，将 40 步轨迹与 80 步轨迹的前 40 个动作逐项比较，26/26 场景均满足：

`trace_40 == trace_80[:len(trace_40)]`

因此增加上限没有改变前 40 步的候选生成或 IG 决策逻辑；差异仅发生在 40 步达到上限后是否继续执行。

## 6. J 与运行时间解释

MB-only 与 MB+PT 的平均 J 在两组中完全相同，说明这些场景的实际修复决策在 40 步内已经完成，40 步后的 `final_result()` 只是相同确定性补全的边界处理。

PT-only 的平均 J 从 3.255125 增至 6.0145。原因不是前 40 步动作变化（前缀检查全部通过），而是 4 个 PT-only 场景在 40 步时已经截断，80 步继续执行了更多 IG 动作后，最终调度路径发生变化；其中仍有 1 个工序未完成并进入确定性补全。因此，80 步并不自动提高目标值，反而可能使确定性 IG 在长轨迹中继续作出不同决策。

平均运行时间（秒）：

| 模式 | 40 步 | 80 步 |
|---|---:|---:|
| MB-only | 4.574 | 4.633 |
| PT-only | 8.285 | 15.354 |
| MB+PT | 5.208 | 5.260 |

## 7. 结论

1. **40 步对部分场景确实偏小。** 在 26 个开发场景中有 12 个达到上限；其中 MB-only 和 MB+PT 的 8 个截断场景全部在 80 步内完成显式修复。
2. **80 步显著减少截断：12 → 4。** 截断率从 46.15% 降至 15.38%。剩余截断全部集中在 PT-only MK08 场景，原因是动态作用域/候选推进在 80 步后仍保留 1 个未完成决策工序。
3. **可行率没有变化。** 两组最终完整调度的约束可行率均为 100%，但 80 步仍截断的 4 个场景必须在统计中单独标记，不能算作显式 episode 完成。
4. **最终 J 不会因增加上限而普遍改善。** MB-only、MB+PT 的 J 不变；PT-only 的 J 反而升高，说明延长上限改变了截断场景的后续 IG 路径，而不是修复了前 40 步的动作逻辑。
5. **当前建议固定上限为 80，不再盲目增加。** 下一步应单独诊断 4 个 PT-only 场景的作用域/候选推进与长轨迹动作质量；在该问题明确前，不应设置无限步数，也不应将确定性补全结果当作正常策略成功。

## 8. 复现命令

```powershell
Set-Location 'D:\河海研究生\大论文\第三章\代码\gr_hm_ppo_staged_workspace_20260717'
python scr/experiments/ppo_slr/run_p3_c22_step_limit_comparison.py
python scr/experiments/ppo_slr/run_candidate_generation_audit.py
```

两条命令均只读取 MK07–MK08 开发集，不访问 MK09–MK10 正式 test。

