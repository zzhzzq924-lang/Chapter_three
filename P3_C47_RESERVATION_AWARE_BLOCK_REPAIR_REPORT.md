# P3-C47：保留原计划的局部冲突块修复报告

## 1. 执行范围

本阶段在 PR #26 的现有工作分支上完成。仅增加一个独立、显式调用的 reservation-aware block repair 机制，并与成熟 IG 在固定 10 个 MB+PT 开发场景上进行 100 步真实 episode 对照。没有访问 MK09—MK10，没有训练 PPO/Risk Gate，没有修改原综合目标 J、机器故障窗口、PT 源锁定、工艺优先关系或机器互斥约束；成熟 IG 入口保持不变。

C46-RP1 的 CP-SAT 参照结果仍保存在 `results/p3_c46_full_schedule_headroom/`，本报告只引用其已验证的逐场景结果，不将 CP-SAT 解直接当作策略执行结果。

## 2. 新增实现

| 文件 | 关键位置 | 作用 |
|---|---:|---|
| `scr/experiments/ppo_slr/gr_c47_reservation_aware_block_repair.py` | `build_reservation_block()` 第 11 行 | 从原始计划和当前 `repaired_map` 建立候选块；保留未冲突的未来 reservation，只对当前冲突及同工件后继依赖块重新计算机器、开始/结束时间。 |
| 同上 | `earliest()` 第 46 行 | 使用块内 reservation 表计算最早可行时刻，并同时检查 MB 故障窗口。 |
| 同上 | `schedule_feasibility_errors()` 第 63 行 | 候选块提交前执行原有独立完整性检查。 |
| 同上 | `commit_reservation_block()` 第 66 行 | 将显式 block plan 一次性提交到独立环境；不改变成熟 IG 默认入口。 |
| `scr/experiments/ppo_slr/run_p3_c47_mbpt_block_repair.py` | `run_ig()` 第 10 行 | 100 步 IG 基线。 |
| 同上 | `run_c47()` 第 15 行 | 在隔离分支评估 block，再与同场景 IG 参考 J 比较；只有候选块可行、正常完成且严格优于 IG 时才提交，否则真实环境按 IG 回退。 |

安全回退判据为：`block_feasible and not block_truncated and J_block < J_IG - 1e-9`。这不是训练或 Gate，而是防止“局部块本身导致连锁右移”污染正式 IG 基线的确定性 opt-in 机制。

## 3. C46-RP1 参照与场景

C46-RP1 已证明 10 个固定 MB+PT 场景的完整约束模型与原 J 一致，并给出可行 CP-SAT 参照。C47 使用同一 `DEV_IDS` 顺序：MK07 4 个耦合、MK08 4 个耦合、1 个 MK07 独立和 1 个 MK08 独立，共 10 个场景，IG 与 C47 各 10 条真实 episode。

## 4. 真实 100 步结果

结果文件：`results/p3_c47_reservation_aware_block_repair/episode_results.jsonl`、`summary.json`。

| 方法 | 场景数 | 平均 J | 可行 | 截断 | 平均运行时间(s) |
|---|---:|---:|---:|---:|---:|
| IG | 10 | 3.435000 | 10/10 | 0 | 3.7475 |
| C47 reservation-aware block + 安全 IG 回退 | 10 | 3.435000 | 10/10 | 0 | 3.7973 |

逐场景 J（C47 与 IG 相同，因为本轮没有任何 block 通过严格改善门槛）：

| 场景 | 类别 | IG J | C47 J | block 分支 J | 接受 |
|---|---|---:|---:|---:|---|
| mk07_td467_m2_d2_rho1.25_s20261149_MB_PT | coupled | 0.251 | 0.251 | 45.531 | 否 |
| mk07_td467_m2_d2_rho1.5_s20261150_MB_PT | coupled | 0.252 | 0.252 | 45.532 | 否 |
| mk07_td467_m2_d2_rho2_s20261151_MB_PT | coupled | 0.255 | 0.255 | 45.535 | 否 |
| mk07_td467_m2_d4_rho1.25_s20261152_MB_PT | coupled | 0.251 | 0.251 | 45.531 | 否 |
| mk08_td47_m1_d2_rho1.25_s20261153_MB_PT | coupled | 5.068 | 5.068 | 12.818 | 否 |
| mk08_td47_m1_d2_rho1.5_s20261154_MB_PT | coupled | 6.507 | 6.507 | 12.821 | 否 |
| mk08_td47_m1_d2_rho2_s20261155_MB_PT | coupled | 9.385 | 9.385 | 12.827 | 否 |
| mk08_td47_m1_d4_rho1.25_s20261156_MB_PT | coupled | 5.068 | 5.068 | 12.818 | 否 |
| mk07_td21_m1_d2_rho1.25_s20269510 | independent | 2.171 | 2.171 | 4.090 | 否 |
| mk08_td2_m2_d2_rho1.25_s20279501 | independent | 5.142 | 5.142 | 21.459 | 否 |

汇总：coupled IG/C47 均为 3.379625；independent IG/C47 均为 3.656500；全部 10 个场景均可行且未截断。block 分支在所有场景都不满足“严格优于 IG”，因此实际执行次数为 0，安全回退次数为 10。候选块平均额外运行时间约 0.0498 秒/场景（C47 总平均 3.7973 秒减去 IG 平均 3.7475 秒），本轮机制验证没有造成结果污染，但也没有产生可兑现的改进。

## 5. 约束与计划保留检查

- 候选块先经过 `schedule_feasibility_errors()`；违反工艺优先、机器冲突或 MB/PT 约束的块不会提交。
- `earliest()` 使用局部 reservation 表，不修改原环境上下文；PT 实际加工时长来自当前计划条目，未改写原始计划基准。
- 同工件后继在前序工序移动时纳入依赖闭包，避免出现“前序移动、后继仍停留在旧时刻”的非法块。
- block 分支与真实执行分支隔离；被拒绝的候选块不写入真实 `RepairContext`。
- 成熟 IG 仍通过原 `build_greedy_residual_observation_from_env()` 和 `env.step()` 执行。

## 6. 结论

本轮真实结果没有证明“保留原计划的局部冲突块”可以在当前 10 个 MB+PT 场景中优于 IG。初版直接提交 block 会产生明显连锁右移（均值 J=6.9046）；加入完整可行性检查、同工件后继闭包和严格 IG 锚点回退后，恶化被完全阻止，C47 与 IG 结果一致。故当前结论是：机制已实现为安全 opt-in，但尚未找到可兑现的局部块改进方案，不能宣称 C47 提升调度质量。后续若继续，应先依据 C46 的优质解逐工序定位需要联合改变的冲突块，而不是扩大 block 或修改成熟 IG。

## 7. 复现命令

```powershell
Set-Location 'D:\河海研究生\大论文\第三章\代码\gr_hm_ppo_staged_workspace_20260717'
python scr/experiments/ppo_slr/run_p3_c47_mbpt_block_repair.py
```

输出写入 `results/p3_c47_reservation_aware_block_repair/`，并包含逐 episode JSONL 和摘要。`formal_test_accessed=false`。


