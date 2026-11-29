# P3-C47-RP1：C46 求解引导的局部协同修复候选

## 1. 范围与约束

本轮基于 PR #26 基准 `11c3f374fff5c66b793fa537b33775668dec2239`，没有修改成熟 2.99 模型、原综合目标 J、物理约束或成熟 IG/Gate，没有训练 PPO/Risk Gate，也没有读取 MK09—MK10。C47 的手工右移块实现保留在历史结果中；本轮新增机制只调用 C46 的 CP-SAT 模型，并把它作为候选生成器，不把 CP-SAT 解直接冒充策略结果。

## 2. C46 参照资产恢复

新增 `results/p3_c46_full_schedule_headroom/per_scenario/`，将原 `records.jsonl` 的 10 个场景拆成独立、可解析的 JSON；`per_scenario_index.json` 保存每个文件的字节数和 SHA-256。10/10 IG witness 均通过原 guard，C46 solver 状态均为 OPTIMAL。代表性结果：

| 场景组 | IG 平均 J | C46 完整求解平均 J |
|---|---:|---:|
| MK07 coupled（4） | 0.25225 | 0.25225 |
| MK08 coupled（4） | 6.50700 | 0.11300 |
| independent（2） | 3.65650 | 0.11250 |

其中 MK08 independent 为 `5.142 → 0.176`，但该完整解仅作为独立诊断参照；在线候选生成没有读取它或任何开发集最优 schedule。

## 3. 源码修改

### 3.1 C46 CP-SAT 扩展

`gr_c46_global_repair_reference.py::solve_full_schedule()` 新增：

- `free_keys`：仅这些工序保持 CP-SAT 自由变量；块外工序由 `fixed_schedule` 固定。
- `fixed_schedule`：通常为同起点真实 IG 完整可行 schedule。
- `hint_schedule`：向 CP-SAT 提供 IG incumbent/hint。
- `objective_upper_bound`：按原 J 的 1000 倍整数尺度加入 `J <= J_IG` 约束。

原全局调用路径不变；新增参数均为可选。目标权重转换为整数系数 `(1000,1,1,100,10)`，因此求解目标和上界使用同一整数表达式。

### 3.2 局部冲突块提取

`run_p3_c47_rp1_solver_guided_block_candidate.py::conflict_block()` 只读取当前初始 context、原计划和真实 IG 计划：

1. 取 IG 相对原计划发生变化的工序及当前直接受影响工序；
2. 对被冻结的 MB/PT 源工序，将实际位移投影到同机原 reservation 冲突邻居和同工件直接后继；
3. 可选地进行至多两轮真实冲突图扩展；
4. 块外严格固定在 `S_IG`，不无条件把同工件全部后继放入块。

### 3.3 真实动作执行

CP-SAT 计划先转换为当前候选生成器能表达的 `KEEP_RIGHT_SHIFT`、`LOCAL_REINSERT` 或 `ALT_MACHINE_INSERT` 语义动作；每个动作通过 `env.step()` 执行。若 CP-SAT 选了候选生成器未提供的等价晚插入时刻，执行器选择相同工序/算子/目标机器的最近合法动作并记录请求/实际动作差异。随后以原 IG 继续完成 episode，并用独立 guard 验证。

这一区分了“求解器候选 J”和“真实环境执行 J”，不会用全局解直接覆盖 context，也不会用 `step_count += 1; done=True` 冒充 100 步 episode。

## 4. 第一闸：MK01—MK06 正收益候选验证

运行 24 个独立父事件族（MK01—MK06，每族首个代表场景），每个候选最多三次局部冲突图扩展，CP-SAT 单次 8 秒；实际输出保存在 `results/p3_c47_rp1_solver_guided_candidates/candidates.jsonl`。

| 状态 | 数量 |
|---|---:|
| 正收益且真实动作执行后仍严格优于 IG | 2 |
| CP-SAT 正收益但接口不可达 | 7 |
| 无严格改善/不可行 | 12 |
| 无因果局部块 | 3 |

两个可复核正收益父事件：

| 场景 | IG J | CP-SAT 块 J | 真实 env.step + IG 续接 J | 实际步数 |
|---|---:|---:|---:|---:|
| `mk02_td39_m1_d2_rho1.5_s20261130_MB_PT` | 3.676 | 0.071 | 3.579 | 7 |
| `mk01_td58_m3_d8_rho2_s20261624` | 0.145 | 0.088 | 0.116 | 7 |

两个正收益场景来自不同 MK/父事件族，且真实执行后的完整可行性检查通过；这满足“先产生稳定正收益候选”的第一闸。7 个 CP-SAT 正收益但接口不可达的场景被明确标为 `INTERFACE_BLOCKED`，未被计入正收益执行数。

## 5. 第二闸前的接口证据

真实执行器保存每个请求动作与实际合法动作；例如第一个正收益场景中，CP-SAT 的 J=0.071，当前动作接口执行后 J=3.579，仍优于 IG=3.676。部分场景 CP-SAT 需要动作生成器未暴露的插入时刻，说明后续需要扩展“计划候选”的动作表达，而不是继续修改右移启发式。本轮没有把这些不可达计划当作策略收益。

## 6. 固定 10 个 MB+PT 开发场景的 100 步对照

第一闸完成后运行 `run_p3_c47_rp1_dev_comparison.py`，固定 C46-RP1 原有 8 个 coupled + 2 个 independent 场景，IG 与 C47-RP1 各 10 条真实 episode。结果：`results/p3_c47_rp1_dev_comparison/results.jsonl`、`summary.json`。

| 组别 | 场景数 | IG 平均 J | C47-RP1 平均 J | C47 严格改善数 | 可行 | 截断 |
|---|---:|---:|---:|---:|---:|---:|
| coupled | 8 | 3.379625 | 3.379625 | 0 | 8 | 0 |
| independent | 2 | 3.656500 | 3.656500 | 0 | 2 | 0 |
| 全部 | 10 | 3.435000 | 3.435000 | 0 | 10 | 0 |

开发场景中 C47 没有可达且严格优于 IG 的局部计划：4 个 MK07 coupled 为无严格改善，4 个 MK08 coupled 和 2 个 independent 为 CP-SAT 正收益但当前原动作接口不可达。因此 C47 实际 block 执行 0 次，不能把全量回退 IG 宣称为优化成功；C47 结果与 IG 一致只是安全基线。

## 7. 结论与阻塞

本轮已经复用并扩展 C46 CP-SAT，且在 MK01—MK06 的不同父事件族中得到两个真实、可行、严格优于 IG 的局部协同候选，证明优化空间和求解引导机制真实存在。固定开发集未改善的直接原因不是“没有优化空间”，而是当前四类 Repair Move 无法表达 CP-SAT 发现的部分局部插入/排序计划；7 个训练候选和 6 个开发候选因此被标记为接口阻塞。

下一步只能针对“计划动作表达与逐步状态更新”完成独立接口修复；不应继续扩大盲目搜索、修改 J、训练 PPO 或把 C46 全局解作为部署结果。

## 8. 复现命令

```powershell
Set-Location 'D:\河海研究生\大论文\第三章\代码\gr_hm_ppo_staged_workspace_20260717'
python scr/experiments/ppo_slr/run_p3_c47_rp1_solver_guided_block_candidate.py --family-limit 24
python scr/experiments/ppo_slr/run_p3_c47_rp1_dev_comparison.py
```

`formal_test_accessed=false`，未访问 MK09—MK10。


