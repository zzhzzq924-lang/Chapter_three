# P3-C37：Context Copy 与 Reward Safety 报告

## 1. 范围

本阶段基于 C36 commit `51e66ae7785ad84a374a551f7e751a35778bff6a` 的 C36 checkpoint，未访问 MK09--MK10，未重新训练 PPO/Risk Gate，未修改最终 2.99 成熟资产。开发集仅使用固定 MK07--MK08 manifest，共 26 个场景。

## 2. v2 安全处罚修复

文件：`scr/experiments/ppo_slr/local_rescheduling_env.py`。

`step()` 现在单独累计 `safety_penalty`，覆盖非法 STOP、上下文一致性失败、support completion 失败、无合法候选和 80 步截断。`_apply_optional_reward_mode()` 新增 `safety_penalty` 与 `terminal_feasible` 参数。`relative_ig_quality_reward_v2` 在失败终止时只返回安全处罚，不能由正向反事实 gain 抵消；正常中间步仍允许 `terminal_feasible=False`。legacy 路径未改变。

`_compute_ig_reference_J()` 现在要求影子 IG Episode 同时满足 `feasible=True`、`truncated=False`、`shadow.done=True`，否则返回无效参考值。

直接测试结果：

- 合法中间动作：`safety_penalty=0`；
- 非法动作：保持原非法处罚；
- 80 步截断：保留 `truncated_penalty=-5`；
- context copy 两项隔离测试通过。

由于环境未安装 pytest，本阶段采用等价的直接 Python 测试调用和 `py_compile`；测试脚本已保存，安装 pytest 后可直接运行。

## 3. 深拷贝真实性能与最小修复

文件：`scr/experiments/ppo_slr/candidate_move_generator.py`。

profiling 开关默认关闭，新增 `COPY_PROFILE_ENABLED`、`reset_copy_profile()`、`get_copy_profile()`。`copy_repair_context()` 保留 `repaired_map`、机器排程等可变调度状态的深拷贝，仅将 append-only 的 `scope_expansion_log` 改为独立列表复制；历史条目不原位修改，新日志仍由独立字典写入。

固定 MK07 MB-only 场景 `mk07_td467_m2_d2_rho1.25_s20261149_MB_only` 的 cProfile 结果：

| 指标 | 实测值 |
|---|---:|
| 决策步数 | 4 |
| context copy 次数 | 64 |
| copy 累计耗时 | 0.280705 s |
| scope log 总长度 | 470 |
| scope log 复制耗时 | 0.0000609 s |
| episode 核心运行时间 | 0.477553 s |

因此此前的主要瓶颈并非 scope 日志列表复制；真正耗时仍主要来自调度状态和确定性补全的整体深拷贝。C37 只做已证明安全的最小优化，没有删除日志或跳过约束检查。

语义一致性脚本使用相同动作序列 `[2,1,2,1]`，逐步比较 remaining/completed/locked、调度、合法动作、日志、reward、done 及最终结果。优化前后：`J=8.406`、`feasible=True`、`truncated=False`，所有逐步签名一致。

## 4. 完整 26 场景 A/B/C 评价

新增 `run_p3_c37_full_dev_evaluation.py`，每个 episode 完成后立即写入 JSONL，支持 `--resume`，记录 checkpoint hash、场景、seed、reward mode、步数、J、可行性、截断、耗时、动作概率和异常。结果位于 `results/p3_c37_context_copy_and_reward_safety/`。

| 方法 | 场景数 | 平均 J | 可行率 | 截断数 | 超时数 |
|---|---:|---:|---:|---:|---:|
| A legacy | 26 | 5.169038 | 100% | 4 | 0 |
| B rank + legacy | 26 | 5.169038 | 100% | 4 | 0 |
| C rank + relative-IG-v2 | 26 | 5.169038 | 100% | 4 | 0 |

按固定场景类别，三组结果完全相同：

| 类别 | 数量 | 平均 J | 截断数 |
|---|---:|---:|---:|
| MB-only | 8 | 4.913500 | 0 |
| PT-only | 8 | 3.255125 | 4 |
| MB+PT coupled | 8 | 7.716625 | 0 |
| MB+PT independent/other | 2 | 3.656500 | 0 |

所有 78 条 episode 记录均完成，无异常、无超时；PT-only 的 4 个截断被明确保留为截断统计，不当作正常显式完成。

## 5. 349 条排序样本质量审计

审计脚本只读取既有 `rank_pairs_meta.json`，没有重新采集候选：

- 总排序对：349；
- 父事件：150；
- `equal | harmful`：242；
- `beneficial | equal`：60；
- `beneficial | harmful`：42；
- `beneficial | beneficial`：4；
- `harmful | harmful`：1；
- best 标签为 beneficial：106 对，覆盖 65 个父事件。

这确认排序损失确实较多受到 equal-vs-harmful 对影响，但 beneficial 样本并非只来自单一父事件。现有元数据没有保存 best/worst 的 Operator ID，因此无法在不重新采集全量候选的前提下可靠计算 ALT beneficial 与 LOCAL beneficial 的精确数量；报告和 `rank_quality_audit.json` 已明确标记该审计缺口，未虚构该统计。

## 6. 结论

1. v2 奖励安全处罚丢失问题已修复并通过非法、截断和中间合法动作测试。
2. scope 日志浅层容器复制不会改变调度语义，且已完成固定轨迹等价性验证；但 profiling 表明真正热点仍是调度状态/确定性补全深拷贝，不应声称已解决全部性能问题。
3. 26 场景 A/B/C 均已完成，三组平均 J 和逐场景结果完全一致；C36 短程 rank/reward 修复尚未转化为开发集 J 改善。
4. 由于当前没有可验证的开发集收益改善，暂不具备进入 100/300-update PPO 训练或 Risk Gate 训练的条件。下一步应在不改变语义的前提下继续对 `repaired_map`、`machine_schedules` 和确定性补全路径进行受控快照优化，并补充 Operator ID 到排序样本的持久化审计字段。

可复现命令：

```powershell
python scr/experiments/ppo_slr/run_p3_c37_profile.py
python scr/experiments/ppo_slr/run_p3_c37_context_equivalence.py
python scr/experiments/ppo_slr/run_p3_c37_rank_audit.py
python scr/experiments/ppo_slr/run_p3_c37_full_dev_evaluation.py --episode-budget 120
```

