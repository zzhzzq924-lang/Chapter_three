# P3-C20 PPO Actor动作质量诊断与根因确认

## 1. 范围与协议

使用固定 `results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json` 的 26 个 MK07–MK08 开发场景；未读取正式 test，未训练或修改 Actor/Risk Gate。Actor checkpoint 为 P3-C16 seed-0 600-update，SHA-256：`b9b907e600e57cfb717d2d39142bf0a9b76b15954905e767c44e288568f70df5`。

诊断脚本现在复用 P3-C18 正式 `actor_proposal()`：当存在 Residual 候选时强制 `INTERVENE`，使用双层 mask；不存在 Residual 时使用 IG。异常不再静默改成 IG，而写入 `diagnostic_errors.jsonl`。反事实分支统一沿 IG 后续策略运行，终止上限恢复为 40 步，与 P3-C18 `run_episode(..., "actor_only")` 一致。

## 2. 推理协议一致性

新增 `results/p3_c20_counterfactual_full/protocol_consistency.json`，对两个固定 MB-only 开发场景逐步比较原 P3-C18 `run_episode` 和新诊断协议：

| 场景 | 原动作序列 | 新协议动作序列 | 步数 | 最终 J | 结论 |
|---|---|---|---:|---:|---|
| mk07_td467_m2_d2_rho1.25_s20261149_MB_only | [2,1,2,1] | [2,1,2,1] | 4 | 8.406 | 一致 |
| mk07_td467_m2_d2_rho1.25_s20261149_PT_only | [0] | [0] | 1 | 0.002 | 一致 |

因此 P3-C19 原先使用 `forward_observation()` 的协议问题已修正；当前候选反事实中的 Actor 动作不再把 Actor 内部 ACCEPT 分支误当成正式 Residual 提案。

## 3. 复制性能与等价性

新增 `clone_env()`：共享构造阶段只读输入，复制 RepairContext、候选、mask、TwinState 和其他可变环境状态；不删除约束日志、不跳过约束检查。与 `copy.deepcopy(LocalReschedulingEnv)` 对同一分支比较：

- 短分支耗时：0.09974 s → 0.09415 s，约 1.06×；
- 4 步 transition trace 完全一致；
- reward、done、最终 J、feasible、truncated 全部一致（J=0.249）；
- 长 PT-only 分支的主要耗时不是复制，而是 `_objective_snapshot`/`complete_remaining_by_right_shift`：41 次 snapshot，累计 15.78 s，占环境 transition 15.49 s。

详见 `results/p3_c20_counterfactual_full/performance_profile.json`。因此本阶段没有使用会改变环境语义的“跳过中间评价”优化。

## 4. 完整逐候选实验

26 个场景共得到 551 个 IG 可达决策状态、1271 个合法候选记录，全部按固定顺序保存到：

- `actor_vs_best_candidate_v2.csv`
- `counterfactual_candidate_results_v2.csv`
- `final_summary_v2.json`

`scenario_mode` 以 manifest 字段为准；manifest 的 `event_type` 对这些复合数据统一为 `MB+PT`，不能用它替代 `scenario_mode`。

| 模式 | 状态数 | 正常可行且未截断 | 存在严格优于 IG 的状态 | Actor 严格优于 IG | Actor 与 IG 等价 | Actor 劣于 IG |
|---|---:|---:|---:|---:|---:|---:|
| MB-only | 176 | 16 | 0 | 0 | 12 | 4 |
| PT-only | 164 | 4 | 0 | 0 | 4 | 0 |
| MB+PT | 211 | 51 | 3 | 0 | 47 | 4 |
| 合计 | 551 | 71 | 3 | 0 | 63 | 8 |

全量状态中 480 个状态的 IG 分支在统一 40 步协议下不可作为收益比较样本（主要为截断）；它们仍被保留并单独统计，没有被当作成功或失败收益。

在 71 个可比较状态的 248 个可行候选中，仅 4 个候选严格优于 IG，全部来自 MB+PT；对应 3 个状态。Actor 没有在这 3 个状态中取得严格收益：其中 3 个状态选中了与 IG 最终 J 相同的等价动作，未选中真正更优候选。说明“候选空间完全没有更优动作”不是全局结论，但更优候选非常稀少。

## 5. 代表性真实证据

场景 `mk07_td467_m2_d2_rho1.25_s20261149_MB_only` 的首个 IG 可达状态有 5 个合法候选。统一 IG 后续补全结果：

- IG：J=0.249；
- Actor proposal（动作 2，LOCAL_REINSERT）：J=3.443；
- 最优候选：动作 0，J=0.249。

这证明 Actor-only 的单步动作确实可以造成实质性劣化，而不是动作编号不同但调度等价。另一方面，三处“存在更优候选”的 MB+PT 状态中，Actor 动作与 IG 最终调度等价，说明也存在动作语义冗余。

## 6. 根因判断

证据支持的根因排序如下：

1. **PPO 动作选择质量不足（首要）**：在有严格更优候选的状态中，Actor 没有选中收益候选；在代表性 MB-only 场景中，Actor 直接把 J 从 0.249 推到 3.443。P3-C18 的 Actor-only 最终均值也显著劣于 IG（MB-only 4.9135 vs 0.5765；composite-coupled 7.716625 vs 3.379625）。
2. **训练/部署分布不一致（重要诱因）**：P3-C16 Stage C 使用强制 INTERVENE 训练，而正式 Actor-only 逐步承担 Residual 后果；训练日志虽无非法动作、NaN/Inf，但不能证明自由提案策略已学会相对 IG 的完整 J 优势。
3. **候选空间改善机会有限（次要但真实）**：248 个可行候选中只有 4 个严格优于 IG；因此单纯扩大候选数量未必解决问题，需要先保证收益候选被覆盖和被 Actor 识别。
4. **环境评价不是主要根因**：原成熟协议与新协议动作序列、reward/done/J 一致；优化复制路径与基线 trace 完全一致。环境存在大量 40 步截断，限制了可比较样本，但不能解释已完成样本中的明确单步劣化。

## 7. 下一步建议

先不要重新训练。优先使用上述逐候选数据检查 Operator/Candidate 的条件概率与 mask 后排名，建立“正收益候选覆盖率”诊断；随后再决定是增加收益候选覆盖、调整强制 Residual 训练采样，还是仅保留成熟 Risk Gate 保护。正式性能结论仍应使用完整 Actor+独立 Gate，而不能用 Actor-only 均值代替。

## 8. 可复现与资产保护

运行：

```powershell
$env:P3_C20_OUT='results/p3_c20_counterfactual_full'
python scr/experiments/ppo_slr/run_p3_c19_actor_quality_diagnosis.py
python scr/experiments/ppo_slr/run_p3_c20_protocol_consistency.py
```

测试脚本 `tests/test_p3_c20_protocol_and_clone.py` 已通过直接调用（当前环境未安装 pytest）。原 P3-C16 至 P3-C19 结果未覆盖，正式 test 未访问。

