# P3-C19 根因评估

## 证据

- P3-C18 固定开发集完整算法所有Residual均被Gate拒绝，结果与IG相同；Actor-only在 MB-only 和 composite-coupled 上分别为 4.9135 与 7.716625，而完整算法为 0.5765 与 3.379625。
- P3-C6 同一 8 个 composite-coupled 场景的 C-ECT 均值为 3.379625，与IG一致，说明简单规则没有额外改善空间的证据并不等于Actor没有可选动作。
- P3-C16 三个种子的训练日志显示：600 updates、6-step rollout（实际短episode为3–6步）、强制INTERVENE、GAE λ=0.95、非法动作0、损失/梯度有限；训练阶段与自由Actor部署分布不同。
- P3-C19 脚本首次尝试沿全部26个开发场景枚举候选并逐分支右移补全；运行中发现环境的逐候选完整补全会在 `local_rescheduling_env._objective_snapshot` → `greedy_candidate_oracle.complete_remaining_by_right_shift` → `candidate_move_generator.copy_repair_context` 深拷贝增长的 `repaired_map/scope_expansion_log`，导致候选级实验超长。该工程瓶颈已记录，未将未完成的全量枚举冒充完成。
- 首个固定场景 `mk07_td467_m2_d2_rho1.25_s20261149_MB_only` 的真实环境初始状态有5个合法候选（ALT_MACHINE_INSERT、KEEP_RIGHT_SHIFT、LOCAL_REINSERT及其机器变体），IG索引为0，说明候选空间并非只有IG一个动作。

## 判断

最主要原因是训练/部署协议失配与候选级收益监督缺失的组合：Stage C在强制Residual分布上更新Operator/Candidate，而Actor-only部署直接承担每个提案的后果；P3-C16没有证明自由Actor选择了相对于IG有正完整J收益的动作。完整Gate拒绝提案反而保护了成熟IG，因此不能把完整算法退化归因于Gate本身。

尚不能仅凭现有日志区分“Actor错过更好候选”与“候选执行后的完整J没有收益”；该区分需要修复候选枚举的工程性能后完成全量逐候选反事实。当前报告明确将此项列为未完成诊断，而不是虚构计数。

## 推荐修复顺序

1. 优先优化诊断路径：候选分支使用轻量RepairContext复制/有界日志，避免在每个分支调用完整 `_objective_snapshot` 的重复深拷贝；保留原环境语义不变。
2. 在固定开发集上完成每个IG可达状态的全部合法候选反事实，记录`best_action`、Actor动作、完整J、可行性和截断原因。
3. 只有在证实存在大量“Actor未选中的正收益候选”后，才调整候选覆盖/监督数据；若候选本身无正收益，则优先改候选生成与奖励归因，不盲目重训。

正式test未访问。

