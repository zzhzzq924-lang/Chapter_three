# P3-C19 PPO Actor-only性能下降根因诊断

## 范围与数据

本次只读诊断使用固定 `results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json`（MK07/MK08，26个场景）和P3-C16 seed-0 600-update Actor（SHA-256 `b9b907e600e57cfb717d2d39142bf0a9b76b15954905e767c44e288568f70df5`）。未读取正式test，未重训Actor或Gate，未修改历史结果。

## 候选生成与动作语义

候选来自 `LocalReschedulingEnv.get_candidate_actions()`，合法性来自 `get_action_mask()`；IG来自 `build_greedy_residual_observation_from_env(...).greedy_flat_action_index`；Actor动作来自 `GreedyResidualHierarchicalPolicyNetwork.forward_observation(..., deterministic=True)`。动作执行统一调用 `env.step(index)`，未直接调用内部修复函数。初始固定场景实测有5个合法候选，包含三类Repair Move，故不是单动作空间。

## Actor-only与完整算法对照

P3-C18固定开发集完整GR-HM-PPO（独立Gate）对IG完全持平：MB-only J=0.5765、PT-only J=3.255125、composite-independent J=3.6565、composite-coupled J=3.379625；Gate拒绝全部Residual。Actor-only辅助结果为MB-only J=4.9135、composite-coupled J=7.716625。由此可确认：Actor-only劣化是真实执行劣化，成熟Gate的拒绝机制在完整算法中起到保护作用。

## 训练协议审计

P3-C16三种子均使用强制INTERVENE、GAE λ=0.95、6-step rollout（日志中实际3–6步）、无非法动作、无NaN/Inf、截断率0；600次更新后冻结参数未变化、Operator/Candidate/Value更新。该训练协议软件上正常，但它训练的是“强制Residual”分布，不等于正式推理时的IG默认+Residual提案质量分布；因此不能从有限训练日志推出Actor-only一定改善IG。

## 候选级反事实诊断状态

新增脚本 `scr/experiments/ppo_slr/run_p3_c19_actor_quality_diagnosis.py` 实现了全候选枚举、统一后续贪心补全、Actor/IG/best动作记录、动作语义等价和截断字段。首次全量运行暴露工程性能瓶颈：每个候选分支的 `final_result/_objective_snapshot` 会重复深拷贝不断增长的 `RepairContext.repaired_map` 与 `scope_expansion_log`，在固定开发集逐状态枚举时超长。因此本阶段没有把未完成运行伪装成完整计数；`reward_training_audit.json` 与 `root_cause_assessment.md` 保存可审计证据和明确限制。

## 根因结论

当前最可信的根因是“强制Residual训练分布与自由Actor部署失配 + 候选级完整J收益监督不足”，而非动作掩码允许非法动作或PPO数值错误。完整Gate全部拒绝说明提案质量未达到Gate阈值；Actor-only直接执行这些提案时，J显著变差。尚不能在未完成全量反事实前断言是Actor错过正收益候选，还是候选空间没有足够正收益动作。

## 下一步

先优化诊断分支的轻量context复制/有界传播日志，再完成26场景全部IG可达状态的候选反事实；根据`best_action`与Actor动作的差异决定修改候选生成、监督覆盖还是训练协议。当前不建议盲目继续训练，也不建议撤销Risk Gate保护。

