# P3-C36：Reward 对齐与有效 ALT 学习修复报告

## 1. 范围与资产保护

本阶段基于最终 2.99 成熟资产和 P3-C16 update-0 checkpoint，未读取 MK09--MK10，未修改成熟 checkpoint、V1 状态空间、综合目标 J、物理约束或 Risk Gate。C35 的结果目录保持不变；C36 输出位于 `results/p3_c36_effective_alt_training/`。本阶段只进行了短程 A/B/C 训练，不宣称正式性能结论。

## 2. 修复内容

### 2.1 反事实奖励状态对齐

在 `scr/experiments/ppo_slr/local_rescheduling_env.py` 的 `step()` 中，先在动作执行前计算并缓存当前状态的 IG 与 Residual 对照，再调用 `apply_repair_move()` 更新 context。`_counterfactual_gain()` 现返回结构化结果 `{valid, gain, ig_J, action_J, reason}`；异常、无效动作和非有限目标不再静默转换成 IG。`_apply_optional_reward_mode()` 只消费本步缓存，不在 context 已变化后重算。

新增 `relative_ig_quality_reward_v2`：保留非法/截断/不可行处理，以 `0.25 * clip(gain,-1,1)` 提供动作级反馈；显式完成且完整可行时再提供终局质量反馈，固定成功奖励 `+1` 不再覆盖调度质量差异。日志同时保留原 dense `previous_J-current_J`，便于审计。

真实对齐测试结果（`reward_alignment_test.json`）：

| 场景 | IG J | Residual J | gain | 实际额外 reward | 对齐 |
|---|---:|---:|---:|---:|---|
| `mk03_td135_m8_d4_rho1.25_s20261136_PT_only` | 0.275 | 0.291 | -0.0125490 | -0.00313725 | 通过 |

该有害 ALT 在执行前缓存的 gain 与 step 日志完全一致，证明列表变化不会污染本步奖励。

### 2.2 相对 IG 的排序数据

`run_p3_c35_operator_candidate_reward_joint_fix.py`（由 C36 wrapper 调用）现在以同一状态的 IG 为参照：Residual 严格优于 IG 的候选标为 beneficial，严格劣于 IG 的候选标为 harmful，等价候选保留为 equal；仅在没有跨 IG 对照时才使用 Residual 内部 best/worst。这样不再把“最好 Residual”错误地当作普遍 beneficial。

### 2.3 跨 Operator 的 PPO 排序保持项

`greedy_residual_rank_loss.py` 增加联合 Operator+Candidate log-prob 的 pairwise loss：

`L_rank = -logsigmoid(logp_beneficial - logp_harmful)`。

`greedy_residual_ppo_trainer.py` 在 PPO 总损失中加入可配置 `rank_loss_coefficient=0.1`，只对可训练的 Operator/Candidate 参数产生梯度，冻结 global encoder 与 gate scorer。旧 A 组系数为 0，B/C 组为 0.1；原 PPO clipping、GAE、6-step rollout、4 epoch 和动作掩码未改变。

## 3. 真实 V1 梯度测试

脚本：`scr/experiments/ppo_slr/run_p3_c36_unit_tests.py`。该测试加载真实 V1 网络和 P3-C16 update-0，而不是 DummyPolicy。75 个去重排序对中，9 个为同 Operator Candidate 对，66 个为跨 Operator 对。

| 指标 | 结果 |
|---|---:|
| Candidate log-prob 差（更新前→后） | -0.683336 → -0.635405 |
| Operator log-prob 差（更新前→后） | 6.960961 → 7.031639 |
| Operator 参数变化 | 7.441e-4 |
| Candidate 参数变化 | 1.678e-3 |
| Candidate gradient norm | 2.37463 |
| Operator gradient norm | 0.0113245 |
| frozen global/gate 最大变化 | 0 / 0 |

两类 log-prob 差均朝 beneficial 动作方向改善，Candidate 梯度非零，冻结层严格不变。该测试证明梯度路径存在，但不等于已证明开发集泛化收益。

## 4. 短程 A/B/C 训练

脚本：`scr/experiments/ppo_slr/run_p3_c36_effective_alt_training.py`。三组从同一个 P3-C16 update-0、同一随机种子和同一训练事件顺序启动：

- A：legacy reward，rank coefficient 0；
- B：legacy reward + 跨 Operator rank loss；
- C：`relative_ig_quality_reward_v2` + 跨 Operator rank loss。

本次完成 10 updates、24 个训练事件上限；排序采样请求 150 个事件，实际得到 349 条排序对、150 个父事件。checkpoint、hash、每次 update 日志和预训练日志均已保存。三组均使用原 6-step PPO rollout、4 个 PPO epoch和 80 步环境上限。

完整短程日志：`results/p3_c36_effective_alt_training/training_logs.json`；排序元数据：`rank_pairs_meta.json`；预训练日志：`pretraining_logs.json`。

## 5. 开发集检查

已对固定 dev manifest 的前 2 个场景完成 A/B/C 一致性检查（每组 2 条，共 6 条）：三组平均 J 均为 4.204，均可行、未截断，各执行 4 次非 IG 干预。该小样本结果未显示 C36 短程训练已产生可宣称的性能改善，因此不训练 Risk Gate，不进行正式对比实验。

`run_p3_c36_full_dev_evaluation.py` 已提供完整 26 场景复现入口。尝试运行完整评价时，现有 `copy_repair_context()` 对累计 `scope_expansion_log` 的深拷贝成为主要瓶颈，运行被中止，未将不完整结果伪装成完整开发集结论。该问题属于既有性能风险，未在本阶段通过跳过约束或删除日志修复。

## 6. 代码与测试文件

- `scr/experiments/ppo_slr/local_rescheduling_env.py`
- `scr/experiments/ppo_slr/greedy_residual_rank_loss.py`
- `scr/experiments/ppo_slr/greedy_residual_ppo_trainer.py`
- `scr/experiments/ppo_slr/run_p3_c35_operator_candidate_reward_joint_fix.py`（C36 共用的修正数据/训练管线）
- `scr/experiments/ppo_slr/run_p3_c36_effective_alt_training.py`
- `scr/experiments/ppo_slr/run_p3_c36_unit_tests.py`
- `scr/experiments/ppo_slr/run_p3_c36_reward_alignment_test.py`
- `scr/experiments/ppo_slr/run_p3_c36_full_dev_evaluation.py`

所有新增脚本已通过 `python -m py_compile`。

## 7. 结论与边界

1. 原先的状态错位确实存在；已修复并由真实有害 ALT 对齐测试确认。
2. V1 Candidate/Operator 梯度路径并非断路；真实网络可提高 beneficial 相对 log-prob，同时保持冻结参数不变。
3. 相对 IG 的标签和 C36 v2 奖励已区分 beneficial、harmful、equal 与 invalid，避免把等价或无效动作误当有害。
4. 10-update A/B/C 短程训练尚未证明最终 J 改善；dev 检查结果相同，不能据此声称 Actor 已学会有效 ALT。
5. 完整 26 场景评价仍需先处理深拷贝性能瓶颈并重新运行；本报告不访问正式 test，也不把截断补全冒充正常策略成功。
6. 在完成完整 dev 评价并确认有益提案可重复前，不具备进入新 Risk Gate 训练或正式性能实验的条件。

可复现命令（工作目录为 staged workspace）：

```powershell
python scr/experiments/ppo_slr/run_p3_c36_reward_alignment_test.py
python scr/experiments/ppo_slr/run_p3_c36_unit_tests.py
python scr/experiments/ppo_slr/run_p3_c36_effective_alt_training.py --updates 10 --rank-epochs 10 --train-limit 24 --dev-limit 2 --rank-events 150
python scr/experiments/ppo_slr/run_p3_c36_full_dev_evaluation.py
```

