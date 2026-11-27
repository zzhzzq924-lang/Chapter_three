# P3-C26 长轨迹连续训练报告

## 结论摘要

本阶段已实际完成单随机种子、300 update 的 A/B 配对训练，严格使用 V1 成熟网络、6-step rollout、4 次 PPO epoch、80-step 环境上限和强制 INTERVENE 训练协议。A 组每个 rollout 后重新初始化事件；B 组在 rollout 未结束时保留同一环境并继续下一批。两组均从 P3-C16 update-0 checkpoint 启动，冻结参数哈希前后一致。

B 组确实覆盖了第 7–80 个决策步，但在固定 MK07–MK08 开发集上没有改善最终 Actor-only J，MB+PT 平均 J 反而高于 A/原 update-0。因此本阶段没有继续到 600 update，也没有训练 Risk Gate；当前证据不足以进入完整 Gate 训练。

## 1. 实现与协议

新增代码：

- `scr/experiments/ppo_slr/run_p3_c26_long_horizon_training.py`
- `scr/experiments/ppo_slr/run_p3_c26_dev_evaluation.py`

训练器 `mature_gr_ppo_trainer.py` 增加了 `reset_env` 和 `collect_final_result` 参数，以及 `update_epochs(buffer, epochs=4)`。旧调用默认行为不变。C26 中 `reset_env=False`，环境由外层只在新 episode 开始时创建；rollout 边界不设置 `done`。`update_epochs` 对同一 buffer 重复计算新 log-prob、ratio 和 clipped loss，buffer 内 old log-prob 不改变。

确定性 `final_result()` 被从训练 rollout 的诊断路径延后，避免将右移补全当成策略步；开发集评价仍调用原 `run_episode(..., max_repair_steps=80)`。

## 2. 数据与资产

- 训练 manifest：`results/p3_c16_150_event_full_gr_hm_ppo/manifests_v2/p3_c16_train_150_manifest.json`
- 开发 manifest：`results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json`
- 训练事件数：150；固定开发事件数：26。
- 起点：`results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_0.pt`
- 起点 SHA-256：`0a157df9559c381201adc8c6b790038411d0bbd34d9442077f99039d4ed9e2d5`
- 未读取 MK09–MK10，未覆盖原成熟 Actor/Gate。

## 3. 训练结果

| 组别 | updates | 环境步数 | episode数 | 1–6步 | 7–20步 | 21–40步 | 41–80步 | 耗时(s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A reset-per-rollout | 300 | 1713 | 300 | 1713 | 0 | 0 | 0 | 224.36 |
| B continuous-episode | 300 | 1509 | 125 | 712 | 655 | 110 | 32 | 195.49 |

A 的每个 update 都采集新 episode；B 平均每个 episode 约 12.1 个环境步，证明状态跨 rollout 保留。两组训练均无 rollout 截断、非法动作或 NaN/Inf；所有训练步均为 INTERVENE，未执行 ACCEPT。

每个 rollout 均执行 4 次 PPO update。300 update 的平均 `approx_kl` 为 A=`1.008e-05`、B=`1.471e-05`，平均 clip fraction 均为 0；训练日志记录了每轮 loss、ratio、KL、clip fraction、梯度及冻结组诊断。

冻结组（`global_encoder`、`gate_scorer`、`external_gate_model`、`gate_reference_policy`）前后哈希完全相同。A/B 的 Operator、Candidate 和 Value head 按正常 PPO 路径更新。

检查点：

- `results/p3_c26_long_horizon_training/A_reset_per_rollout/policy_update_{0,100,300}.pt`
- `results/p3_c26_long_horizon_training/B_continuous_episode/policy_update_{0,100,300}.pt`

未生成 600-update checkpoint：按照预先约定，300 update 后若开发集没有改善则停止扩展训练。

## 4. 固定开发集 Actor-only 评价

三种模型均在同一 26 个 MK07–MK08 开发场景、同一 80-step 协议下评价。结果文件：`results/p3_c26_long_horizon_training/dev_results.csv`。

| 模型 | MB-only 平均J (8) | PT-only 平均J (8) | MB+PT 平均J (10) | 全部平均J | 可行率 | PT截断数 |
|---|---:|---:|---:|---:|---:|---:|
| P3-C16 update-0 | 4.913500 | 3.255125 | 6.904600 | 5.169038 | 100% | 4 |
| A reset update-300 | 4.913500 | 3.255125 | 6.904600 | 5.169038 | 100% | 4 |
| B continuous update-300 | 5.051625 | 3.255125 | 7.015100 | 5.254038 | 100% | 4 |

相对 P3-C16 update-0，B 的 MB-only J 增加 0.138125，MB+PT J 增加 0.110500；PT-only 数值相同。A 与起点在该开发集上完全相同。这里的 J 是 Actor-only 诊断，不是完整 `IG → Actor proposal → 独立 Risk Gate` 的正式 GR-HM-PPO 结果。

## 5. 长期收益学习判断

B 组覆盖了 A 没有访问的后期状态（7–80步），因此连续状态保留机制和 Value bootstrap 已被真实执行验证。但仅凭这 300 update，后期覆盖没有转化为开发集收益：MB+PT 和 MB-only 均变差。当前不能将 ALT 次数、Entropy 或 loss 变化解释为长期收益学习成功。

本阶段未修改奖励函数。下一步如继续研究，应先对 B 的后期状态奖励与完整 episode 最终 J 做相关性诊断，确认 `previous_J-current_J` 在中后期是否提供可区分信号；在此之前不应训练新 Gate 或继续盲目增加 update。

## 6. 验收结论

1. 完整 episode 连续学习机制已实现并通过 300-update 真实运行；B 组确实跨越多个 6-step rollout。
2. 4-epoch PPO 更新、GAE/bootstrap、冻结参数和 80-step 环境上限均按协议执行。
3. 连续训练没有改善固定开发集 Actor-only J，且 MB-only 能力出现轻微退化。
4. 因此暂不进入 600-update 三种子扩展，也不恢复新的 Risk Gate 训练。
5. 当前最合理的后续工作是奖励/长期回报一致性诊断与训练状态覆盖分析，而不是修改动作概率或人为提高 ALT 选择。

可复现命令（训练）：

```powershell
$env:P3_C26_UPDATES='300'
$env:P3_C26_SKIP_EVAL='1'
python scr/experiments/ppo_slr/run_p3_c26_long_horizon_training.py
```

可复现命令（固定开发集评价）：

```powershell
python scr/experiments/ppo_slr/run_p3_c26_dev_evaluation.py
```


