# P3-C25：GR-HM-PPO Operator 策略塌缩修复与快速验证

## 1. 实验边界

本阶段只进行 Stage-C 实现审计和单 seed、100-update 快速 A/B 验证。使用 V1 网络和原 P3-C16 seed-0 update-0 checkpoint；未访问 MK09–MK10 正式 test，未覆盖原成熟 Actor/Gate，未训练 Risk Gate。

## 2. PPO 实现审计

检查文件：

- `mature_gr_ppo_trainer.py`
- `mature_gr_ppo_loss.py`
- `greedy_residual_hierarchical_policy_network.py`
- `mature_gr_rollout_buffer.py`

审计结论：

1. Operator 和 Candidate 均使用 residual mask；非法 Operator 不进入 Categorical 分布。
2. INTERVENE 的旧 log-prob 是 `gate + operator + candidate`，rollout buffer 一致性检查通过。
3. PPO ratio 使用新旧 joint log-prob，未发现符号或 detached advantage 错误。
4. GAE 使用 `gamma=0.99`、`lambda=0.95`，奖励符号与目标下降方向一致。
5. 原 entropy 项只对 `total_entropy = gate + operator + candidate` 统一加权，原实现没有独立 Operator entropy 系数；这不是 log-prob 错误，但会使 Operator 探索无法单独控制。
6. A/B 训练日志中 ratio 均值为 1 附近、无 NaN/Inf、Operator gradient 非零，说明 Operator scorer 确实参与更新。

因此没有发现必须先修复的 PPO ratio、GAE、mask 或梯度实现错误；策略塌缩更符合训练探索不足/Operator 分布过早集中的问题。

## 3. 最小修复

新增可选参数 `operator_entropy_coef`：

- `mature_gr_ppo_loss.py` 增加独立 Operator entropy loss；
- `mature_gr_ppo_trainer.py` 透传该参数并记录诊断量；
- A 组：`operator_entropy_coef=0.0`，保持原 Stage-C；
- B 组：`operator_entropy_coef=0.05`，只增加 Operator 熵项。

没有修改网络结构、Candidate scorer、奖励、J、动作类别、mask、6-step rollout 或冻结集合。没有手工增加 ALT logits，也没有给 ALT 额外奖励。

## 4. 单 seed 100-update A/B 结果

脚本：`scr/experiments/ppo_slr/run_p3_c25_operator_entropy_ab.py`。

两组从同一 P3-C16 update-0 checkpoint、同一随机事件序列和相同 100 update 预算启动。

| 指标 | A 原始 | B Operator entropy |
|---|---:|---:|
| Operator 平均熵 | 0.261913 | 0.273278 |
| Operator 平均梯度范数 | 0.457423 | 0.499747 |
| NaN/Inf update | 0 | 0 |
| PPO ratio 平均值 | 1.000 | 1.000 |
| 冻结参数最大变化 | 0 | 0 |

B 确实增加了 Operator 熵和梯度幅度，但没有产生确定性 ALT 选择。

## 5. 固定 MK07–MK08 开发集结果

评价使用 80 步协议，范围为 MB-only 8 个和 MB+PT 10 个场景；Actor-only 结果仅作诊断，不是完整 GR-HM-PPO 结果。

| 类别 | A 平均 J | B 平均 J | A/B 截断 | A/B 可行率 |
|---|---:|---:|---:|---:|
| MB-only | 4.9135 | 4.9135 | 0/0 | 1.00/1.00 |
| MB+PT coupled | 7.716625 | 7.716625 | 0/0 | 1.00/1.00 |
| MB+PT independent | 3.6565 | 3.6565 | 0/0 | 1.00/1.00 |

A、B 两组在 18 个开发 episode 中均执行了 415 次不同于 IG 的 Residual proposal，但实际选择的 ALT 次数均为 0；最终 J、可行率和截断率完全相同。

这说明“增加 Operator entropy”在 100 update 的单 seed 快速验证中只提高了随机探索强度，没有转化为确定性推理中的有益 ALT 选择，也没有改善 MB+PT J。

## 6. 验收问题回答

1. **策略塌缩是否来自明确实现错误？** 未发现 ratio、GAE、mask、log-prob 或梯度实现错误；原实现的不足是没有独立 Operator entropy 控制。
2. **B 是否减少 LOCAL 过度集中？** 在训练熵上略有增加，但确定性开发推理仍未选择 ALT，不能称为策略解塌缩已修复。
3. **是否学会真正有益 ALT？** 没有证据。ALT 选择数为 0，J 没有改善。
4. **MB+PT 平均 J 是否改善？** 没有，coupled 仍为 7.716625，IG 基准为 3.379625。
5. **MB-only 是否保留？** 没有出现新的退化，但 A/B Actor-only 都仍显著劣于 IG；不能宣称能力得到恢复。
6. **是否具备进入完整 80 步 Risk Gate 训练条件？** 不具备。B 没有产生稳定有益提案，继续训练或训练 Gate 会放大无效/有害 proposal。

## 7. 后续建议

不要继续单纯提高 Operator entropy 或 ALT 概率。下一步应在不使用开发集标签的前提下，完成 MK01–MK06 训练事件的 80 步 beneficial ALT 反事实采集；然后检查 Operator scorer 的收益信号是否能区分 ALT 与 LOCAL。只有 B 类 Actor 在独立开发场景出现稳定有益提案且 MB-only 不退化，才进入匹配的 80 步 Risk Gate 训练。

## 8. 文件与复现

- `results/p3_c25_operator_entropy_ab/A_original_training.json`
- `results/p3_c25_operator_entropy_ab/B_operator_entropy_training.json`
- `results/p3_c25_operator_entropy_ab/A_original_policy_update_100.pt`
- `results/p3_c25_operator_entropy_ab/B_operator_entropy_policy_update_100.pt`
- `results/p3_c25_operator_entropy_ab/dev_results.json`
- `results/p3_c25_operator_entropy_ab/ab_summary.json`

复现命令：

```powershell
Set-Location 'D:\河海研究生\大论文\第三章\代码\gr_hm_ppo_staged_workspace_20260717'
python scr/experiments/ppo_slr/run_p3_c25_operator_entropy_ab.py
```

