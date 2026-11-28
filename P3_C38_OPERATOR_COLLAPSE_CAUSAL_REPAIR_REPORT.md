# P3-C38：LOCAL 策略塌缩根因与定向修复报告

## 1. 实验边界

本阶段基于 C37 commit `90281a4d95f4aac5a6438533845ad53e43437246`，只使用 MK01--MK08 训练/开发资产，未访问 MK09--MK10，未覆盖最终 2.99 成熟模型，也未训练 Risk Gate。

## 2. Operator 审计结论

脚本：`run_p3_c38_operator_audit.py`。在 C36 update-10 checkpoint、固定 MK07--MK08 26 个场景中，共记录 739 个真实决策状态：

- 187 个状态存在合法 `ALT_MACHINE_INSERT`；
- 这 187 个状态全部选择 `LOCAL_REINSERT`；
- ALT 实际选择次数为 0；
- `ACTION_MAPPING_INCONSISTENT` 为 0；
- 每个模型平均合法 ALT 数约 0.326，合法 LOCAL 数约 0.995，合法 KEEP 数约 0.995；
- 平均 `P(ALT)-P(LOCAL)`：A=-0.9641，B=-0.9468，C=-0.9458。

因此根因不是 ALT 候选无法生成，也不是 flatten/mask 映射错误，而是 Operator scorer 在 ALT 合法时持续给 LOCAL 更高分。排序监督虽改变了概率差，但没有跨过确定性动作选择边界。

## 3. 349 条排序样本动作归属

重新按固定 150 个 MK01--MK06 父事件和原有候选评价协议生成完整元数据，未改变 J 或动作合法性。349 条排序对的主要分布：

| best 动作/标签 | worst 动作/标签 | 数量 |
|---|---|---:|
| LOCAL / equal | ALT / harmful | 238 |
| ALT / beneficial | LOCAL / equal | 56 |
| ALT / beneficial | ALT / harmful | 34 |
| KEEP / beneficial | ALT / harmful | 8 |
| KEEP / beneficial | ALT / equal | 4 |
| KEEP / beneficial | ALT / beneficial | 3 |
| ALT / beneficial | LOCAL / beneficial | 1 |
| ALT / equal | LOCAL / harmful | 4 |
| ALT / harmful | LOCAL / harmful | 1 |

汇总：ALT 为 best 且 beneficial 的样本 91 条；LOCAL 为 best 且 beneficial 的样本 0 条；同一 Operator 内 Candidate 对 34 条。样本明显由 `LOCAL/equal > ALT/harmful` 主导，解释了联合损失只改变概率而不改变确定性动作的原因。

## 4. 训练机制修改

### 4.1 分层损失

`greedy_residual_rank_loss.py` 新增：

- `compute_operator_value_rank_loss()`：仅比较 Operator log-prob，不混入 Candidate log-prob；当 ALT/LOCAL 的可靠收益方向相反时自动反向监督。
- `compute_candidate_value_rank_loss()`：仅比较同一 Operator 下不同候选机器的 Candidate log-prob；不同 Operator 或只有单候选时不构造 Candidate 对。

PPO 总损失保持：

`PPO loss + 0.1 × (Operator rank loss + Candidate rank loss)`。

### 4.2 平衡采样

`greedy_residual_ppo_trainer.py` 新增 `sample_balanced_rank_batch()`，每个 PPO update 最多采样 32 条，按 beneficial ALT、safe/equal over harmful、同 ALT Operator Candidate 三类轮转，并优先限制同一父事件重复贡献。PPO 6-step rollout、4 epoch、80 步环境、学习率、GAE 和冻结参数均保持不变。

## 5. 真实 V1 100-update 训练

三组均从同一 P3-C16 update-0 checkpoint、同一随机种子和完整 150 个 MK01--MK06 事件池启动：

- A：legacy PPO；
- B：分层 Operator/Candidate rank + legacy PPO；
- C：分层 rank + `relative_ig_quality_reward_v2` PPO。

已保存 update-0、rank-pretrained、update-10、update-50、update-100 checkpoint，以及完整训练日志。训练实际使用 349 条排序对；100 updates 仅产生 600 个环境交互步，不能解释为 150 个父事件均已完整覆盖。

## 6. 100-update 后 Operator 审计

使用 update-100 checkpoint 重新审计同一 26 场景：

- 三组仍为 739 个决策状态、187 个 ALT 合法状态；
- 三组 ALT 选择次数仍为 0；
- 三组 ALT 合法状态仍全部选择 LOCAL；
- 映射不一致仍为 0；
- 平均 `P(ALT)-P(LOCAL)`：A=-0.9666，B=-0.9364，C=-0.9381。

B/C 的概率差略有改善，但没有改变确定性动作，因此本次分层监督尚未修复实际策略塌缩。

## 7. 26 场景开发集评价

使用 update-100 checkpoint，固定 80 步协议，三组各 26 场景，共 78 个 Episode：

| 方法 | 平均 J | 可行率 | 截断数 |
|---|---:|---:|---:|
| A legacy | 5.169038 | 100% | 4 |
| B 分层 rank + legacy | 5.169038 | 100% | 4 |
| C 分层 rank + v2 reward | 5.169038 | 100% | 4 |

类别均值（三组完全相同）：MB-only 8 组为 4.913500；PT-only 8 组为 3.255125（4 个截断）；MB+PT coupled 8 组为 7.716625；independent 2 组为 3.656500。没有出现可宣称的 J 改善。

## 8. 根因判断与后续建议

已排除：

1. ALT 候选生成不足（187 个状态可选）；
2. 双层 mask 或 flat-index 映射错误（0 次 mapping inconsistency）；
3. Candidate 单独梯度完全断路（C36 真实梯度测试已通过）。

仍然存在的主要原因：

1. 训练排序样本中 238/349 为 LOCAL/equal 对 ALT/harmful，Operator 监督方向高度不平衡；
2. 100-update 只有 600 环境步，真实状态覆盖不足；
3. Operator scorer 的确定性 margin 仍约 -0.94，rank loss 未把 ALT 推过选择边界；
4. Candidate 价值学习不是当前第一瓶颈，因为 ALT 在 Operator 层即被排除。

因此不应直接进入 Risk Gate 训练，也不应仅通过继续增加 update 数量宣称修复成功。下一阶段应优先建立按 Operator 方向平衡、按父事件分组的监督批次，并在真实 ALT beneficial 状态上执行可验证的 Operator margin 学习；同时保留 C38 的 100-update 失败对照。

可复现命令：

```powershell
python scr/experiments/ppo_slr/run_p3_c38_operator_audit.py
python scr/experiments/ppo_slr/run_p3_c38_controlled_training.py --updates 100 --rank-epochs 20
python scr/experiments/ppo_slr/run_p3_c37_full_dev_evaluation.py
```

