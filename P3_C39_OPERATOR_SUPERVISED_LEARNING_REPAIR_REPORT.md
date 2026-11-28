# P3-C39：Operator 监督学习机制专项修复报告

## 1. 范围与停止条件

本阶段基于 C38 commit `8a0acb2cb214b59a962fe9b83b62f58b3930b294`，只使用 MK01--MK06 监督数据和 MK07--MK08 冻结开发数据，未访问 MK09--MK10，未修改最终 2.99 成熟模型或 Risk Gate。

按照任务要求，先完成损失过滤、循环采样器、两阶段真实 V1 监督预训练和独立父事件验证。由于独立验证没有改善，未继续接入新的 100-update PPO，也未训练 Risk Gate。

## 2. Operator/Candidate 损失修复

`greedy_residual_rank_loss.py` 已修复：

- Operator loss 跳过 `bop == hop` 的同 Operator 比较；
- Candidate loss 只保留 `bop == hop and bcan != hcan`；
- 无有效样本时返回 `loss_tensor=None, pair_count=0`，不再用 0.693147 的无效项污染平均损失；
- 分别返回 Operator/Candidate margin 和 loss。

新增 `operator_rank_sampler.py` 的 `CyclicGroupedRankSampler`：

- positive ALT / negative ALT / ALT 内部 Candidate 三个池；
- 固定 seed 为 `training_seed + 1000003`；
- 游标跨 update 持续推进，池耗尽后重新打乱；
- 默认配额 12/12/8，最多 32 条；
- 同一父事件在同批次内优先不重复。

`GreedyResidualPPOTrainer.run_update()` 在 4 个 PPO epoch 之前只采样一次排序批次，四个 epoch 复用该批次，下一个 update 继续推进游标，并记录 sample IDs、父事件数和三类计数。

## 3. 真实网络测试

新增：

- `tests/test_p3_c39_rank_loss.py`
- `tests/test_p3_c39_rank_sampler.py`

实际测试结果：

- Operator 过滤后的 pair_count 与 `bop != hop` 精确一致；
- Candidate pair_count 与 `bop == hop and bcan != hcan` 精确一致；
- sampler 相同 seed 100 个 batch 可复现；
- 连续 batch 不再固定为同一批；
- global encoder 和 gate scorer 的参数变化为 0。

pytest 未安装，因此使用直接 Python 调用完成测试函数，并通过 `py_compile` 检查全部新增代码。

## 4. 349 条样本的动作归属

重新使用固定 150 个 MK01--MK06 父事件和原候选评价协议生成完整元数据，共 349 条排序对：

- `ALT beneficial vs LOCAL equal`：56；
- `ALT beneficial vs ALT harmful`：34；
- `LOCAL equal vs ALT harmful`：238；
- `KEEP beneficial vs ALT harmful/equal/beneficial`：15；
- `ALT equal vs LOCAL harmful`：4；
- `ALT harmful vs LOCAL harmful`：1。

严格的 `positive ALT (ALT vs LOCAL)` 为 56 条；`negative ALT (LOCAL vs ALT)` 为 238 条；ALT 内 Candidate 比较为 34 条。其余 KEEP 比较未混入三类 Operator/Candidate 主池。

## 5. 两阶段监督预训练

按父事件随机分组划分：120 个父事件进入监督训练，30 个父事件进入内部验证；同一父事件没有跨集合泄漏。

### 5.1 Operator 阶段

冻结 global encoder、gate scorer、candidate scorer、value head，只训练 operator scorer 20 epochs。保存 `operator_epoch_0/5/10/20.pt`。

### 5.2 Candidate 阶段

冻结 global/operator/gate/value，只训练 candidate scorer 10 epochs。保存 `candidate_epoch_5/10.pt`。

实际指标：

| 指标 | 预训练前训练集 | 预训练后训练集 | 预训练前验证集 | 预训练后验证集 |
|---|---:|---:|---:|---:|
| Operator accuracy | 0.8137 | 0.8137 | 0.6538 | 0.6538 |
| Operator mean margin | 2.2746 | 1.7694 | 1.2426 | 0.9958 |
| Candidate accuracy | 0.3333 | 0.3750 | 0.3000 | 0.3000 |
| Candidate mean margin | -0.2623 | -0.1557 | -0.5053 | -0.4183 |

Operator 监督没有提升训练或独立验证准确率，且 margin 反而下降；Candidate 训练集略升，但独立验证准确率保持 0.30。该结果不能支持“V1 Operator 已学会可靠 ALT/LOCAL 区分”。

## 6. V1 Operator 输入特征检查

V1 Operator 特征为：

`operator_id, is_KEEP_RIGHT_SHIFT, is_ALT_MACHINE_INSERT, is_LOCAL_REINSERT, is_STOP, candidate_count, valid_candidate_count, valid_ratio, mean_estimated_completion, mean_start_shift, mean_machine_change_flag, mean_downstream_delay`。

训练状态中正向 ALT 62 条、负向 ALT 238 条。正负集合的 Operator 特征均值存在差异（平均绝对差约 4.1643），因此并非完全没有状态区分信息。但目标机器细节主要存在于 Candidate scorer 输入；Operator 只能看到 Candidate 汇总统计，不能直接看到某个具体 ALT 机器的收益。当前证据更支持“监督方向/样本分布与结构汇聚不足”而不是简单的无特征可学。

## 7. 为什么没有继续 100-update PPO

任务规定只有在独立父事件验证确认 Operator 获得真实区分能力后才接入 PPO。C39 验证中：

- Positive/negative Operator 的平衡验证没有改善；
- Operator margin 没有向正确方向提升；
- Candidate 独立父事件准确率没有提升。

因此本阶段停止于监督机制诊断与修复，未用失败的预训练 checkpoint 启动新的 PPO，以免将监督失败误解释为 PPO 训练失败。

## 8. 结论

1. 同 Operator 无效损失和固定批次轮换问题已实际修复并通过测试。
2. 真实 V1 网络的 Operator 监督预训练没有获得独立父事件泛化提升。
3. LOCAL 塌缩的直接原因仍不是 ALT 不可用或动作映射错误；当前更可能是 Operator 监督分布严重失衡、Operator 汇聚特征不足，以及候选收益主要滞留在 Candidate 层。
4. 当前不具备进入新 100/300-update PPO 或 Risk Gate 训练的条件。
5. 下一步应建立显式合法 Candidate 的 masked mean/max 汇聚到 Operator scorer 的独立 V2 对照，并保持 V1 完整保留；在 V2 证明独立父事件能区分 positive/negative ALT 后，再接入 PPO。

可复现命令：

```powershell
python scr/experiments/ppo_slr/run_p3_c39_operator_supervised_training.py
python scr/experiments/ppo_slr/run_p3_c39_feature_audit.py
python -c "import sys; sys.path[:0]=['tests']; import test_p3_c39_rank_sampler as t; t.test_sampler_rotates_and_reproduces()"
```

