# P3-C29 有效收益学习与Residual提案质量报告

## 结论

本阶段完成了整Episode优势尺度修复、梯度单元测试以及B/C两组300-update真实训练。B组使用整条Episode统一优势标准化；C组在B基础上加入同训练事件IG参照的终局收益反馈。两组都保持V1网络、6步切片、4轮PPO、80步环境和原冻结规则。

固定MK07–MK08开发集上，B/C的MB+PT平均J均为6.904600，与P3-C16 update-0基准相同；MB-only均为4.913500。没有证据表明PPO已经学会稳定的有益Residual，因此不启动Risk Gate训练。

## 1. 学习信号与单元测试

新增`normalized_advantages_override`，完整Episode的raw GAE先在整条轨迹上统一标准化，再切成6步批次。旧路径未提供该字段时仍使用原有rollout-local标准化。

梯度测试在同一状态和动作下仅改变优势符号，得到：

- 正优势相关梯度绝对和：0.985668；
- 负优势相关梯度绝对和：0.924775；
- 梯度差异测试通过。

这证明收益变化确实进入策略梯度，而不是只改变日志Reward。

## 2. 训练配置

| 组别 | 变化 | updates | 事件数 | 环境步数 | 非零终局增量 |
|---|---|---:|---:|---:|---:|
| B | 整Episode统一优势标准化，原奖励 | 300 | 125 | 1511 | 0 |
| C | B + IG终局收益反馈，λ=0.5 | 300 | 124 | 1514 | 70 |

C组终局反馈仍采用：

`gain = clip((J_IG - J_PPO)/(1+abs(J_IG)), -1, 1)`

仅对显式完成、完整可行且非截断episode加入`0.5*gain`。IG基准按训练事件缓存，不进入观测，不使用开发集标签。

两组均保存`policy_update_0.pt`、`policy_update_100.pt`和`policy_update_300.pt`，冻结参数未修改，无非法动作或NaN/Inf。

## 3. 开发集结果

| 模型 | MB-only平均J | PT-only平均J | MB+PT平均J | 可行率 | PT截断数 |
|---|---:|---:|---:|---:|---:|
| P3-C16 update-0 | 4.913500 | 3.255125 | 6.904600 | 100% | 4 |
| B整Episode统一优势 | 4.913500 | 3.255125 | 6.904600 | 100% | 4 |
| C终局IG反馈 | 4.913500 | 3.255125 | 6.904600 | 100% | 4 |

B/C均未改变开发集Actor-only轨迹质量。由于当前结果没有可验证的有益Residual增量，不满足进入独立Risk Gate训练的条件。

## 4. 根因判断

1. C27发现的每6步切片独立标准化问题已修复；B仍无J改善，说明这不是唯一根因。
2. C组有70个事件收到非零终局反馈，但最终J仍不变，说明终局反馈已进入梯度，却没有转化为Operator/Candidate的稳定动作改进。
3. 当前限制更可能来自Residual候选质量/目标机器排序、状态特征表达以及策略更新对长期动作差异的利用不足，而不是单纯奖励尺度或训练次数不足。
4. 不能根据ALT次数、Reward或Loss变化宣称有效收益学习。

## 5. 交付与复现

代码：

- `scr/experiments/ppo_slr/run_p3_c29_effective_return.py`
- `scr/experiments/ppo_slr/run_p3_c29_dev_eval.py`
- `mature_gr_rollout_buffer.py`
- `mature_gr_ppo_loss.py`

结果目录：`results/p3_c27_long_term_return/`，包含B/C训练日志、episode记录、检查点、IG缓存、梯度测试和开发集结果。

```powershell
$env:P3_C29_UPDATES='300'
$env:P3_C29_SKIP_EVAL='1'
python scr/experiments/ppo_slr/run_p3_c29_effective_return.py
python scr/experiments/ppo_slr/run_p3_c29_dev_eval.py
```

MK09–MK10正式测试未访问，成熟模型和历史实验资产未覆盖，论文正文未修改。


