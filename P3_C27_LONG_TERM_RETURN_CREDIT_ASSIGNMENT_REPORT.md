# P3-C27 长期回报归因与MB+PT验证报告

## 结论

本阶段完成了小范围回报诊断和300-update单种子完整Episode回报归因训练。原C26局部6步GAE与完整Episode GAE均使用同一奖励、同一V1网络、同一80步环境和同一4轮PPO更新。完整Episode方案真实覆盖了整条轨迹后再按6步切片更新，但在固定MK07–MK08开发集上没有降低MB+PT最终J：平均J仍为6.904600，与P3-C16 update-0及C26 A组相同。因此暂不训练Risk Gate，也不继续扩大到600 update。

## 1. 回报诊断

诊断脚本对MK01–MK06前8个训练事件执行了真实episode，记录每步 `previous_J-current_J`、当前J和最终补全J，共93个决策状态。

- 非零即时奖励：8/93；其余状态即时奖励为0。
- 即时奖励与当前J变化的符号冲突：0例。
- 许多动作前后 `current_J` 完全相同，说明现有局部J快照对大量中间动作没有区分度。
- 终局确定性右移补全的最终J不等同于最后一个在线 `current_J`，因此仅依靠局部奖励不能完整表达早期动作对最终补全质量的影响。

这表明主要问题不是奖励符号错误，而是奖励信号稀疏、在线J快照与最终完整调度J之间存在归因间隔。6步GAE只能对当前rollout内的奖励和bootstrap做传播；完整Episode GAE可以扩大回报传播范围，但不能凭空生成不存在的动作区分信号。

## 2. 实现修改

新增：

- `scr/experiments/ppo_slr/run_p3_c27_long_term_return.py`

修改：

- `scr/experiments/ppo_slr/mature_gr_rollout_buffer.py`：增加可选 `advantages_override/returns_override`，默认为空，不改变成熟路径。
- `scr/experiments/ppo_slr/mature_gr_ppo_loss.py`：当显式提供完整轨迹优势/回报时，使用其切片；未提供时仍使用原rollout-local GAE。

完整Episode方案流程为：

1. 当前策略在同一环境中持续执行至episode结束或80步上限；
2. 对完整轨迹计算GAE和return；
3. 将完整轨迹按6步切片；
4. 每个切片执行4轮PPO，old log-prob固定，重新计算new log-prob和ratio。

没有修改奖励函数、动作类别、双层mask、物理约束或成熟模型权重。

## 3. 训练结果

完整Episode方案从P3-C16 update-0 checkpoint启动，单种子完成300个PPO切片更新：

- 训练事件：124个独立事件；
- 环境步数：1513；
- 训练耗时：189.50秒；
- 冻结参数前后哈希完全一致；
- 0非法动作、0 NaN/Inf；
- 检查点：`results/p3_c27_long_term_return/B_full_episode_return_update_300.pt`。

| 模型 | MB-only平均J | PT-only平均J | MB+PT平均J | 全部可行率 | PT截断数 |
|---|---:|---:|---:|---:|---:|
| P3-C16 update-0 | 4.913500 | 3.255125 | 6.904600 | 100% | 4 |
| C26 A局部GAE update-300 | 4.913500 | 3.255125 | 6.904600 | 100% | 4 |
| C27 B完整Episode GAE update-300 | 4.913500 | 3.255125 | 6.904600 | 100% | 4 |

评价使用固定26个MK07–MK08开发场景、80步协议；未访问MK09–MK10。

## 4. 是否需要终局IG差值反馈

当前证据支持“需要单独研究”，但不支持在本阶段直接加入并宣称有效。若后续实施C方案，应定义为独立实验：

`terminal_gain = clip((J_IG - J_final) / max(|J_IG|, eps), -1, 1)`

只使用当前训练事件的IG基准和完整可行终局结果；终局反馈不应作为在线观测输入，也不能使用开发集最优候选标签。应单独比较局部奖励、完整Episode GAE和终局反馈三组，避免同时改变多个机制。

## 5. 验收结论

1. 原奖励不存在符号方向错误，但对大量中间动作几乎不给区分信号，存在长期归因不足。
2. 完整Episode GAE确实扩大了早期动作的回报传播范围，但本次300-update没有改善Actor实际J。
3. MB+PT最终J没有降低；MB-only能力保持不变。
4. 目前不具备训练新Risk Gate的充分条件，因为Actor提案质量尚未改善。
5. 下一步应单独设计并验证终局IG差值反馈C方案；在C方案有明确收益前，不应盲目增加训练次数或调整ALT概率。

可复现命令：

```powershell
$env:P3_C27_UPDATES='300'
python scr/experiments/ppo_slr/run_p3_c27_long_term_return.py
```


