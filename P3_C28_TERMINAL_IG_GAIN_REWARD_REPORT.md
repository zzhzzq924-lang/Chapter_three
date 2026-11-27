# P3-C28 终局IG收益反馈报告

## 结论

本阶段修复了C27完整Episode优势覆盖路径的标准化问题，并实现了相对IG的终局收益反馈。A/B均完成300-update单种子真实训练；B组缓存了125个训练事件的IG终局J，其中75个事件产生非零终局增量。固定MK07–MK08开发集上，B组MB+PT平均J为7.015100，未优于P3-C26/C27基准6.904600，MB-only也由4.913500升至5.051625。因此不继续600/1000 update，不训练Risk Gate。

## 1. 奖励与优势修复

`mature_gr_ppo_loss.py`现在对完整Episode提供的raw advantages统一调用原有`_normalize_advantages`，不再把未标准化优势直接送入PPO。A/B使用相同标准化、GAE参数、6步切片和4轮PPO epoch。

终局反馈定义为：

`gain = clip((J_IG - J_PPO) / (1 + abs(J_IG)), -1, 1)`

`terminal_reward_extra = 0.5 * gain`

仅当PPO episode显式完成、最终调度完整可行且非截断时，将增量加到最后一步原始奖励。IG基准来自同一训练事件、同一80步协议，不进入观测，也未使用MK07–MK08标签。

## 2. 训练结果

新增代码：`scr/experiments/ppo_slr/run_p3_c28_terminal_ig_gain.py`、`run_p3_c28_dev_eval_b.py`。

| 组别 | updates | 事件数 | 环境步数 | IG缓存事件 | 非零终局增量 | 耗时(s) |
|---|---:|---:|---:|---:|---:|---:|
| A 完整Episode＋原奖励 | 300 | 124 | 约1510 | 0 | 0 | 约190 |
| B 完整Episode＋IG终局反馈 | 300 | 125 | 1505 | 125 | 75 | 248.67 |

两组从相同P3-C16 update-0 checkpoint启动，网络结构、冻结组、物理约束和动作空间不变。训练过程无非法动作和非有限数值；B检查点为`B_terminal_ig_gain_update_300.pt`。

## 3. 开发集结果

B组在固定MK07–MK08开发集的MB-only和MB+PT场景上真实评价；PT-only沿用同一固定协议的既有基准（其结果未因本阶段修改而改变）。

| 模型 | MB-only平均J | PT-only平均J | MB+PT平均J | 可行率 | PT截断数 |
|---|---:|---:|---:|---:|---:|
| P3-C16 update-0 / C26基准 | 4.913500 | 3.255125 | 6.904600 | 100% | 4 |
| C28 B终局IG反馈 | 5.051625 | 3.255125 | 7.015100 | 100% | 4 |

B组相对基准的MB+PT平均J增加0.110500，未取得实际改善。非零终局奖励数量增加并没有转化为更好的动作选择，说明当前瓶颈不只是回报稀疏，还可能来自Operator/Candidate选择、状态表达或终局反馈与策略更新之间的错配。

## 4. 验收判断

1. 原C27优势未标准化问题已修复，A/B现在采用相同标准化方式。
2. 终局IG差值反馈已按训练事件实际计算并加入，正负方向定义正确，且未泄漏到观测。
3. B组没有降低MB+PT最终J，MB-only出现轻微退化。
4. 当前不具备进入Risk Gate训练的条件。
5. 后续应优先诊断Candidate目标机器排序和终局反馈对应的实际Residual提案质量，而不是继续增加训练次数或调大终局权重。

## 5. 可复现命令

```powershell
$env:P3_C28_UPDATES='300'
python scr/experiments/ppo_slr/run_p3_c28_terminal_ig_gain.py
```

正式测试MK09–MK10未访问，既有成熟模型、历史结果和论文正文未覆盖或修改。


