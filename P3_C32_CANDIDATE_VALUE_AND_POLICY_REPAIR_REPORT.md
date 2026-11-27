# P3-C32 候选价值可信度与动作决策报告

## 结论

本阶段完成了候选价值在真实环境中的端到端验证，并修复了C31排序数据使用和父事件划分问题。

最重要结果是：候选优选策略B在固定MK07–MK08开发集MB+PT场景上平均J=3.265300，低于既有IG基准3.379625；MB-only平均J=0.576500，与IG一致。候选价值预评估在本组场景中能够指导实际完整重调度，但代价明显增加，平均每个episode约53次候选评价、15.55秒。

因此，候选价值机制具备实际优化潜力；但C31排序模型的充分训练和分组修复后，训练父事件准确率仅0.554913，未见父事件验证准确率0.450980，不能直接将当前排序Actor用于正式PPO或Risk Gate。

## 1. 候选价值端到端验证

新增脚本：`scr/experiments/ppo_slr/run_p3_c32_candidate_value_policy.py`。

策略B每一步在真实环境中生成合法候选，使用现有`evaluate_candidate`和确定性右移补全估计J；只有预测严格优于IG时才执行该候选，否则执行IG。执行后继续推进同一episode至终止，并用最终完整调度重新计算J。

测试范围：

- MK01–MK06：8个MB+PT训练事件；
- MK07–MK08：18个固定开发事件（8 MB-only、10 MB+PT）；
- 统一80步上限和原物理约束；
- 未访问MK09–MK10。

开发集结果：

| 方法 | MB-only平均J | MB+PT平均J | 可行率 |
|---|---:|---:|---:|
| IG基准 | 0.576500 | 3.379625 | 100% |
| 候选价值优选B | 0.576500 | 3.265300 | 100% |

MB+PT平均改善约0.114325（约3.38%）。B的18个开发episode平均约53.1次候选评价、15.55秒；动作记录共405次KEEP_RIGHT_SHIFT、10次ALT_MACHINE_INSERT、无LOCAL_REINSERT。该结果证明候选价值选择并非只改变日志，确实能改变完整调度J，但计算开销较高。

## 2. C31数据修复与排序训练

复用C31的211状态、224动作对，未再截断为前32条；按父事件随机分组，64个父事件训练、16个父事件验证。重复比较仍以`scenario_id/state_step/candidate descriptor`为状态级单位，区分`candidate-vs-IG`和`best-vs-worst`来源，不再把两类监督混写。

使用全部173个训练对进行一次充分批量排序更新（其余51对为独立父事件验证）：

- 训练准确率：0.554913；
- 独立父事件验证准确率：0.450980；
- 初始/最终排序损失：1.108754 / 1.108754。

验证低于随机，说明当前收益标签、状态重放和候选特征在未见父事件上不可靠。不能因为候选价值优选B有效，就声称V1排序Actor已经学会该价值函数。

## 3. 根因判断

1. `evaluate_candidate`的J预评估在完整环境中具有一定指导作用，至少在MB+PT开发集取得真实改善。
2. 候选价值优选的优势主要来自KEEP_RIGHT_SHIFT和少量ALT组合，而不是稳定的LOCAL/ALT Operator排序。
3. 排序模型训练/验证差距表明，C31问题不只是样本数量；候选描述符重放稳定性、跨父事件状态差异和Candidate scorer的表达/归一化仍需修复。
4. 当前不应把B策略直接称为GR-HM-PPO，也不应直接训练Risk Gate；B是计算昂贵的候选价值基线。

## 4. 验收结论与后续建议

- 已证明一种候选决策机制能在完整MB+PT重调度中降低最终J。
- 已完成C31“前32条样本”和字典序父事件划分问题的修复性实验。
- V1排序Actor尚未在独立父事件上可靠泛化，暂不进入PPO微调。
- 下一步应优先把B的候选J/动作描述缓存为稳定的在线可计算特征，并改进Candidate级特征和状态重放一致性；之后再用相同父事件划分重新训练排序Actor。

结果文件：

- `results/p3_c32_candidate_value_policy/candidate_value_results.json`
- `results/p3_c32_candidate_value_policy/C32_summary.json`
- `results/p3_c31_cross_state_learning/cross_state_pairs.json`
- `results/p3_c31_cross_state_learning/C31_summary.json`


