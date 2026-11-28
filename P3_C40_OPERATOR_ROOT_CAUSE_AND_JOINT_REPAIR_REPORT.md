# P3-C40：GR-HM-PPO Operator监督学习与网络表达能力联合排查及修复

## 1. 范围与资产保护

本阶段以最终论文 2.99 版本对应的成熟 V1 checkpoint 和 C39 分支结果为基准，不读取 MK09--MK10，不修改成熟 checkpoint、Risk Gate、V1 观测接口或论文正文。所有开发/训练数据均来自 MK01--MK06；V2 仅作为独立诊断结构。

## 2. C39 根因复核

C39 的真实 V1 监督结果为：Operator 训练准确率 0.813688、父事件验证准确率 0.653846；Candidate 训练准确率 0.375、验证准确率 0.300。Operator 训练后验证 margin 从 1.242624 降至 0.9958，未见泛化改善。C39 同时发现 62 个正 ALT 状态、238 个负 ALT 状态，V1 Operator 输入主要是全局嵌入和 Operator 特征；Candidate 特征只在 Operator 已选中后使用。因此，监督样本方向/父事件划分问题与网络的跨 Operator 信息断路均需分别验证。

## 3. 四路 V1/V2 诊断

新增 `scr/experiments/ppo_slr/greedy_residual_hierarchical_policy_network_v2.py`，保留 V1 主干，增加合法 Candidate 的 masked mean/max pooling，经零初始化 residual head 注入 Operator logits。V1 增加 `_compute_operator_logits(...)` hook，默认输出完全不变。

`run_p3_c40_v2_tests.py` 实测：

```json
{"initial_action_equal": true,
 "operator_logits_max_abs_diff": 0.0,
 "candidate_encoder_grad": 0.001999410195139717,
 "residual_head_grad": 0.04510398441925645,
 "formal_test_accessed": false}
```

在同一父事件分组、相同 80/20 划分下比较 V1/V2 与 unbalanced/balanced 四组（349 条 pair，训练/验证父事件保持隔离）：

| 组 | Operator train/val acc | Candidate train/val acc | 结论 |
|---|---:|---:|---|
| V1 unbalanced | 0.813688 / 0.653846 | 0.375 / 0.300 | 基准 |
| V1 balanced | 0.813688 / 0.653846 | 0.375 / 0.300 | 未改善 |
| V2 unbalanced | 0.813688 / 0.653846 | 0.375 / 0.300 | 未改善 |
| V2 balanced | 0.813688 / 0.653846 | 0.375 / 0.300 | 未改善 |

V2 的初始 logits/动作与 V1 严格一致，且新 Candidate encoder/residual head 可获得非零梯度；但在当前监督标签和有限真实 pair 上，未产生独立父事件泛化收益。故不接入 100-update PPO，也不训练新 Gate。

## 4. 同状态 Local/ALT 完整续接核验

新增 `scr/experiments/ppo_slr/run_p3_c40_continuation_label_verification.py`。对 150 个 MK01--MK06 训练事件的真实 IG 可达前三个决策状态，分别复制 `RepairContext`，执行每个合法 ALT/LOCAL，调用现有 `complete_remaining_by_right_shift`，再以 `evaluate_repair_metrics`、`objective_value` 和 `schedule_feasibility_errors` 独立验证完整方案。代理评价与显式复制续接不共享结果对象，且每个分支单独检查机器互斥、工艺优先、能力、PT/MB约束和完整工序集合。

实测结果：

- 1210 条记录，1210 条完整可行；运行 123.22 s；`formal_test_accessed=false`。
- 代理 J 与显式续接 J 一致率 1.000；标签不一致 0 条。
- beneficial 189（ALT 163、LOCAL 26），harmful 597，equal 424。
- 候选类型：ALT 760，LOCAL 450。

这表明 C39 标签方向并非由右移代理与实际续接协议不一致造成；真正的瓶颈是收益信息没有有效传到 Operator 决策，且 Candidate 在验证集上只有 0.30 的区分能力。189 个正收益样本分布于真实训练事件，但不将其直接用于开发集或正式训练标签。

## 5. 代码位置与保护检查

- `greedy_residual_rank_loss.py`：同 Operator 的无效 Operator pair、同 Candidate 的重复 Candidate pair 已过滤，并返回有效 pair 计数。
- `operator_rank_sampler.py`：按 positive_alt/negative_alt/candidate_alt/other 分池循环采样，记录事件级采样计数，避免少数父事件长期占据 batch。
- `greedy_residual_ppo_trainer.py`：rank batch 在 PPO epoch 前固定采样，保留 old log-prob 语义；冻结 global encoder/gate scorer 的规则未改变。
- `greedy_residual_hierarchical_policy_network.py`：仅增加 Operator-logit hook，V1 默认路径与原模型一致。
- `greedy_residual_hierarchical_policy_network_v2.py`：独立 V2 诊断网络，不覆盖 V1 checkpoint。

## 6. 结论与停止条件

1. C39 的监督损失/采样修复没有解决独立父事件泛化；V2 的候选汇聚表达虽然可训练且初始兼容，但四路真实对照未改善。
2. 续接核验排除了“代理 J 标签与完整右移续接不一致”这一根因。
3. 当前证据支持“跨 Operator 的收益表达/特征泛化不足”而非单纯动作映射错误。Candidate 验证准确率 0.30 也说明目标机器收益排序仍不可靠。
4. 依照 C40 停止条件，不启动 PPO 100-update、不训练 Risk Gate、不读取正式测试。后续若继续，应先在训练父事件之外增加独立的状态特征可辨识性实验，并以父事件分组的真实续接标签重新审查 Candidate 特征；不能仅增加熵或训练轮数。

## 7. 可复现命令

```powershell
cd D:\河海研究生\大论文\第三章\代码\gr_hm_ppo_staged_workspace_20260717
python scr/experiments/ppo_slr/run_p3_c40_v2_tests.py
python scr/experiments/ppo_slr/run_p3_c40_joint_diagnosis.py
python scr/experiments/ppo_slr/run_p3_c40_continuation_label_verification.py
```

输出位于：

- `results/p3_c40_joint_diagnosis/four_way_metrics.json`
- `results/p3_c40_continuation_verification/continuation_records.json`
- `results/p3_c40_continuation_verification/continuation_summary.json`


