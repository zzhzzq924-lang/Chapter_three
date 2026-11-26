# P3-C17 Mature Gate Reuse and Full Decision Sampling Report

日期：2026-11-26  
范围：仅使用 P3-C16 冻结的 150 个训练事件和 MK07–MK08 开发集；未读取正式 test，未重新训练 Actor。

## 1. 结论摘要

本阶段已经修正了“每个事件只采集首个 Residual 提案”的工程缺陷。沿 150 个事件的实际 IG 可达轨迹，对每个存在合法且不同于 IG 的条件 Residual 提案执行了同状态 IG/Residual 反事实补全，共得到 **1665 个决策状态样本**，而不是 150 条。

样本标签为：Beneficial 88、Harmful 54、Equal 1523；收益均值 `-0.0270336`，范围 `[-4.563, 2.346]`。新 Gate 使用成熟架构中的独立 benefit classifier、独立 harm classifier、gain regressor、5 个 ExtraTrees 成员、5/5 共识和成熟阈值 `tau_b=0.8, tau_h=0.25, tau_mean_g=0, tau_q_g=-0.005`。

但固定开发集上的结果显示该“仅新复合样本、当前一次拟合”的 Gate 发生明显过拟合：它在 MB-only 和复合耦合场景接受了 13 个 Residual 执行，其中接受动作均未改善最终 J，反而使均值 J 分别增加 3.058875 和 3.461625。因此本阶段**解决了数据采集不足，但没有证明新 Gate 已可部署**；不应把该 Gate 作为正式结果或直接进入 test。

## 2. 原成熟 Gate 机制核验

对应源码：

- `scr/experiments/ppo_slr/run_gr_hm_ppo_risk_gate_v2.py:300-365`：分别拟合 benefit 分类器、harm 分类器和 gain 回归器；不是把所有非收益样本都当 harm。
- `scr/experiments/ppo_slr/run_gr_hm_ppo_risk_gate_v2.py:563-700`：构建完整五成员 ensemble、保存 Actor hash、特征 schema、规则阈值和共识数。
- `scr/experiments/ppo_slr/run_gr_hm_ppo_risk_gate_v2.py:433-447`：成员投票要求 `p_beneficial >= tau_b`、`p_harmful <= tau_h`，并同时检查均值/分位数预测收益。
- `scr/experiments/ppo_slr/risk_aware_tree_gate_policy.py:43-70, 105-129`：在线推理校验模型类型、成员数、Actor 绑定和共识规则。
- `scr/experiments/ppo_slr/tree_deployable_utility_gate_policy.py:285-360`：从完整条件提案的 operator/candidate 概率、熵、mask 和动作上下文构造在线特征。
- `scr/experiments/ppo_slr/run_gr_hm_ppo_untouched_confirmation_final.py:480`：正式提案入口应强制 `INTERVENE`，再交给独立 Gate；不能把 Actor 内部自由 ACCEPT 当作正式 Gate。

原正式冻结 registry `registries/gr_hm_ppo_risk_gate_v2_bundle.json` 显示历史成熟规则为五成员、5/5 共识，选定阈值 `tau_b=0.8`、`tau_h=0.25`，并绑定三个成熟 600-update Actor 的 proposal actor hash。历史 Gate 使用的是成熟 MB Actor 的配套特征/样本，不能直接冒用到 P3-C16 Actor：当前 P3-C16 seed-0 600 Actor hash 为 `b9b907e600e57cfb717d2d39142bf0a9b76b15954905e767c44e288568f70df5`，与历史 proposal actor hash 不同。运行时绑定检查因此应拒绝直接复用旧 Gate。

## 3. 全决策采样实现

新增脚本：[run_p3_c17_full_decision_gate_sampling.py](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/scr/experiments/ppo_slr/run_p3_c17_full_decision_gate_sampling.py)

采样协议：

1. 每个事件从 reset 开始，沿 IG 默认动作推进实际可达状态。
2. 在每一步检查双层 mask；只有存在合法 Residual 且 Actor 条件提案不同于 IG 时才建立反事实样本。
3. 从同一状态深拷贝两个分支，分别执行 IG 和 Residual，并用相同确定性后续补全协议计算完整 J。
4. `gain = J_IG - J_Residual`；`gain>1e-6` 为 beneficial，`gain<-1e-6` 为 harmful，其余为 equal。
5. 每个事件完成后立即追加 JSONL，支持断点续跑；第二次运行检测到 150 个 event_id 后不重复采样。

文件：

- [full_decision_samples.jsonl](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/results/p3_c17_mature_gate_reuse/full_decision_samples.jsonl)
- [sampling_summary.json](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/results/p3_c17_mature_gate_reuse/sampling_summary.json)

实际统计：150 个独立事件、1665 个决策步样本；模式覆盖按采样记录为 MB-only 474、PT-only 461、MB+PT 730（manifest 中独立/耦合父事件均保留）。正式 test 标志为 false。

## 4. 新 Gate 拟合与绑定

新增 Gate：

- [risk_gate_v2_p3_c17_seed0.pkl](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/results/p3_c17_mature_gate_reuse/risk_gate_v2_p3_c17_seed0.pkl)
- SHA-256：`3568bebb5706e2037bcea1463334e1f6140c8f95c17e96625723f302c45914c4`
- Actor source SHA-256：`b9b907e600e57cfb717d2d39142bf0a9b76b15954905e767c44e288568f70df5`

该模型采用独立 benefit/harm 分类器，不再复用同一个分类器；保留 5 个成员和 5/5 共识。当前实现是“复合全样本 Gate”候选，尚未把历史 MB 样本混入训练，因此不能称为历史联合 Gate；也没有把旧 MB Gate 冒用为复合正式 Gate。

## 5. 开发集完整推理结果

新增脚本：[run_p3_c17_gate_dev_evaluation.py](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/scr/experiments/ppo_slr/run_p3_c17_gate_dev_evaluation.py)

结果文件：[dev_summary.csv](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/results/p3_c17_mature_gate_reuse/dev_evaluation/dev_summary.csv)、[dev_results.json](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/results/p3_c17_mature_gate_reuse/dev_evaluation/dev_results.json)。

| 类别 | n | IG 平均 J | P3-C17 完整 Gate 平均 J | ΔJ(P3-C17−IG) | 改善/持平/变差 | 可行率 |
|---|---:|---:|---:|---:|---:|---:|
| MB-only | 8 | 0.576500 | 3.635375 | +3.058875 | 0/5/3 | 1.0 |
| PT-only | 8 | 3.255125 | 3.255125 | 0.000000 | 0/8/0 | 1.0 |
| composite-independent | 2 | 3.656500 | 3.656500 | 0.000000 | 0/2/0 | 1.0 |
| composite-coupled | 8 | 3.379625 | 6.841250 | +3.461625 | 0/4/4 | 1.0 |

完整流程确实执行为 `IG → 强制 INTERVENE 条件提案 → 独立 Gate → 获准动作/IG 回退 → 环境 step`。开发集共记录 550 个 proposal decision，实际执行 Residual 13 次；13 次均未带来最终 J 改善。Actor/Gate 仍然能够生成和执行 Residual，故本次“全部拒绝”问题已不再是采样不足导致的唯一现象；新的主要问题是 Gate 对少量有益标签的泛化和校准不足，出现有害动作误接受。

## 6. 旧 Gate、联合 Gate、复合 Gate 的比较结论

- **旧成熟 MB Gate**：历史 Gate 的特征与标签机制是可复用的，但其 proposal actor hash 与 P3-C16 Actor 不同；严格绑定检查不允许直接用于新 Actor 的正式复合部署。它只能作为历史 MB 兼容性参照，不能作为 P3-C17 复合结果。
- **历史 MB + 新样本联合 Gate**：本阶段未强行混合。必须先导出历史数据的同名 engineered feature schema、归一化、父场景分组和 Actor 绑定，再做联合训练；当前工程没有证据证明可以无损拼接，因此报告为未完成而非虚构完成。
- **新复合-only Gate**：已按成熟五成员架构训练，但开发集结果显示过拟合/校准失败，不具备冻结部署条件。

## 7. 风险与下一步

1. 1665 条样本中 Equal 占 91.47%，Beneficial/Harmful 极不平衡；虽然分类器使用 balanced class weight，但事件/父场景分组的 OOF 约束尚未在本次临时拟合中恢复。
2. 当前开发评价暴露了 in-sample 训练和开发分布差异：Gate 预测的 `p_beneficial` 很高，但真实执行后 J 变差。不能仅靠降低风险阈值或提高接受率修复。
3. 应先按成熟 `run_gr_hm_ppo_risk_gate_v2.py` 的 grouped OOF、`StratifiedGroupKFold`、事件级 coverage 约束和 rule scan 重训三个候选：历史 MB 兼容参照、历史+新联合、复合-only；再在独立 dev 上选择规则。
4. 新 Gate 训练前应保留全部 equal 样本，同时报告事件级而非仅行级标签比例；Gate 标签不得把 equal 自动当 harmful。
5. 在上述 OOF/联合训练完成且开发集不再出现有害接受前，不进入正式 test、不训练新 Gate 的最终注册版本。

## 8. 验收回答

1. **全决策采集是否完成？** 是，150/150 事件，1665 条真实可达决策样本。
2. **是否恢复成熟标签/五成员/独立 benefit-harm 机制？** 采样和新候选 Gate 已恢复这些关键结构；但历史 OOF 联合训练尚未完成。
3. **是否解决全部拒绝 Residual？** 已解决“只有 150 条且 2 条有益”的采样不足；未解决 Gate 泛化，当前 Gate 反而有害接受，不能部署。
4. **是否得到可用于论文的复合性能结论？** 否。本次开发结果是工程诊断证据，不是正式性能结论。
5. **正式 test 是否保持封存？** 是，脚本和输出均标记 `formal_test_accessed: false`。

