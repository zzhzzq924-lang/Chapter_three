# P3-C18 原版完整 GR-HM-PPO 复用、复合扰动适配与 Gate 修复报告

日期：2026-11-26  
范围：训练事件及 MK07–MK08 开发集；正式 test 保持封存。

## 1. 身份结论

本阶段严格区分四类资产：

| 身份 | 来源 | SHA-256/状态 | 用途 |
|---|---|---|---|
| A 原成熟 GR-HM-PPO | 原 600-update 完整策略及原 MB Gate registry | 原成熟 checkpoint 未覆盖 | 历史 MB 参照，不与新 Actor 混用 |
| B P3-C16 复合 Actor | `actor_training_600/seed_0/policy_update_600.pt` | `b9b907e600e57cfb717d2d39142bf0a9b76b15954905e767c44e288568f70df5` | 本阶段条件 Residual 提案 Actor |
| C P3-C17 临时 Gate | `risk_gate_v2_p3_c17_seed0.pkl` | 仅作诊断参照 | 原因是单次全样本拟合且绑定记录不规范，不作为正式 Gate |
| D P3-C18 Gate | `risk_gate_v2_p3_c18_grouped_oof.pkl` | `4d3588619d5f77b046b73f26b4b648777620754ef5e704c3cba9f37203d8afab8` | 与 B 的导出 proposal Actor 严格绑定 |

原版完整决策链仍为：IG 默认动作 → 强制 INTERVENE 条件 Residual 提案 → 独立 Benefit/Harm/Gain Gate → 执行批准动作或回退 IG → 环境 step。没有把 P3-C17 的临时 Gate 冒充原版成熟算法。

原版机制代码证据：

- `run_gr_hm_ppo_risk_gate_v2.py:300-365,563-700`：独立 benefit 分类器、harm 分类器、gain 回归器和五成员 ensemble。
- `run_gr_hm_ppo_risk_gate_v2.py:433-447`：概率、均值收益和分位数收益联合判决。
- `risk_aware_tree_gate_policy.py:43-70,80-129`：模型类型、Actor hash、成员数、共识数和在线特征维度校验。
- `tree_deployable_utility_gate_policy.py:285-360`：由提案概率、熵、mask 和动作上下文生成在线 Gate 特征。
- `run_gr_hm_ppo_untouched_confirmation_final.py:480`：正式提案需强制 INTERVENE，独立 Gate 才能决定是否执行。

## 2. P3-C17 问题复核与修复

### 2.1 接受率统计

P3-C17 CSV 的 `proposal_steps=0` 是统计字段错误，不是实际没有提案。Trace 中实际存在 `proposal_differs_from_ig`、`gate_id` 和 `executed_differs_from_ig`。P3-C18 新评价脚本按 Trace 重新统计：

- 合法且不同于 IG 的 proposal 数；
- Gate accept/reject 数；
- 实际 Residual 执行数；
- 接受率 `accepts / proposals`，始终限制在 `[0,1]`；
- 接受后最终 J 的改善/持平/变差。

修改脚本：[run_p3_c18_dev_evaluation.py](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/scr/experiments/ppo_slr/run_p3_c18_dev_evaluation.py)。同时收紧了 [run_p3_c17_gate_dev_evaluation.py](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/scr/experiments/ppo_slr/run_p3_c17_gate_dev_evaluation.py)：不再运行时重写 checkpoint 内部 Actor hash；hash 不匹配直接拒绝加载。

### 2.2 反事实样本审计

原始 P3-C17 文件包含 1665 个 `(event_id, decision_step)` 唯一决策样本，150 个独立事件，无重复键。进一步发现其中 160 条样本的 IG 或 Residual 反事实带 `truncated=true`，因此不能作为可靠最终 J 标签。P3-C18 保留原始 JSONL 不变，并排除这 160 条进入 Gate 训练：

| 项目 | 数量 |
|---|---:|
| 原始决策样本 | 1665 |
| 排除：不可行或截断 | 160 |
| 有效训练样本 | 1505 |
| 有效事件 | 146 |
| Beneficial | 81 |
| Harmful | 53 |
| Equal | 1371 |

审计文件：[sampling_validation.json](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/results/p3_c18_mature_composite_restoration/sampling_validation.json)。Equal 保持独立类别，没有被改写成 Harmful。

## 3. P3-C18 Grouped OOF Gate

新增脚本：[run_p3_c18_gate_retraining.py](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/scr/experiments/ppo_slr/run_p3_c18_gate_retraining.py)。

实际执行：

1. 按 `event_id` 分组，使用 5-fold `StratifiedGroupKFold`，不存在同一事件跨 train/OOF validation。
2. 每折独立训练 benefit classifier、harm classifier、gain regressor。
3. 基于 OOF 预测扫描 `tau_b/tau_h/tau_mean_g/tau_q_g`，不使用开发集和正式 test 调阈值。
4. 以全部有效训练样本重新拟合五个 ExtraTrees 成员，保留 5/5 共识。
5. 导出 proposal Actor，并以严格 state_dict copy 验证参数等价，再写入其真实文件 hash。

OOF 选出的规则为：`tau_b=0.5`、`tau_h=0.4`、`tau_mean_g=0`、`tau_q_g=-0.005`。在 OOF 训练折上接受 62 条，其中 beneficial 62、harmful 0、收益和 15.7；这只是 OOF 选择证据，不等于开发集性能保证。

结果：[grouped_oof_metrics.json](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/results/p3_c18_mature_composite_restoration/grouped_oof_metrics.json)。

## 4. 固定开发集结果

使用固定 MK07–MK08 开发集 26 个场景，共 78 个 episode：IG、Actor-only、P3-C18 完整 GR-HM-PPO。C-ECT 使用此前同一批 8 个复合耦合场景的既有真实结果作为一致协议参照：平均 J=3.379625，与 IG 相同。

完整结果：[dev_summary.csv](D:/河海研究生/大论文/第三章/代码/gr_hm_ppo_staged_workspace_20260717/results/p3_c18_mature_composite_restoration/dev_evaluation/dev_summary.csv)。

| 类别 | 方法 | 平均 J | ΔJ 相对 IG | 改善/持平/变差 | proposal | accept | reject | 可行率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MB-only | IG | 0.576500 | 0 | 0/8/0 | 0 | 0 | 0 | 1.0 |
| MB-only | Actor-only | 4.913500 | +4.337000 | 0/4/4 | 176 | 176 | 0 | 1.0 |
| MB-only | P3-C18 完整 | 0.576500 | 0 | 0/8/0 | 176 | 0 | 176 | 1.0 |
| PT-only | IG | 3.255125 | 0 | 0/8/0 | 0 | 0 | 0 | 1.0 |
| PT-only | Actor-only | 3.255125 | 0 | 0/8/0 | 160 | 160 | 0 | 1.0 |
| PT-only | P3-C18 完整 | 3.255125 | 0 | 0/8/0 | 160 | 0 | 160 | 1.0 |
| 复合耦合 | IG | 3.379625 | 0 | 0/8/0 | 0 | 0 | 0 | 1.0 |
| 复合耦合 | Actor-only | 7.716625 | +4.337000 | 0/4/4 | 176 | 176 | 0 | 1.0 |
| 复合耦合 | P3-C18 完整 | 3.379625 | 0 | 0/8/0 | 176 | 0 | 176 | 1.0 |
| 复合独立 | IG | 3.656500 | 0 | 0/2/0 | 0 | 0 | 0 | 1.0 |
| 复合独立 | Actor-only | 3.656500 | 0 | 0/2/0 | 35 | 35 | 0 | 1.0 |
| 复合独立 | P3-C18 完整 | 3.656500 | 0 | 0/2/0 | 35 | 0 | 35 | 1.0 |

解释：P3-C18 完整 Gate 在开发集全部拒绝 proposal，因而安全地回退 IG；它消除了 P3-C17 的有害接受，但没有证明能够带来超越 IG 的收益。Actor-only 的结果不能作为完整算法结果，且在 MB-only/复合耦合上明显变差。

## 5. 正式 test 准入

| 条件 | 结果 |
|---|---|
| 成熟完整架构和 Actor–Gate 绑定 | 通过，使用严格 hash 校验 |
| Grouped OOF | 已实施 |
| 截断/不可行标签审计 | 已发现并排除 160 条 |
| 开发集持续有害接受 | 已消除，完整 Gate accept=0 |
| 开发集存在整体 J 改进 | 未通过，完整 Gate 与 IG 持平 |
| Actor/Gate/阈值/schema 已冻结 | 尚未达到正式冻结标准 |
| 正式 test 是否访问 | 否 |

因此本阶段**不进入正式 test**。完整工程链路已恢复并可运行，但模型尚未取得可验证的开发集收益证据。下一步应扩大跨实例、非截断的有效反事实样本，并在不改变 Gate 风险约束的前提下研究 proposal 质量，而不是把全部回退 IG 误称为算法改进。

## 6. Git 与复现状态

本地原工程仍不是 Git checkout，未重建或覆盖其 Git 历史。P3-C18 新增文件已通过 GitHub API 归档准备，包含：

- Gate 重训脚本；
- 固定开发集评价脚本；
- Grouped OOF 指标；
- sampling validation；
- dev raw results 和 dev summary；
- 本报告。

大型二进制 Gate/Actor 不直接强行提交；其本地路径、大小和 SHA-256 写入 artifact manifest。正式 GitHub 分支/PR 仅在这些文件完成校验后创建，避免把未验证的 Gate 结果直接合入 `main`。

## 7. 最终回答

1. **原版成熟 GR-HM-PPO 是否正确复用？** 是，IG、双层 mask、强制 INTERVENE、独立 Benefit/Harm/Gain Gate、五成员 5/5 仲裁和完整环境 step 均沿用；新增部分仅是复合样本清洗、Grouped OOF 和绑定审计。
2. **P3-C17 新 Gate 问题是否解决？** 有害接受问题在开发集上已消除；同时确认了原采样中的 160 条截断标签问题。P3-C18 Gate 当前全部回退 IG，安全但无收益。
3. **完整算法是否优于 IG/C-ECT？** 没有。P3-C18 完整算法与 IG 持平；C-ECT 在同一 8 个复合耦合场景上的平均 J 也为 3.379625；Actor-only 更差。
4. **是否具备正式 test 条件？** 不具备。缺少开发集整体改进证据，正式 test 继续封存。
5. **哪些状态必须区分？** 工程实现完成；Gate 重训完成；开发集验证完成；正式性能实验未完成。

