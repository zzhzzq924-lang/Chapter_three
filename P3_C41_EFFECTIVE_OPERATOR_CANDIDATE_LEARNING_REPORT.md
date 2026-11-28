# P3-C41 有效 Operator Candidate 学习与实际调度收益修复报告

## 1. 基线与范围

本阶段以 PR #24 的 V2 可训练修复 commit `0673b8f2a89886d6cfcd79a6b24b1095cfacfc6b` 为代码基线，以最终论文 2.99 成熟资产为算法基准。未修改 V1、成熟 Actor、Risk Gate、综合目标 J 或物理约束；MK09--MK10 未访问。研究路线 Word 位于 `research-guidance-20261128` 分支，本报告不修改该指导文件。

成熟 checkpoint 仍来自 P3-C16 的 update-0（由现有 `make_policy` 严格加载）；本报告所有开发结论与旧 2.724743 结果无关。

## 2. V2 实际训练路径

V2 的 Operator 训练参数组已修复为：

`operator_scorer`、`operator_candidate_encoder`、`operator_residual_head`。

global encoder、Gate 相关模块未纳入优化器。V1 只更新 `operator_scorer`；Candidate 阶段只更新 `candidate_scorer`。四路训练使用 20 个 Operator epoch、10 个 Candidate epoch、学习率 `1e-4`、batch size 32。

参数最大变化（代表值）：

| 组 | Operator scorer | Candidate scorer | V2 candidate encoder | V2 residual head |
|---|---:|---:|---:|---:|
| V1 原监督 | 0.03014 | 0 | 不适用 | 不适用 |
| V1 修正监督 | 0.03085 | 0.00603 | 不适用 | 不适用 |
| V2 原监督 | 0.03086 | 0 | 0.03177 | 0.03116 |
| V2 修正监督 | 0.03213 | 0.00603 | 0.03510 | 0.03211 |

因此 V2 新增模块在真实训练循环中确实更新；不能再把其历史冻结状态误判为 V2 表达能力失败。

## 3. 同状态候选价值表

新增脚本 `run_p3_c41_effective_learning.py`，对 150 个 MK01--MK06 训练事件、每事件最多 3 个真实 IG 可达状态建立 450 条状态表。每条记录保存 IG J、合法 LOCAL、合法 ALT、ALT 目标机器及候选 J；候选均使用同一 `evaluate_candidate` 右移续接协议。

共构造：

- Operator ALT/LOCAL 比较：349 条；
- ALT 内部目标机器比较：171 条；
- 训练事件族：150 个，其中有显式 `parent_composite_id` 的派生场景共享父族；无父 ID 的场景保守按完整 scenario ID 独立分组；训练族 120，验证族 30。

这避免了旧脚本把无父 ID 的多个 MB-only 事件按粗粒度字段错误合并为同一事件族。

## 4. V1/V2 四路监督对照

| 组 | Operator 训练 pair | Operator accuracy | mean margin | Candidate pair | V2 新模块是否变化 |
|---|---:|---:|---:|---:|---|
| A V1 原监督 | 349 | 0.713467 | 1.397454 | 0 | 不适用 |
| B V1 修正监督 | 349 | 0.713467 | 1.115196 | 171 | 是 Candidate scorer |
| C V2 原监督 | 349 | 0.713467 | 1.280761 | 0 | 是 |
| D V2 修正监督 | 349 | 0.713467 | 0.943134 | 171 | 是 |

修正监督确实接入了 ALT/LOCAL 与 ALT 机器 pair，并使 Candidate scorer 更新；但当前实现中 349 条 Operator pair 与旧 pair 数量相同，说明旧 best/worst 采样在这些状态上恰好覆盖了相同数量，不能仅凭 pair 数量宣称数据质量已改善。当前结果也没有证明独立事件泛化或实际 J 改善。

## 5. 事件族划分风险

本次修复后事件族计数为 150/120/30，但当前 pair 对象仍主要保存 observation，尚未将每一条 pair 的 family_id 作为训练/验证索引一路绑定到 loss batch。因此本轮四路结果只能作为真实训练更新与标签构造审计，不能把 Operator accuracy 解释为严格的父事件留出验证准确率。下一次迭代必须将 `family_id` 随 pair 一起传递并在训练前完成 train/validation pair 切分。

## 6. 实际调度评价与停止条件

固定 MK07--MK08 开发集评价脚本为 `run_p3_c41_dev_evaluation.py`，使用相同 80 步环境和 Actor-only 协议；该结果只用于开发诊断，不等同于完整 Risk Gate。若开发运行未在本阶段完成，报告不得虚构 J，必须以 `dev_V1_corrected.json`、`dev_V2_corrected.json` 和 `dev_evaluation.json` 的实际文件为准。

开发评价脚本已在固定协议下完成 2 个场景的端到端 smoke（1 个 MB-only、1 个 PT-only），结果为：IG J 分别为 0.249、0.002；V1 修正监督和 V2 修正监督分别为 8.406、0.002，均可行且未截断。这个小样本已显示监督模型不能直接替代 IG，不能据此宣称收益改善。完整 MK07--MK08 的 26 场景评价因单场景 80 步候选生成耗时过高尚未完成，结果文件不会伪造或补齐。

本阶段没有启动 PPO 30-update：监督对照尚未提供严格父事件留出收益改善证据，且候选排序的真实跨事件泛化仍未建立。也没有训练 Risk Gate。

## 7. 当前技术结论

1. C40/PR24 的 V2 冻结缺陷已在真实训练路径修复；新增模块确实更新。
2. 同状态 ALT/LOCAL 和 ALT 机器价值表已建立，标签使用真实可行右移续接，不把未来 J 放入观测。
3. 监督损失下降和参数变化尚不足以证明完整动态重调度 J 改善；当前尚不能宣称 Actor 已学会正确 Operator 和目标机器。
4. 进入 PPO 或 Risk Gate 的必要条件仍未满足：必须先完成带 family_id 的严格留出评价，并在同场景完整可行 Episode 中观察到相对 IG 的 J 改善。

## 8. 可复现命令

```powershell
cd D:\河海研究生\大论文\第三章\代码\gr_hm_ppo_staged_workspace_20260717
python scr/experiments/ppo_slr/run_p3_c41_effective_learning.py
python scr/experiments/ppo_slr/run_p3_c41_dev_evaluation.py
```


