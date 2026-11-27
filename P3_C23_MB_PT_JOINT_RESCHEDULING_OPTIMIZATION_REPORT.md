# P3-C23：80 步协议下 MB+PT 联合重调度优化与验证报告

## 1. 执行边界

本阶段统一采用 P3-C22 的 `max_repair_steps=80`。没有修改 PPO 的 6-step rollout、4 PPO epoch、V1 状态维度、四类 Repair Move、奖励函数、综合目标 J、物理约束或 PT 源锁定规则；没有访问 MK09–MK10 正式 test，也没有覆盖原成熟 Actor/Gate。

使用的主要资产：

- P3-C18 proposal Actor：`results/p3_c18_mature_composite_restoration/proposal_actor_ppo_residual.pt`，绑定原 P3-C16 seed-0 600-update Actor；
- P3-C18 Gate：`risk_gate_v2_p3_c18_grouped_oof.pkl`，其标签和样本来自 40 步协议，不能直接宣称为 80 步 Gate；
- 固定开发集：`p3_c15_dev_manifest.json`，MK07–MK08 共 26 个场景。

## 2. 80 步环境与基线核验

P3-C22 的 `LocalReschedulingEnv(max_repair_steps=80)`、`run_episode`、反事实续接、P3-C20 诊断和候选生成审计均已同步。40/80 对照显示：

| 模式 | 40 步截断 | 80 步截断 | 40 步平均 J | 80 步平均 J |
|---|---:|---:|---:|---:|
| MB-only | 4/8 | 0/8 | 0.5765 | 0.5765 |
| PT-only | 4/8 | 4/8 | 3.255125 | 6.0145 |
| MB+PT | 4/10 | 0/10 | 3.4350 | 3.4350 |

26 个场景的前 40 步动作全部保持一致。80 步下 MB+PT 场景均完成显式修复并通过约束检查；PT-only 仍有 4 个 MK08 场景各剩 1 个决策工序，保留 `truncated=true`。因此 80 步协议可用于 MB+PT，但不能把 PT-only 的确定性补全当作正常策略完成。

## 3. 80 步 Actor/IG 开发集诊断

运行脚本：`scr/experiments/ppo_slr/run_p3_c23_dev_actor_ig_80.py`。

| 类别 | IG 平均 J | Actor-only 平均 J | Actor 相对 IG | Actor 截断数 | 可行率 |
|---|---:|---:|---:|---:|---:|
| MB-only (8) | 0.5765 | 4.9135 | +4.3370 | 0 | 1.00 |
| PT-only (8) | 6.0145 | 3.255125 | -2.759375 | 4 | 1.00 |
| MB+PT coupled (8) | 3.379625 | 7.716625 | +4.3370 | 0 | 1.00 |
| MB+PT independent (2) | 3.6565 | 3.6565 | 0 | 0 | 1.00 |

Actor-only 仅是提案质量诊断，不是完整 GR-HM-PPO 结果。MB+PT 的完整 Gate 结果没有用 40 步旧 Gate 冒充 80 步正式结果。

## 4. 80 步逐候选诊断与实际根因

脚本：`scr/experiments/ppo_slr/run_p3_c23_mbpt_diagnosis.py`。

已完成并保存断点结果：

- 4 个 MK07/早期 MK08 composite-coupled 场景：16 个决策状态、60 个合法候选；全部状态可完成反事实，未发现严格优于 IG 的候选，但 Actor 有 4 次使 J 变差；
- 2 个 composite-independent 场景：81 个决策状态、326 个合法候选；其中 3 个状态存在严格优于 IG 的候选，Actor 均未取得正收益；
- 其余 4 个 MK08 coupled 场景的完整 80 步逐候选分支由于 `complete_remaining_by_right_shift` 与 `copy_repair_context` 的组合开销过高尚未完成，未被伪装成已完成结果。

代表性独立耦合状态 `mk07_td21_m1_d2_rho1.25_s20269510`：

| 决策步 | IG | Actor | 最优候选 | 最优候选相对 IG 收益 | Actor 相对 IG 收益 |
|---:|---:|---:|---:|---:|---:|
| 3 | flat 0 | flat 1 | flat 2 | +1.839 | 0 |
| 11 | flat 0 | flat 1 | flat 2 | +1.281 | 0 |
| 12 | flat 0 | flat 1 | flat 3 | +1.148 | 0 |

三处状态的候选顺序均包含 KEEP、LOCAL 和 ALT。Actor 的 mask 后 Operator 概率显示：

- step 3：LOCAL(operator 2) ≈ 0.999960，ALT(operator 1) ≈ 0.0000399；
- step 11：LOCAL ≈ 0.99999988，ALT ≈ 1.37×10⁻⁷；
- step 12：LOCAL ≈ 0.99999988，ALT ≈ 1.36×10⁻⁷。

Actor 选择 LOCAL 后，Candidate 层只在 LOCAL 子集合内归一化，无法重新比较 ALT 候选。因此该证据支持的主要根因是 **Operator 层把机器改派 ALT_MACHINE_INSERT 的概率压到几乎为零**，不是 ALT 候选被 mask 掉，也不是 Candidate 层在同一 Operator 内排序错误。四类候选均来自正式生成器，且合法性检查通过。

原始 40 步 C20 结果中的三处更优状态在 80 步协议下仍复现，说明根因不是简单的 40 步截断；但完整 80 步候选实验尚未覆盖全部 10 个复合场景。

## 5. Actor 改进与 Gate 状态

本阶段**没有重新训练 Actor**。原因是：

1. 已确认问题是 Operator 层的 ALT 识别/覆盖不足；
2. 可用于训练的 MK01–MK06、80 步、非开发集反事实样本尚未完成采集；
3. 不能用 MK07–MK08 开发集的反事实最优动作直接监督训练，否则会造成开发集泄漏；
4. 不能通过修改奖励、放宽约束或手工提升 ALT 概率制造收益。

本阶段也**没有训练新的 80 步 Risk Gate**。P3-C18 Gate 的标签和截断过滤是 40 步协议，直接复用会违反协议一致性；而 80 步匹配 Gate 必须基于 MK01–MK06 训练事件重新采集完整反事实样本，并保持五成员 ExtraTrees、Grouped OOF、5/5 共识和 Actor hash 绑定。

因此没有产生“改进 Actor”或“80 步完整 Gate 优于 IG”的虚假结果。

## 6. 当前可确认的结论

1. 80 步协议下，MB+PT 联合环境可以正常运行；10 个开发集复合场景的 IG 结果全部可行，且 MB+PT 的 40/80 J 一致。
2. Actor 漏选有益机器改派的直接原因已在 composite-independent 状态中确认：Operator scorer 极端偏向 LOCAL，ALT 的 mask 后概率接近 0；不是候选生成器没有生成 ALT。
3. 当前 Actor-only 在 MB-only 和 composite-coupled 上仍明显劣于 IG，不能作为完整算法结果。
4. 80 步匹配 Gate 尚未建立，P3-C18 的 40 步 Gate 不作为本阶段正式复合结果。
5. 本阶段尚不具备宣称“完整 GR-HM-PPO 在 MB+PT 上优于 IG”的证据；完整 80 步逐候选数据和 MK01–MK06 训练事件采样仍是前置条件。

## 7. 后续最小改进方案

在进入 Actor 训练前，应在 MK01–MK06 上增加以下只读审计：

1. 统计所有合法 ALT 状态及其与 IG 的最终收益；
2. 统计 Operator mask 后 ALT 覆盖率、概率分位数和梯度更新覆盖；
3. 对有益 ALT 状态增加训练事件覆盖，但不复制开发集状态；
4. 继续冻结 `global_encoder`、`gate_scorer`、`external_gate_model` 和 `gate_reference_policy`，只在原 Stage-C 允许的 scorer/value 参数上进行短程验证；
5. Actor 冻结后重新采集 80 步反事实样本，再训练匹配的 Grouped OOF 五成员 Gate。

在上述数据和 Gate 完成前，不进入正式 test，不把全部回退 IG 解释为算法提升。

## 8. 可复现文件

- `results/p3_c23_dev_actor_ig_80/dev_raw_results.json`
- `results/p3_c23_dev_actor_ig_80/dev_summary.csv`
- `results/p3_c23_mbpt_diagnosis/mbpt_state_rows.jsonl`
- `results/p3_c23_mbpt_diagnosis/mbpt_candidate_rows.jsonl`
- `results/p3_c23_mbpt_diagnosis/mbpt_state_diagnosis.json`（已完成分片时生成）

本报告明确区分：80 步环境验证已完成；MB+PT 全量逐候选诊断部分完成；Actor 最小改进和 80 步匹配 Gate 尚未执行，因此没有伪造完整优化结论。

