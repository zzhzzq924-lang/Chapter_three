# P3-C24：MB+PT Operator 训练采样优化审计报告

## 1. 执行边界

本阶段使用 MK01–MK06 的 P3-C16 150 个训练事件，统一 `max_repair_steps=80`；未读取 MK07–MK08 反事实最优动作来设置采样权重，未访问 MK09–MK10 正式 test。没有修改网络结构、奖励函数、动作空间、Stage-C 冻结规则或成熟 Actor/Gate，也没有启动新的 PPO/Gate 训练。

停止训练的原因是：训练集中虽然存在大量合法 ALT 候选，但目前没有完成同一 80 步协议下的全候选反事实 J 标签，无法证明哪些事件包含“有益 ALT”。在没有可靠正收益覆盖证据时继续 A/B 训练会把候选存在误当成候选有益，违反本阶段约束。

## 2. 训练集 Operator 覆盖审计

脚本：`scr/experiments/ppo_slr/run_p3_c24_training_coverage_audit.py`。

实际结果：

- 150 个独立事件，1711 个真实可达决策状态；
- 候选生成：KEEP_RIGHT_SHIFT 1711 次、LOCAL_REINSERT 1711 次、ALT_MACHINE_INSERT 3261 次；
- 150/150 事件至少出现过合法 ALT 候选；
- 70 个事件属于 MB+PT；
- 80 步下 150 个训练事件均最终通过当前环境可行性检查，未发生截断；
- 原 P3-C16 seed-0 600-update Actor 实际选择 LOCAL 1709 次、ALT 2 次。

注意：`events_with_alt=150` 只表示事件中生成过 ALT，不表示 ALT 的最终 J 优于 IG。

## 3. 成熟 Actor 与 P3-C16 checkpoint 对比

脚本：`scr/experiments/ppo_slr/run_p3_c24_checkpoint_operator_bias.py`。

| checkpoint | 状态数 | ALT 实际选择 | LOCAL 实际选择 | 平均 mask 后 ALT Operator 概率 |
|---|---:|---:|---:|---:|
| 原成熟 600-update | 1711 | 7 | 1704 | 0.057379 |
| P3-C16 update 0 | 1711 | 7 | 1704 | 0.057379 |
| P3-C16 update 200 | 1711 | 2 | 1709 | 0.022191 |
| P3-C16 update 400 | 1711 | 1 | 1710 | 0.012547 |
| P3-C16 update 600 | 1711 | 2 | 1709 | 0.008950 |

因此 Operator 低概率现象确实存在于训练分布，而且 P3-C16 Stage-C 继续训练后 ALT 选择和平均概率进一步下降。该结果支持 P3-C23 的根因判断：Operator scorer 对 LOCAL_REINSERT 存在严重偏置。它还不能证明 ALT 是有益的，因为本审计没有使用开发集标签，也没有把 40 步旧 Gate 标签当成 80 步收益。

对 P3-C17 旧样本按当前训练轨迹进行的交叉核对，仅发现 Actor 实际提案中的 2 条 ALT：1 条 harmful、1 条 equal-or-unreliable；没有可靠 beneficial ALT 样本。该旧样本来自 40 步协议，不能直接作为本阶段 80 步训练标签。

## 4. A/B 采样方案

已生成：

- `results/p3_c24_training_coverage/p3_c24_A_original_sampling_manifest.json`
- `results/p3_c24_training_coverage/p3_c24_B_stratified_alt_coverage_sampling_manifest.json`

两份 manifest 都保留相同的 150 个独立事件，不复制决策状态：

- A：原始事件级采样权重，全事件 1.0；
- B：仅按训练集扰动类别做温和分层权重：MB-only 1.0、MB+PT 1.25、PT-only 0.75；不使用开发集 J、不使用开发集最优动作、不声称这些事件已经验证为 beneficial ALT。

两份 manifest 明确标记 `sampling_enabled_for_training=false` 和 `beneficial_alt_evidence_available=false`。B 是待后续 80 步训练使用的设计稿，不是已经执行的训练结果。

## 5. 为什么没有启动 A/B PPO 训练

本阶段要求 B 方案提高“有益 ALT 事件”的采样机会，而不是单纯提高 ALT 候选存在事件的频率。当前训练集中：

1. 合法 ALT 候选很多，但未完成 80 步全候选反事实收益计算；
2. 现有 P3-C17/C18 样本为 40 步协议，不能直接迁移到 80 步；
3. MK07–MK08 开发集的 3 个有益 ALT 状态已被明确禁止用于训练权重；
4. 在没有训练集 beneficial ALT 事件级标签时，B 无法合法区别“有益 ALT 事件”和“仅有 ALT 事件”。

因此没有生成三随机种子训练日志，也没有保存伪造的 A/B checkpoint。继续训练会违反数据隔离和收益标签一致性要求。

## 6. 验收问题回答

1. **训练集是否存在足够有益 ALT 案例？** 当前不能确认。合法 ALT 覆盖充足（150/150 事件），但 80 步可靠收益标签不足，不能把它们称为有益案例。
2. **原 Actor 的 ALT 低概率是否存在于训练分布？** 是。成熟 Actor 平均 ALT 概率约 0.057，P3-C16 600-update 降至约 0.009，ALT 实际选择从 7/1711 降到 2/1711。
3. **B 是否提高了有益 ALT 识别？** 尚未训练，不能声称提高。
4. **Candidate 层能否选择正确目标机器？** 尚无足够训练集 beneficial ALT 标签进行判断；P3-C23 的开发集证据显示主要错误发生在 Operator 层，Candidate 层尚未成为首要根因。
5. **B 是否取得调度收益？** 没有执行 A/B 训练和评价，因此没有收益结论。
6. **MB-only 能力是否保留？** 未改变 Actor，历史 MB-only 资产保持不变；不能把未执行的新训练称为能力验证。
7. **是否进入 80 步 Risk Gate 训练？** 不具备条件。应先在 MK01–MK06 重新采集完整 80 步反事实样本，按事件分组建立 beneficial/harmful/equal 标签，再训练匹配 Gate。

## 7. 下一步必要工作

先在 MK01–MK06 的训练事件上完成可断点续跑的 80 步全候选反事实采集，按事件去重并排除截断/不可行分支；只有当 beneficial ALT 事件达到可报告的跨父实例覆盖后，才启用 B 权重并进行三个 seed 的短程 Stage-C 配对训练。随后冻结选定 Actor，重新按 80 步协议训练 Grouped OOF 五成员 Risk Gate。

本阶段没有修改论文正文、没有覆盖原成熟模型、没有访问正式 test。

