# P3-C53-RP1 正式实验归档与执行真实性审计

## 审计结论

**NOT_AUDIT_READY**。本地历史 `formal_results.jsonl` 可完整解析，但正式结果与当前可用 manifest 的场景 ID 零交集，因此当前状态不能标记为 `AUDIT_READY`，也不能用当前 manifest 重建历史事件。

## 1. 文件完整性

- `formal_results.jsonl`：960 条，解析错误 0 条，SHA-256 `e12620c3f1bab84944c5d528140b16a38b02906caf621b40ba5d94f4addce951`。
- 方法计数：{'IG': 240, 'RS': 240, 'Masked_DQN': 240, 'GR_HM_PPO': 240}；唯一场景 240；每场景四算法：True。
- 当前 `hurink12_manifest.json`：可解析，240 个场景，SHA-256 `536c1a08a5065a304b4e571c3be45ff2138e40040fb5075d5638dffcdba38526`。
- 结果/当前 manifest 交集：0；结果缺失于 manifest：240；manifest 缺失于结果：240。

因此，960 条结果本身完整，但不能证明其与当前 manifest 一一对应。

## 2. Manifest 版本链

|来源|SHA-256|可否由本地文件复核|
|---|---|---|
|正式运行记录（历史报告记载）|`2e8ca473...`|否|
|此前重新生成记录（历史报告记载）|`68d53741...`|否|
|当前 `hurink12_manifest.json`|`536c1a08a5065a304b4e571c3be45ff2138e40040fb5075d5638dffcdba38526`|是|
|`formal_summary.json` 中的 manifest_sha256|`536c1a08a5065a304b4e571c3be45ff2138e40040fb5075d5638dffcdba38526`|是|

当前 manifest 与 summary 一致，但其 ID 不匹配历史结果；甘特图不能声称 `manifest_id_exact_match=true`。

## 3. GR-HM-PPO实际决策审计

|项目|数量|
|---|---:|
|GR-HM-PPO记录|240|
|`plan_mask=1`|232|
|非空计划载荷|227|
|计划工序位置总数|25731|
|明确接受并执行且最终有效|223|
|执行失败后回退 IG|4|
|策略拒绝并保留 IG|5|
|无计划直接保留 IG|8|

`INTERFACE_BLOCKED` 共 232 条，`NO_STRICT_IMPROVEMENT` 共 8 条。`solver_plan_placements` 只是计划载荷，不能直接计为执行次数。本审计使用结果行中明确的 `decision` 字段统计执行；逐场景明细见 `gr_hm_ppo_decision_audit.csv`。

## 4. 复合扰动分类

当前 manifest 的分类规则是：`len(adjustable_operations) > 1` 才标记 `composite-coupled`。当前240个重新生成场景均为 `composite-independent`，说明本次生成实例的可调整范围没有形成共享机器/后继传播的多工序作用域。三个代表性场景证据见 `coupling_classification_evidence.csv`。

这不是对历史正式结果的重新标注；如果需要真实耦合场景，应另立 RP2，重新冻结事件与结果。

## 5. 保留与建议

未修改历史 `formal_results.jsonl`、成熟模型或C50/C51/C52资产。当前结论为 `NOT_AUDIT_READY`。在恢复正式运行时的原始 manifest 快照或重新运行一套明确标记为 C53-RP1-rerun 的实验前，不应将本批结果用于论文中宣称“事件与指标已完全一一对应”。

输出文件：`audit_summary.json`、`gr_hm_ppo_decision_audit.csv`、`coupling_classification_evidence.csv`。
