# P3-C53-RP2 Hurink 十二组算例恢复与复合扰动验证报告

## 第一阶段恢复结论

历史 C53 的 `formal_results.jsonl` 可在本地解析为960条，但未找到正式运行时 SHA-256 `2e8ca473...` 或此前记录的 `68d53741...` 原始 Manifest。当前可用 Manifest 与历史结果的 scenario_id 交集为0，因此输出 `HISTORICAL_EXPERIMENT_RECOVERY_FAILED`，没有重写历史结果。

## 第二阶段冻结场景

RP2 使用固定 Hurink-Rdata 提交 `ac4c3402312bfbeafcf4472d78be567d4e6b46ab`，12个 LA 实例、每实例轻度10/重度10，共 `240` 个场景。Manifest SHA-256：`1f56571fae3339933ca0fb9bff086c4bf5433aea7dbbc0490cfa4ed7a9746f25`。耦合证据由共享故障机器与PT后继/传播工序的交集或作用域扩张构成，写入每个场景的 `coupling_evidence`，不是仅依据 adjustable_operations 数量。

场景分类：`{'composite-coupled': 120, 'composite-independent': 120}`。四种算法均使用同一冻结事件、同一初始调度、100步上限和真实 `env.step()`。

## 总体平均J

|算法|记录数|平均J|
|---|---:|---:|
|GR_HM_PPO|240|4.187571|
|IG|240|10.534550|
|Masked_DQN|240|16.136104|
|RS|240|20.391892|

## 按复合扰动类型

|类型|算法|记录数|平均J|可行率|
|---|---|---:|---:|---:|
|composite-coupled|GR_HM_PPO|120|4.871175|1.000|
|composite-coupled|IG|120|10.720533|1.000|
|composite-coupled|Masked_DQN|120|17.335775|1.000|
|composite-coupled|RS|120|21.713442|1.000|
|composite-independent|GR_HM_PPO|120|3.503967|1.000|
|composite-independent|IG|120|10.348567|1.000|
|composite-independent|Masked_DQN|120|14.936433|1.000|
|composite-independent|RS|120|19.070342|1.000|

## 正式执行完整性

- 结果记录：`960` / 期望 `960`
- 错误/截断/不可行：`0 / 0 / 0`
- 方法计数：`{'IG': 240, 'RS': 240, 'Masked_DQN': 240, 'GR_HM_PPO': 240}`
- 审计状态：`AUDIT_READY`

## GR-HM-PPO计划执行

- `SOLVER_GUIDED_PLAN` 成功执行：`141`
- `FALLBACK_IG_INVALID_PLAN`：`15`
- `KEEP_IG_POLICY_REJECT`：`40`
- `KEEP_IG`：`44`
- `INTERFACE_BLOCKED`：`196`
- 成功执行计划相对同场景 IG 的平均真实 J 改善：`10.803369`

`solver_plan_placements` 仅是计划载荷；实际成功执行以结果行的 `decision=SOLVER_GUIDED_PLAN` 且最终可行作为统计口径。逐场景审计见 `gr_hm_ppo_execution_audit.csv`。

## 结果文件

`frozen_manifest.json`、`frozen_manifest.sha256`、`formal_results.jsonl`、`summary_by_instance.csv`、`summary_by_severity.csv`、`summary_by_coupling.csv`、`gr_hm_ppo_execution_audit.csv` 和 `formal_integrity_report.json` 均由本次冻结快照生成。

