# P3-C50 正式 150 场景复合扰动对比报告

## 执行状态

已完成 10 个基础实例各 15 个、共 150 个固定 MB+PT 场景；IG、RS_MBPT、Masked DQN、GR-HM-PPO(C48-RP1) 各完成 150 条真实 100 步 Episode，共 600 条记录。结果来自 `formal_results_600.jsonl`，无训练中评价混入正式结果。

- manifest SHA-256: `8380fd9570ad74098a3775fd3314e81f2a444fbbb401a3701808e99dc5920f94`
- DQN 选择：Seed 2（600 episodes，holdout 最低验证 J=1.213857，episode 300）
- DQN checkpoint SHA-256: `f7a5e3adb3bc39215e4bccc4eb1ca0fa50e8fc8b56ceec2af27c24bab4b6390d`
- 正式测试访问：MK01–MK10；未使用 MK09–MK10 之外的隐藏数据，C50 本身按工单授权进行正式测试。

## 汇总

| 方法 | n | 平均 J | 可行数 | 截断数 | 平均运行秒 |
|---|---:|---:|---:|---:|---:|
| IG | 150 | 3.487860 | 150 | 0 | 2.7609 |
| RS_MBPT | 150 | 3.440900 | 150 | 0 | 2.6146 |
| Masked_DQN | 150 | 4.673207 | 150 | 0 | 2.5628 |
| GR_HM_PPO_C48_RP1 | 150 | 0.292247 | 150 | 0 | 10.2063 |


完整逐场景和动作轨迹见 `formal_results_600.jsonl`；论文表见 `PAPER_TABLE_4_7_MBPT_150.csv`。所有四种方法使用同一原始调度、同一复合事件、同一 100 步上限、同一物理约束和同一 J。

## 方法实现

- RS_MBPT：只选择原机器上的合法 KEEP_RIGHT_SHIFT，按最早合法插入执行；无 IG/求解器回退。
- Masked DQN：19 维动态状态-动作候选输入，合法候选 mask，三种子各 600 episode 训练；正式评价冻结 Seed 2 checkpoint。
- GR-HM-PPO：复用 C48-RP1 已冻结的事件级 solver-guided plan，不改 C48 算法、成熟 2.99 资产、目标函数或物理约束。

## 资产与限制

三种 DQN 训练日志、checkpoint、manifest、哈希和原始 JSONL 均保留在本目录。C50 场景生成采用固定 seed=202651，并按 MK01–MK10 每 15 个筛选；应在后续审计中继续核验与历史父事件族的去重关系。RS 与 DQN 的五项指标字段已写入正式记录；C48 记录沿用其完整指标。

