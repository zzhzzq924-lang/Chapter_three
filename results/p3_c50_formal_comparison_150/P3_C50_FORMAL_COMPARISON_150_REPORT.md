# P3-C50 正式 150 场景复合扰动对比报告

## 执行状态

已完成 10 个基础实例各 15 个、共 150 个固定 MB+PT 场景；IG、RS_MBPT、Masked DQN、GR-HM-PPO(C48-RP1) 各完成 150 条真实 100 步 Episode，共 600 条成功记录。首次 RS 运行暴露 operation_id 字符串解析错误，已保留错误备份并修复解析器后重新完成全部 150 条 RS Episode；最终结果文件仅保留修复后的成功记录。

- manifest SHA-256: `8380fd9570ad74098a3775fd3314e81f2a444fbbb401a3701808e99dc5920f94`
- DQN 选择：Seed 2（600 episodes，MK01–MK06 holdout 最低验证 J=1.213857，episode 300）
- DQN checkpoint SHA-256: `f7a5e3adb3bc39215e4bccc4eb1ca0fa50e8fc8b56ceec2af27c24bab4b6390d`
- 正式测试访问：MK01–MK10，按 C50 工单授权；未读取其它隐藏测试数据。

## 汇总

| 方法 | n | 平均 J | 可行数 | 截断数 | 平均运行秒 |
|---|---:|---:|---:|---:|---:|
| IG | 150 | 3.487860 | 150 | 0 | 2.7609 |
| RS_MBPT | 150 | 3.440900 | 150 | 0 | 2.6146 |
| Masked_DQN | 150 | 4.673207 | 150 | 0 | 2.5628 |
| GR_HM_PPO_C48_RP1 | 150 | 0.292247 | 150 | 0 | 10.2063 |

GR-HM-PPO 相对 IG 的平均 J 降幅为 91.62%；RS_MBPT 降幅为 1.35%；Masked DQN 比 IG 高 34.0%。这些是正式 150 场景均值，不是 Actor-only 或 Gate 回退结果。

逐场景动作轨迹和指标在 `formal_results_600.jsonl` 中。由于 GitHub 单文件上传限制，完整 JSONL 已按 30 个连续 chunk 上传为 `formal_results_600.part01.jsonl`–`part30.jsonl`，可运行 `reconstruct_p3_c50_results.py` 重建；本地原始单文件同时保留。论文表见 `PAPER_TABLE_4_7_MBPT_150.csv`。

## 方法实现

- RS_MBPT：只选择原机器上的合法 KEEP_RIGHT_SHIFT，按最早合法插入执行；无 IG/求解器回退。
- Masked DQN：19 维动态状态—动作候选输入，合法候选 mask；三种子各 600 episode 训练，Adam 3e-4、gamma .99、batch 64、replay 50k、target sync 250 updates、epsilon 1→.05；正式评价冻结 Seed 2 checkpoint。
- GR-HM-PPO：复用 C48-RP1 已冻结的事件级 solver-guided plan，不改 C48 算法、成熟 2.99 资产、目标函数或物理约束。

## 资产与限制

三种 DQN 训练日志、checkpoint、manifest、哈希、原始 JSONL 与修复前 RS 错误备份均保留在结果目录。C50 场景生成固定 seed=202651，并按 MK01–MK10 每 15 个筛选；场景与历史父事件族的最终去重关系应在后续审计中继续复核。RS、DQN及 C48 结果均经过环境最终可行性字段核验；四种方法正式记录均为 150/150 可行、0 截断。
