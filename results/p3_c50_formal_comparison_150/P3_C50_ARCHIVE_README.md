# P3-C50 已完成实验归档（2026-11-30）

## 固定快照

- 原始实验提交：`e75d8b141db254f971a1c9cac80be9633b21e0b0`
- 原实验 PR：#26，分支 experiment/p3-c41-effective-operator-candidate-learning。
- 归档用途：保存已经完成的实验资产、原始记录和论文表，后续 C50-RP1 或消融实验不得覆盖。
- 状态：C50 已提交 600 条运行记录及汇总，**原始结果已保留；严格独立性、DQN实现、复现资产的终版审计仍待 C50-RP1 完成**（PR 评论 7275236501）。这不是对正式独立测试的额外认证。

## 已报送的 MB+PT 结果

固定 MK01–MK10 每个15个场景、共150个，每方法150条，最大100决策步。原报告记录全部可行、无截断。

| 方法 | 平均J | 平均耗时(s) | 报告可行数 |
|---|---:|---:|---:|
| RS_MBPT | 3.440900 | 2.6146 | 150/150 |
| Masked DQN | 4.673207 | 2.5628 | 150/150 |
| IG | 3.487860 | 2.7609 | 150/150 |
| GR-HM-PPO (C48-RP1) | 0.292247 | 10.2063 | 150/150 |

## 归档入口

- [论文表](PAPER_TABLE_4_7_MBPT_150.csv)
- [原始实验报告](P3_C50_FORMAL_COMPARISON_150_REPORT.md)
- [原完成标记](FORMAL_EXPERIMENT_COMPLETED.json)
- [冻结记录](P3_C50_FREEZE_MANIFEST.json)
- 原始记录：`formal_results_600_final.part01.jsonl` 至 `formal_results_600_final.part30.jsonl`；按重建脚本所用 final 前缀，不与旧 part 文件混合。
- [完整正式运行入口](../../scr/experiments/ppo_slr/run_p3_c50_formal_comparison_150.py)
- [基线训练入口](../../scr/experiments/ppo_slr/run_p3_c50_baselines.py)

## 哈希（原记录报告值）

- C48-RP1 checkpoint SHA-256: 09e3a50426c848a0ad40cdefc517dd5e676ce903e375c835ce05899c56ad0152
- C50 manifest SHA-256: 8380fd9570ad74098a3775fd3314e81f2a444fbbb401a3701808e99dc5920f94
- DQN seed2 checkpoint SHA-256: f7a5e3adb3bc39215e4bccc4eb1ca0fa50e8fc8b56ceec2af27c24bab4b6390d
- 原600条结果 SHA-256: ae98d5ffe7242b7f5fef8c8e1a3da50a26d243d08709bf736de1f8614106dbfd

本快照保存 GitHub 当前已有内容；C50 的完整场景manifest与DQN二进制权重未能从原报告路径读取，不声称这两项已经在远端完整备份。请在本地独立备份原始文件并补传，不重生成已跑过的结果。后续实验使用新目录，不修改本快照或成熟2.99资产。
