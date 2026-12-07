# P3-C53-RP2 归档说明

本目录保存 Hurink-Rdata 十二组算例的 RP2 复合扰动正式实验快照。

## 历史恢复结论

C53-RP1 的历史正式 manifest（运行时 SHA-256 前缀 `2e8ca473`）在当前本地工作树、可见 worktree、Git 对象及实验备份中均未找到；现有历史 `formal_results.jsonl` 的场景 ID 与可用旧 manifest 交集为 0，因此不能把旧结果伪装成可恢复的原始快照。RP2 使用独立冻结快照重新运行，未覆盖 RP1 资产。

## RP2 冻结快照

- 场景：240（12 个实例 × 20）
- 结果：960（每场景 IG、RS、Masked_DQN、GR_HM_PPO 各 1 条）
- 耦合分类：`composite-coupled` 120，`composite-independent` 120
- Manifest SHA-256：`1f56571fae3339933ca0fb9bff086c4bf5433aea7dbbc0490cfa4ed7a9746f25`
- Results SHA-256：`82bd5063b3d0b7ed0fecb213102c170f56f4d064f4b78f2108c1f3a4198ac21e`

正式结果和 manifest 的压缩分片位于 `archive_parts/`。分片按文件名排序后拼接并 gzip 解压即可恢复原始文件。使用：

```powershell
python scr/experiments/ppo_slr/merge_p3_c53_rp2_archive.py results/p3_c53_rp2_hurink12_mbpt/archive_parts --output-dir restored_p3_c53_rp2
```

脚本会检查分片顺序、恢复文件大小和 SHA-256；不会重新生成场景或结果。

PNG/SVG 图表、逐场景 CSV、GR-HM-PPO 执行审计及 `formal_integrity_report.json` 均来自同一冻结 manifest。
