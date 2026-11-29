# P3-C43 MB+PT复杂训练数据扩充与评价报告

## 执行范围

本轮仅使用 MK01--MK06 生成训练数据，开发评价仅使用固定的10个 MK07--MK08 MB+PT场景；代码未读取 MK09--MK10，`formal_test_accessed=false`。成熟2.99模型、原J、物理约束和历史结果均未覆盖。

## 数据生成

`generate_p3_c43_mbpt_manifest.py` 使用真实初始调度、`classify_composite_event`、`pipe.make_env(...).reset()`和联合约束验证，生成72个新父事件族（每个MK01--MK06各12个，其中8 coupled、4 independent），每族low/medium/high三个合法倍率/窗口变体，共216个场景。生成审计记录3626次尝试，未把旧训练manifest写回。

产物：`results/p3_c43_mbpt_data_expansion/expanded_mbpt_manifest.json`、`physical_parent_manifest.jsonl`、`generation_audit.json`。

状态扩展实际得到216个可复现状态（每场景固定初始IG状态，另保留残差轨迹构造信息），代理候选记录358条，其中正95、负250、等价/未评分13。由于当前合法非等价候选密度不足，不能通过复制记录凑出720条独立gold；本轮完成120条真实100步双分支gold（26正、94负、0等价，全部可比较）。因此“目标720”未达到，报告按实际数量而非虚报完成。

父事件族划分已冻结：每个MK 9 train / 3 validation，train/validation交集为空，文件为 `expanded_family_split.json`。旧RP2数据未混入新gold。

## D0/D1/D2监督训练

三个方案均以V2 source actor hash `9c7d52d7f603e6d0e25b2a87a4e07569810330c63cbcb3a4a0ea88b9d38424fd`初始化，固定seed=735、lr=1e-4、两阶段候选收益/排序损失，冻结global/gate/value等非目标参数；没有PPO、Risk Gate或网络结构改动。

| 方案 | gold行数 | 状态数 | train/val状态 | 最佳验证gain MAE |
|---|---:|---:|---:|---:|
| D0 | 40 | 23 | 17/6 | 0.247498 |
| D1 | 80 | 42 | 33/9 | 0.177067 |
| D2 | 120 | 59 | 44/15 | 0.520871 |

检查点位于 `results/p3_c43_mbpt_data_expansion/checkpoints/D0_best.pt`、`D1_best.pt`、`D2_best.pt`，训练日志为 `training_D0.jsonl`、`training_D1.jsonl`、`training_D2.jsonl`，汇总为 `training_summary.json`。D1验证误差最低，D2未因样本增加而自动改善，说明标签覆盖/跨族泛化仍是瓶颈。

## 固定10场景100步真实评价

脚本 `run_p3_c43_dev_100.py` 对每个固定场景运行IG、原V2、D0、D1、D2，共50条真实Episode（每种方法10条；D0/D1/D2为本轮新增30条），使用同一环境、100步上限和最终完整性验证。

| 方法 | 场景数 | 平均J | 可行数 | 截断数 | 平均运行时间(s) |
|---|---:|---:|---:|---:|---:|
| IG | 10 | 3.4350 | 10 | 0 | 3.7252 |
| V2 original | 10 | 6.8812 | 10 | 0 | 4.1764 |
| D0 | 10 | 6.9100 | 10 | 0 | 12.6062 |
| D1 | 10 | 13.6371 | 10 | 0 | 12.5941 |
| D2 | 10 | 3.4350 | 10 | 0 | 12.7516 |

逐Episode原始记录：`dev_D0_D1_D2_100.jsonl`；汇总：`dev_D0_D1_D2_summary_100.json`。D2在本固定开发集上与IG均值相同，不代表优于IG；D0/D1仍劣于IG。所有Episode均通过物理可行性检查且无截断，因此差异不是由补全或截断口径造成。

## 结论与限制

1. 72/216扩充目标已完成，场景生成具有真实父事件和联合约束证据。
2. 720 gold目标未完成：当前状态下可获得的独立可比较gold只有120条；继续复制会破坏父事件独立性，因此未伪造。
3. D1验证误差最低，但固定10场景中没有优于IG；D2与IG持平而非获得稳定收益。
4. 本结果不支持进入长期PPO或Risk Gate训练。下一步应先扩大真实状态阶段/父事件中可产生可比较候选的覆盖，并重新达到目标gold规模，再冻结数据后重做监督验证。

## 可复现命令

```powershell
python scr/experiments/ppo_slr/generate_p3_c43_mbpt_manifest.py
python scr/experiments/ppo_slr/p3_c43_mbpt_dataset.py
python scr/experiments/ppo_slr/run_p3_c43_scale_train.py
python scr/experiments/ppo_slr/run_p3_c43_dev_100.py
```

