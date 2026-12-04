# P3-C43-RP1 复杂MB+PT训练数据扩充与严格规模对照

## 范围与资产保护

本轮在独立目录 `results/p3_c43_rp1_mbpt_expansion/` 执行，保留上一轮C43结果不覆盖。仅使用MK01--MK06生成/训练；固定开发评价使用10个MK07--MK08 MB+PT场景；未访问MK09--MK10，未训练PPO或Risk Gate，成熟2.99模型、原J和物理约束不变。

## 多阶段状态采集

`p3_c43_rp1_dataset.py` 重新沿真实环境轨迹采集：

- 每个场景沿IG执行后记录step 1--4的不同状态；
- 在真实V2强制INTERVENE提案合法且非等价时，执行该proposal并重建下一状态，保留最多2个残差偏离状态；
- 每个状态保存完整prefix、fingerprint、候选op/candidate/flat/action_key、policy hash和协议hash，并重放校验。

结果为971个去重状态、2595条合法候选记录，其中613个IG轨迹状态、107个真实V2偏离状态；状态步数分布为step1=209、step2=208、step3=161、step4=142（其余为多阶段去重/短episode状态）。每个MK均覆盖：MK01 136、MK02 176、MK03 150、MK04 143、MK05 192、MK06 174。

## 父事件族划分

从manifest显式`parent_composite_id`读取族身份，所有严重度变体保持同族同split。每个MK固定9个train族/3个validation族，交集为空；划分在gold运行前冻结，文件为`family_split.json`。

## 720条真实gold

固定计划按MK各120条，共720条，plan hash：

`a85d8f10742e3e2ec3ed25e675e3504304a9d6a3afac0cc3aa966ea6ac36fe3c`

每条gold_id由fingerprint、action_key、100步协议及plan版本哈希得到，唯一性断言通过。每条运行前重建状态并检查IG flat一致、候选合法且非等价，之后使用`RelativeIGAcceptanceGate._run_branch`对IG和候选执行同一100步固定IG续接。

| 指标 | 数量 |
|---|---:|
| planned | 720 |
| attempted | 720 |
| comparable | 720 |
| positive | 183 |
| negative | 537 |
| equal | 0 |
| remaining | 0 |

Gold进度逐条flush并支持按gold_id断点续跑，原始记录为`gold_progress.jsonl`，审计为`gold_audit.json`。正收益覆盖所有MK：MK01 22、MK02 40、MK03 26、MK04 36、MK05 14、MK06 45。

## D0/D1/D2训练

`run_p3_c43_rp1_scale_train.py` 直接复用了RP2的`build_losses`、`configure_stage`、IG锚定listwise、gain/sign、Operator/Candidate排序损失和两阶段冻结协议。D0使用原RP2训练族/有效数据；D1加入固定约半数新增训练族；D2加入全部新增训练族。所有组共享同一验证集（230状态），不再使用40/80/120条gold切片比较。

固定source actor hash：`9c7d52d7f603e6d0e25b2a87a4e07569810330c63cbcb3a4a0ea88b9d38424fd`。

| 组 | train状态 | shared val状态 | optimizer steps |
|---|---:|---:|---:|
| D0 | 162 | 230 | 115 |
| D1 | 426 | 230 | 280 |
| D2 | 689 | 230 | 440 |

检查点：`checkpoints/D0_best.pt`、`D1_best.pt`、`D2_best.pt`；日志：`training_D0.jsonl`、`training_D1.jsonl`、`training_D2.jsonl`；汇总：`training_summary_rp1.json`。

## 固定10场景100步评价

脚本`run_p3_c43_rp1_dev_100.py`运行IG、原V2及D0/D1/D2，共50条真实Episode（其中D0/D1/D2为本轮新增30条，IG/V2为配对记录）。

| 方法 | 平均J | 可行 | 截断 | 非等价Residual次数 | 平均运行时间(s) |
|---|---:|---:|---:|---:|---:|
| IG | 3.4350 | 10/10 | 0 | 0 | 3.8151 |
| V2 original | 6.8812 | 10/10 | 0 | 0 | 4.2766 |
| D0 | 3.4884 | 10/10 | 0 | 5 | 12.8337 |
| D1 | 12.2307 | 10/10 | 0 | 31 | 12.8446 |
| D2 | 6.9370 | 10/10 | 0 | 11 | 12.8035 |

D0接近但略劣于IG；D1因更多非等价干预而明显劣化；D2仍劣于IG。没有把“回退IG”解释为改进，也未用开发集结果重新调参。

## 结论

本轮已完成审查要求的971多阶段状态、720/720真实gold、跨MK族划分、共享验证集和D0/D1/D2实际训练/评价。数据规模扩大没有自动转化为收益：当前新增监督模型仍无法稳定筛选有益Residual，下一步应优先分析RP2收益标签与候选执行结果的泛化误差，而不是启动长期PPO或Risk Gate训练。

## 可复现命令

```powershell
python scr/experiments/ppo_slr/p3_c43_rp1_dataset.py
python scr/experiments/ppo_slr/run_p3_c43_rp1_scale_train.py
python scr/experiments/ppo_slr/run_p3_c43_rp1_dev_100.py
```

