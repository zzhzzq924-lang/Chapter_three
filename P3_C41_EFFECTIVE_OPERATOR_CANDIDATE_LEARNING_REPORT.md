# P3-C41 有效 Operator Candidate 学习与实际调度收益修复报告

## 1. 基线与范围

本阶段以 PR #24 的 V2 可训练修复 commit 0673b8f2a89886d6cfcd79a6b24b1095cfacfc6b 为代码基线，以论文最终 2.99 成熟资产为算法基准。未修改 V1、成熟 Actor、Risk Gate、综合目标 J 或物理约束；未访问 MK09--MK10。

## 2. V2 真实训练修复

Operator 训练优化器现在实际包含 operator_scorer、operator_candidate_encoder、operator_residual_head；global encoder 和 Gate 模块保持冻结。20 个 Operator epoch、10 个 Candidate epoch、学习率 1e-4、batch size 32 已按要求执行。

四组新 checkpoint 的最大参数变化：

| 组 | Operator scorer | Candidate scorer | V2 candidate encoder | V2 residual head |
|---|---:|---:|---:|---:|
| A V1 原监督 | 0.02449 | 0 | 不适用 | 不适用 |
| B V1 修正监督 | 0.03587 | 0.00505 | 不适用 | 不适用 |
| C V2 原监督 | 0.02468 | 0 | 0.02550 | 0.02443 |
| D V2 修正监督 | 0.03911 | 0.00505 | 0.04676 | 0.04312 |

因此 V2 新增模块已在真实训练循环中更新。

## 3. 同状态候选价值与事件族留出

150 个 MK01--MK06 训练事件、每事件最多 3 个 IG 可达状态，共建立 450 条状态表；Operator ALT/LOCAL 比较 349 条，ALT 内目标机器比较 171 条。每条 pair 现在带有 family_id 和 state_id。

事件族切分为 120/30，训练与验证族交集断言通过。balanced 监督不再是空参数：Operator 训练阶段按 ALT 优于 LOCAL、LOCAL 优于 ALT 两类等量采样，训练 pair 287 条，留出验证 pair 62 条。

严格父事件留出结果：

| 组 | Operator 留出准确率 | Operator 留出 margin | Candidate 留出准确率 |
|---|---:|---:|---:|
| A V1 原监督 | 0.548387 | 0.836508 | 未训练 |
| B V1 修正监督 | 0.548387 | 0.419791 | 0.290323 |
| C V2 原监督 | 0.548387 | 0.798934 | 未训练 |
| D V2 修正监督 | **0.693548** | 0.434767 | 0.290323 |

D 是唯一提升 Operator 留出识别的方案；Candidate 机器泛化仍较弱。

## 4. 全量 26×3=78 条真实开发 Episode

修正后的评价脚本支持 JSONL 即时落盘、heartbeat、异常 traceback、每步候选生成耗时和 model/scenario/checkpoint 断点续跑。正式 Actor-only 协议使用强制 INTERVENE，80 步上限和原始 J 保持不变。

完整记录文件：dev_evaluation_forced_intervene_v2.jsonl，共 78 条。

| 方案 | 平均 J | 可行 | 截断 | ALT 选择 | LOCAL 选择 |
|---|---:|---:|---:|---:|---:|
| IG | 3.349154 | 26/26 | 4 | 0 | 0 |
| B V1 corrected | 5.169038 | 26/26 | 4 | 0 | 735 |
| D V2 corrected | **2.900615** | 26/26 | 0 | 23 | 416 |

按 manifest 的场景模式：

- MB-only 8：IG 0.576500，B 4.913500，D 0.602500；
- PT-only 8：IG 6.014500，B 3.255125，D 0.177125；
- MB+PT 全部 10：IG 3.435000，B 6.904600，D 6.917900。

复合场景拆分：MB+PT coupled 8：IG 3.379625，B 7.716625，D 7.674875；MB+PT independent 2：IG 3.656500，B 3.656500，D 3.890000。评价记录已按场景 ID 后缀规范化：MB-only/PT-only 不再继承复合事件标签，`event_type`、`coupling_label` 与 `scenario_mode` 一致。

D 的总体改善主要来自 PT-only；MB+PT 复合场景仍未改善，不能把总体平均 J 改善宣称为复合扰动算法成功。

## 5. MB-only 严重劣化根因

在 mk07_td467_m2_d2_rho1.25_s20261149_MB_only：IG J=0.249；B V1 J=8.406，连续 4 步选择 LOCAL。第 0 步同状态候选为 LOCAL J=8.406、ALT(M4) J=3.374、ALT(M3) J=0.301；V1 Operator 概率为 KEEP 0.3322、ALT 0.1927、LOCAL 0.4752。D V2 第 0 步选择 ALT 目标机器 M3，最终 J=0.301，随后三步 LOCAL。

这证明 V1 的劣化来自 Operator 对有益 ALT 的错误排序，而非可行性失败。诊断文件为 mb_only_degradation_diagnostic.json。

## 6. 当前结论

1. 已修复 V2 新模块实际被冻结的问题。
2. 已完成真正的 120/30 事件族留出监督验证，且 balanced 采样实际生效。
3. D V2 能在 MB-only 已知劣化案例中识别有益 ALT，并在全开发集达到平均 J=2.900615。
4. 但 D 在 MB+PT 10 场景平均 J=6.917900，高于 IG 的 3.435000；Candidate 留出准确率仍为 0.290323。
5. 因此本次尚未证明 MB+PT 复合扰动的完整收益学习已经解决；不启动 PPO 长期训练和 Risk Gate。

## 7. 可复现命令

```powershell
cd D:\河海研究生\大论文\第三章\代码\gr_hm_ppo_staged_workspace_20260717
python scr/experiments/ppo_slr/run_p3_c41_effective_learning.py
python scr/experiments/ppo_slr/run_p3_c41_dev_evaluation.py
python scr/experiments/ppo_slr/run_p3_c41_mb_only_diagnostic.py
```


