# P3-C41 最小训练校准与六场景100步Gate验证

## 1. 执行范围

本轮继续使用PR #26和当前V2 checkpoint，不重新训练Actor，不访问MK09--MK10，不修改目标J、物理约束或成熟2.99资产。固定V2 Actor SHA-256：

`9c7d52d7f603e6d0e25b2a87a4e07569810330c63cbcb3a4a0ea88b9d38424fd`

唯一最终Gate采用 G1：完成状态感知、`epsilon=1e-6`，不使用Top 5%/10%百分位。

## 2. 训练域校准

按监督训练相同的 `Random(735039)` 父事件族划分，从MK01--MK06选择12个训练族和4个留出族；每族选择一个代表事件，最多访问3个真实可达V2条件Residual状态。每条样本使用100步双分支、相同IG续接和独立可行性校验。

校准结果：48条真实提案状态中，双方均显式完成且严格正收益的训练样本仅2条；少于预设20条可靠阈值要求。因此Top 5%/Top 10%阈值不可可靠确定，未使用旧的0.73939/0.74165代理阈值。按预先规则冻结G1，不强制接受配额。校准明细：

`results/p3_c41_effective_learning/minimal_gate_calibration_100.jsonl`

`results/p3_c41_effective_learning/minimal_gate_calibration_100_summary.json`

## 3. 六场景100步真实结果

固定场景为审查指令指定的6个ID，IG、V2 Actor-only、G1各运行一次，共18条真实Episode：

| 场景类别 | IG J | Actor-only J | G1 J | G1接受数 | G1截断 |
|---|---:|---:|---:|---:|---:|
| MB-only（1） | 0.249000 | 11.543000 | 0.249000 | 0 | 0 |
| PT-only（2） | 4.700500 | 0.152000 | **0.097500** | 1 | 0 |
| MB+PT（3） | 2.496667 | 6.297667 | **2.496667** | 0 | 0 |
| 全部（6） | 2.856667 | 5.123333 | **1.322333** | 1 | 0 |

G1共处理79次不同于IG的Residual提案，接受1次、拒绝78次。唯一接受发生在 `mk08_td47_m1_d2_rho1.25_s20261153_PT_only`：IG分支100步截断、Residual分支6步显式完成，`J_IG=9.399`、`J_Residual=0.193`，按完成能力优势规则接受，最终Episode `J=0.193`。该动作不是把截断右移J当成正常收益，而是单独的完成优势类别。

三个MB+PT场景中G1均未接受Residual，最终J与IG一致，避免了Actor-only的有害劣化。MB-only严重劣化场景中，Actor-only为11.543，G1回退IG为0.249。

## 4. 成本与可靠性

G1额外双分支耗时：6个场景合计约597.6秒，平均约99.6秒/场景；其中长链MB+PT约310.8秒，长链PT-only约264.3秒。日志逐动作记录分支J、终止类别、接受原因、实际动作、额外分支步数和完整Episode指标。结果文件支持按场景、Actor hash、Gate模式和100步协议断点恢复：

`results/p3_c41_effective_learning/minimal_gate_100_final.jsonl`

## 5. 结论

1. 训练域没有足够的真实正收益V2提案支持Top 5%或Top 10%阈值，不能声称二者之一更优。
2. 唯一有依据的Gate是G1（完成状态感知+严格正收益，epsilon=1e-6）。
3. G1在本次3个MB+PT场景中阻止了全部有害Residual，最终J不劣于IG。
4. G1保留了被测长链PT-only场景的完成能力优势，并使两场景PT-only平均J从Actor-only 0.152降至0.0975。
5. 该Gate仍是在线双分支前瞻验证机制，计算成本较高，尚不应宣称实时部署或泛化优越性；下一步应先做语义保持的状态缓存优化，再扩大独立验证。

可复现命令：

```powershell
python scr/experiments/ppo_slr/run_p3_c41_minimal_gate_100.py --run-final
```

