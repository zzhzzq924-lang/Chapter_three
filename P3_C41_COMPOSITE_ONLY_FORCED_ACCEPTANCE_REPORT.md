# P3-C41 MB+PT复合扰动专项：F0/F5/F10 100步真实实验

## 1. 范围与冻结条件

本轮只纳入MB+PT复合扰动：开发manifest中现有8个coupled和2个independent，共10个场景。MB-only、PT-only未进入排名、配额或主要结果。检查manifest后没有第11、12个已存在且通过同一物理校验的MB+PT场景，因此未根据J临时生成或挑选新增场景，实际完成10场景而非虚报12场景。

使用100步、原始J、原物理约束和冻结V2 Actor：
`9c7d52d7f603e6d0e25b2a87a4e07569810330c63cbcb3a4a0ea88b9d38424fd`。

## 2. 全局排名与配额

沿每个F0参考轨迹收集合格、合法且与IG下一状态严格非等价的V2 Residual提案。代理评分在运行前固定为单步右移补全的归一化J差，不使用完整Episode最终J。全体10个复合场景合格提案数为 `N=9`，因此：

`K0=0`，`K5=ceil(0.05×9)=1`，`K10=ceil(0.10×9)=1`。

F5与F10配额在本数据集上没有整数分辨率，二者均只有1个计划名额；没有人为放大比例。

## 3. 30条真实Episode结果

| 策略 | 场景数 | 平均J | coupled平均J | independent平均J | 截断 | 可行 | 实际接受 | 累计秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F0 | 10 | 3.435000 | 3.379625 | 3.656500 | 0 | 10/10 | 0 | 124.948 |
| F5 | 10 | 3.445300 | 3.392500 | 3.656500 | 0 | 10/10 | 1 | 125.034 |
| F10 | 10 | 3.445300 | 3.392500 | 3.656500 | 0 | 10/10 | 1 | 125.910 |

逐场景原始记录：`results/p3_c41_effective_learning/forced_acceptance_composite_10_results.jsonl`。

F5/F10唯一实际接受动作发生在：

`mk08_td47_m1_d2_rho2_s20261155_MB_PT`

其最终J由F0的9.385变为F5/F10的9.488，增加0.103，属于真实恶化。其余9个复合场景动作序列和J与F0一致。因而：

- F5：0个场景改善、1个场景恶化、9个持平；
- F10：0个场景改善、1个场景恶化、9个持平；
- coupled平均J增加0.012875；
- independent平均J不变；
- 截断和物理可行率均未变化。

## 4. 结论

在当前固定MB+PT开发场景和代理排名规则下，强制接受5%或10%的Residual均未改善最终J，且两组实际接受比例相同、无法区分。唯一被强制执行的耦合动作造成J恶化0.103。该结果不能外推为总体泛化，但明确证明：在MB+PT专项目标下，不能把PT-only完成优势混入接受机制结论；当前强制Residual接受没有带来复合扰动收益。

本轮未访问MK09/MK10，未训练Actor/Risk Gate，未修改成熟2.99资产、原始J或物理约束。

可复现命令：

```powershell
cd D:\河海研究生\大论文\第三章\代码\gr_hm_ppo_staged_workspace_20260717
python scr/experiments/ppo_slr/run_p3_c41_forced_acceptance_composite.py --build-plan
python scr/experiments/ppo_slr/run_p3_c41_forced_acceptance_composite.py
```

