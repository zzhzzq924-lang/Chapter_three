# P3-C42 MB+PT Operator/Candidate专项监督训练报告

## 1. 数据与划分

仅使用MK01--MK06训练manifest中标记为`MB+PT`的样本，未纳入MB-only或PT-only。复用C41 `same_state_value_tables.json`，共210个状态表；重新构建状态Observation和Operator/Candidate动作映射，并把IG作为显式安全基准。根据同状态单步右移补全J相对IG的差值构造正/负监督，忽略持平样本用于排序。

实际构建19条跨Operator比较、65条Candidate比较。按父事件族留出：Operator训练族9个、验证族3个；Candidate使用相同父族隔离。样本数量低于原始487条候选记录，是因为只保留可从当前Observation合法映射的、具有明确收益方向的比较，避免使用失配动作标签。

## 2. 专项训练

冻结Global Encoder、原Gate、Value head及其他非目标参数，仅更新Operator/Candidate相关模块（含operator_candidate_encoder和operator_residual_head）。采用固定学习率1e-4、20轮成对排序训练，保留原V2网络结构和动作mask。训练损失由0.873090下降至0.838855；目标模块参数发生非零变化，训练checkpoint：

`results/p3_c42_mbpt_supervised/mbpt_operator_candidate_supervised.pt`

留出诊断：Operator训练准确率0.2308、父族验证准确率0.5000；Candidate训练准确率0.2745、验证准确率0.4286。训练没有显示稳定的跨父族动作排序优势，因此不能将监督损失下降解释为泛化成功。

## 3. 固定10个MB+PT开发场景100步真实评价

| 方法 | 全部平均J | Coupled平均J | Independent平均J | 可行率 | 截断 |
|---|---:|---:|---:|---:|---:|
| IG | 3.435000 | 3.379625 | 3.656500 | 10/10 | 0 |
| 原冻结V2 Actor | 6.881200 | 7.674875 | 3.706500 | 10/10 | 0 |
| C42监督Actor | 5.907600 | 6.457875 | 3.706500 | 10/10 | 0 |

C42相对原V2平均J下降0.9736，但仍比IG高2.4726；Coupled平均J从7.674875降至6.457875，但仍高于IG 3.379625。Independent平均J与原V2相同，仍高于IG。三种方法均保持物理可行且无截断。

逐场景结果和动作轨迹：

`results/p3_c42_mbpt_supervised/mbpt_dev_comparison_100.jsonl`

## 4. 结论

本次确实完成了MB+PT专属监督训练、保存了新checkpoint并完成10场景真实Episode评价。专项训练降低了部分V2劣化，但没有使Actor达到IG水平，也没有证明跨父事件的Operator/Candidate收益识别已经可靠。未启动长期PPO或Risk Gate训练；原始J、成熟2.99资产和物理约束保持不变，未访问MK09--MK10。

可复现命令：

```powershell
cd D:\河海研究生\大论文\第三章\代码\gr_hm_ppo_staged_workspace_20260717
python scr/experiments/ppo_slr/run_p3_c42_mbpt_supervised_training.py
python scr/experiments/ppo_slr/run_p3_c42_mbpt_dev_evaluation.py
```

