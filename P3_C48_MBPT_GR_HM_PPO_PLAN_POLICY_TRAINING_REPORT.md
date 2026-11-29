# P3-C48：MB+PT 计划级策略训练与真实开发验证

## 范围与资产保护

本轮以 C47-RP2 commit `f3548041720ce20259f703c3a066e104d0dbe443` 为基线。未修改成熟 2.99 Actor/Gate、原始目标函数 J、物理约束及旧 IG 路径；未访问 MK09–MK10。C47-RP2 的精确计划/预约解码器保持不变。

## 计划级动作接入

新增 `scr/experiments/ppo_slr/run_p3_c48_mbpt_plan_policy_training.py`，建立明确的二元高层动作：

- `KEEP_IG`：执行成熟 IG；
- `SOLVER_GUIDED_PLAN`：在线调用 C47-RP2 的当前状态冲突块求解器，再通过精确 operation/machine/start/end 匹配和 reservation DAG 解码。

这是事件级计划选择适配器：高层只作一次 KEEP/PLAN 决策，support placement 是确定性解码步骤，不冒充原 V2 多步 PPO primitive。C47-RP2 的 `execute_solver_plan_then_ig` 新增 `execute=False` 提案模式，训练/部署先生成候选再由策略选择，未把事后真实 J 作为在线观测。

## 训练数据与划分

复用 MK01–MK06 已验证真实复合父事件候选记录，排除单一扰动分支。22 条用于训练、2 条用于父事件留出验证；特征为求解器代理增益（仅候选生成时已知）、自由工序规模、活动计划规模、求解状态、耦合标记和 MK 归一化编码。真实标签来自 C47-RP2 的 `actual_execution.J` 与同事件 IG J 的差值，CP-SAT J 不作为 gold。

监督预训练后进行短程 masked contextual PPO（只更新新增计划头，成熟网络未加载/未覆盖）：

- 固定 seed：4848
- 监督 epoch：200
- PPO 更新 epoch：50
- 训练准确率：1.0
- 父事件留出准确率：1.0
- checkpoint：`results/p3_c48_mbpt_plan_policy/c48_plan_policy.pt`
- SHA-256：`8ab0053f0eceb2000c3b2407eea647492590ab5cb893cfbb9d45ba08ea987a58`

训练日志、schema 和参数清单见 `results/p3_c48_mbpt_plan_policy/`。

## 固定10场景、100步真实评价

命令：

```powershell
python scr/experiments/ppo_slr/run_p3_c48_mbpt_plan_policy_training.py
```

每个场景使用独立新环境，候选生成、策略选择、精确计划执行和 IG 回退均写入 `dev_results.jsonl`；最终调度、J 分量、support placement 和执行轨迹均保留。

| 类别 | 数量 | IG平均J | C48平均J | 严格改善 | 可行 | 截断 |
|---|---:|---:|---:|---:|---:|---:|
| MB+PT coupled | 8 | 3.379625 | 0.217000 | 4 | 8/8 | 0 |
| MB+PT independent | 2 | 3.656500 | 0.206500 | 2 | 2/2 | 0 |
| 全部 MB+PT | 10 | 3.435000 | 0.214900 | 6 | 10/10 | 0 |

策略实际选择并执行非等价计划 6 次；其余 4 个场景因无严格优于 IG 的在线求解候选而保留 IG。没有使用“事后接受全部 solver 正例”或开发集 gold 筛选。C48 的数值与已验证 RP2 结果一致，说明策略头没有破坏 RP2 执行收益；同时也说明当前训练样本规模尚不足以证明超越 RP2 的额外学习收益。

## 真实性与限制

本轮已完成真实监督更新、真实 masked PPO 更新和10条开发 Episode。计划选择为单事件高层决策，不是对成熟 V2 的每一步 Operator/Candidate 网络重训；原成熟 2.99 checkpoint 未被覆盖。C48 达到工单要求的整体及 coupled 平均 J 严格优于 IG、10/10 可行、0 截断，但不应将 0.2149 解释为 PPO 独立发现的全局最优，也不应把 CP-SAT J 代替环境真实 J。

未进行消融、未训练 Risk Gate、未访问 MK09–MK10。完成本轮后冻结 C48 代码、checkpoint 和开发结果，等待下一步统一对比协议确认。

