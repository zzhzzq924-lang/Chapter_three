# P3-C51-RP1 开发验证

在正式900条运行前，使用C50 manifest的固定前10个场景完成60条真实Episode（六组×10），并运行决策边界单元测试。

## 单元测试

`test_p3_c51_rp1_policy.py` 通过：

- A0/A1/A4 在概率0.49拒绝、0.51接受；
- A5 使用监督模型而不是冻结PPO；
- A3 无论模拟概率为0.49还是0.51均不调用模型并直接接受eligible计划；
- mask/specs无效时所有策略组拒绝；
- A2不调用计划，走真实IG。

## 真实10场景验证

- 60条记录，0条ERROR；
- A0模型角色为`frozen_c48_ppo`，实际checkpoint SHA-256为`09e3a50426c848a0ad40cdefc517dd5e676ce903e375c835ce05899c56ad0152`；
- A5模型角色为`supervised_only`，checkpoint SHA-256为`8e0bb99f96f546666179ded9157b1c0b273ed3d64ec2c732f363f88a17866feb`；
- A3的概率字段为null且模型角色为none；
- A2无solver调用，直接执行真实IG；
- A0/A3/A5均出现可接受但执行失败后回退IG的记录，失败原因保留为`exact_semantic_move_unavailable`，没有使用任意legal[0]替代；
- A4在独立非预约环境中只按精确spec匹配，无法完成时回退IG。

验证原始记录：`dev_validation_10.jsonl`。通过后才允许运行正式入口。

