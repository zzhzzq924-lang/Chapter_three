# P3-C48-RP1：无标签泄漏 Masked PPO 修复与验收

## 范围

本轮基于 C48 commit `011e83a7e54d0bd919ac0ee298e0985545dddb47`，保留 C47-RP2 的求解器、精确计划/预约解码、IG、原 J、物理约束和成熟 2.99 资产。未访问 MK09–MK10，未训练旧 Risk Gate，未修改候选搜索。

## 已修复问题

新增 `run_p3_c48_rp1_leak_free_masked_ppo.py`：

1. `proposal_observation()` 只使用执行前可知字段：IG参考 J、solver 代理 J/增益、solver 可行状态、free key/spec 数量、耦合/机器/倍率和计划结构差异。它不读取 `actual_execution`、label、positive、真实执行状态或最终 J。
2. `execute=False` 只生成 proposal；真实执行在独立环境中完成，标签单独保存为 `actual_gain=J_IG-J_action`。CP-SAT J 只用于 proposal 特征，不作为 gold。
3. 真实复合父事件重新采集：70 个独立父族、70 条 proposal，37 条真实正收益、33 条非正/失败；父族留出 56/14，训练和验证族零交集，验证集同时包含正/非正样本。
4. PPO 改为真正的事件级 masked clipped PPO：固定采样时 old policy/log-prob，保存 advantage，使用 `ratio=exp(new_logprob-old_logprob)`、clip 范围 `[0.8,1.2]`、四轮 epoch、entropy、clip fraction、gradient norm；无计划样本 PLAN mask=0，只允许 KEEP_IG。
5. 增加 eval-only 入口时从磁盘加载并校验 checkpoint SHA，不会评价时重新训练。

## 训练结果

- 监督预训练：200 epochs；训练/留出日志写入 `results/p3_c48_rp1_leak_free/training_log.json`。
- masked PPO：50 updates，每 update 4 epochs；日志包含 old/new log-prob、advantage、ratio、clip fraction、entropy、loss、gradient。
- checkpoint：`results/p3_c48_rp1_leak_free/c48_rp1_masked_ppo.pt`
- SHA-256：`09e3a50426c848a0ad40cdefc517dd5e676ce903e375c835ce05899c56ad0152`

训练集/父族留出统计：

| 集合 | 父族数 | 样本数 | 正收益 | 非正/失败 |
|---|---:|---:|---:|---:|
| train | 56 | 56 | 31 | 25 |
| validation | 14 | 14 | 6 | 8 |

留出模型确实产生了参数更新和非零 PPO 梯度，但在验证族上仍有 4 个 false acceptance（预测接受而真实收益非正），因此动作收益排序尚未达到无明显误接受的冻结标准。

## 固定10场景、100步真实评价

使用独立 eval-only 运行，候选生成、IG锚点、策略推理、精确计划解码、回退和全部运行时间均计入：

| 类别 | 数量 | IG平均J | C48-RP1平均J | 可行 | 截断 |
|---|---:|---:|---:|---:|---:|
| MB+PT coupled | 8 | 3.379625 | 0.217000 | 8/8 | 0 |
| MB+PT independent | 2 | 3.656500 | 0.206500 | 2/2 | 0 |
| 全部 MB+PT | 10 | 3.435000 | 0.214900 | 10/10 | 0 |

策略实际选择并执行6个计划，4个场景 PLAN mask=0，仅允许 KEEP_IG；无事后 J 筛选。结果保留 C47-RP2 的优化收益，但与 RP2 完全一致，不能解释为 PPO 独立超越 RP2。

## 自动化测试

直接调用测试通过：

- proposal observation 不含执行结果字段；
- 无 proposal 时 PLAN mask 为 0；
- 训练数据包含多个父族且同时有正/非正真实标签。

当前环境未安装 pytest，已使用等价 Python 直接调用执行；`py_compile` 通过。

## 冻结结论

本轮已修复标签泄漏和 PPO 更新公式错误，并完成真实训练和10场景开发评价；但父族留出仍有 4/14 false acceptance，且 C48-RP1 与 C47-RP2 结果完全相同。因此本轮**不标记 `READY_FOR_FORMAL_EXPERIMENT`**，不解封 MK09–MK10。剩余阻塞是计划收益在未见父族上的可区分性/误接受，而不是底层 C47-RP2 执行机制。

