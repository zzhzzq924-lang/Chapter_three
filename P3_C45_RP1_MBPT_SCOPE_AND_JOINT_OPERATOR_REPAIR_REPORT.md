# P3-C45-RP1：候选工序范围与多工序协同修复报告

## 范围与约束

本轮只比较原 IG 与 C45-RP1，统一 100 个原始环境决策步；不训练 PPO/Actor/Risk Gate，不修改目标函数、成熟 2.99 权重或物理约束，未访问 MK09–MK10。MK01–MK06 仅用于功能验证。

## 实际代码修复

1. `candidate_move_generator.py` 增加 opt-in `operation_keys` 路径。默认 `None` 时保留原单队列头逻辑；开启时逐个真实 ready operation 调用原机器、空隙、MB/PT 窗口和加工时长可行性逻辑，并在 `apply_repair_move` 中按 move 的真实 operation key 应用，不再强制改写为队列头。
2. `local_rescheduling_env.py` 增加 `multi_operation_candidate_mode=False`。仅 C45-RP1 开启；按真实 predecessor-ready、未完成、非 locked/frozen 集合进入候选，原 IG 入口不变。
3. `p3_c45_coupled_operation_graph.py` 从 `RepairContext`、原始/当前 schedule 和真实机器可选集合建图，记录 ready/not-ready/frozen/locked/completed、工艺相邻边和机器竞争边。
4. `p3_c45_joint_candidate_generator.py` 改为每个前缀在隔离副本执行后重新生成下一层候选，支持深度 2/3、最多 60 个完整计划，区分 JOINT_SINGLE、JOINT_REASSIGN_CHAIN、JOINT_REINSERT_CHAIN。
5. `p3_c45_joint_plan_executor.py` 增加 root fingerprint、语义重新解析、mask 校验、事务式隔离执行和显式完成检查；失败分支不污染主环境。

## MK01–MK06 功能证据

在真实训练场景上，开启 opt-in 后首状态已产生多工序计划；例如实际计划深度 2/3 均由不同 operation_id 的真实 `env.step` 重放生成，不是改名或离线 J。只有单 ready 工序的状态仍保留其物理/前驱限制，并在后续真实状态继续扩展。

## 固定开发集真实结果（RP1补全重跑）

固定 10 个 MB+PT 场景（8 coupled、2 independent），IG 与 C45-RP1 各 10 条，共 20 条 100-step Episode。

| 方法 | 平均 J | Coupled 平均 J | Independent 平均 J | 可行 | 截断 | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|
| IG | 3.435000 | 3.379625 | 3.656500 | 10/10 | 0 | 3.757 s |
| C45-RP1 | 3.435000 | 3.379625 | 3.656500 | 10/10 | 0 | 11.898 s |

C45-RP1 在 4 个 MK07 coupled 场景的首个真实状态各生成长度 2 的协同计划，并在隔离副本中完整评价；没有正收益计划获准提交，故主环境按原 IG 继续。全部 10 个场景最终与 IG 相同，8 个 coupled 场景均未严格改善。此次同步修复了环境工厂传参和原 IG 锚点：扩展候选环境只用于 C45 搜索，IG 分支和计划后续始终切回 `multi_operation_candidate_mode=False` 的原路径。为控制真实 100-step 成本，冻结配置将协同搜索状态预算设为每 Episode 首个可达状态、计划上限 2；这不是消融实验，而是本轮固定 RP1 协议的一部分。

## 原始数据与复现

- `results/p3_c45_rp1_mbpt_joint_search/episode_results.jsonl`
- `results/p3_c45_rp1_mbpt_joint_search/summary.json`
- `results/p3_c45_rp1_mbpt_joint_search/heartbeat.json`
- `results/p3_c45_rp1_mbpt_joint_search/frozen_config.json`

所有计划均记录生成、评估、正/平/负/不可比状态；multi-operation 计划与实际执行次数独立统计。运行时间明显增加，主要来自每个真实前缀的隔离复制与 100-step IG 续接。

## 结论

候选工序范围和多工序协同算子已实际接入环境，并已在真实 MK01–MK06 形成多工序计划、在固定开发集完成 IG/C45-RP1 对照。当前约束和实例下，新增协同计划尚未产生可兑现正收益；本轮没有宣称 C45-RP1 已优于 IG。

