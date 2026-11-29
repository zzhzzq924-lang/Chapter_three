# P3-C49 正式冻结实验报告

已冻结 C48-RP1 checkpoint（SHA-256 `09e3a50426c848a0ad40cdefc517dd5e676ce903e375c835ce05899c56ad0152`），以100步、solver expansion=0、CP-SAT time limit=12 s、阈值0.5执行独立环境评价。运行入口为 `scr/experiments/ppo_slr/run_p3_c49_formal_comparison_100.py`，默认不训练。

本地冻结资产可提供 MK01–MK06 各10个、MK07–MK10各4个独立 MB+PT 父族，共76个物理有效场景；后四个算例没有足够独立复合父族，未复制或伪造100个。缺口写入manifest，因此本报告不宣称100事件完成。IG与C48-RP1均完成76/76条真实100步Episode，全部可行、0截断。

| 方法 | n | 平均J | 可行 | 截断 |
|---|---:|---:|---:|---:|
| IG | 76 | 2.402553 | 76 | 0 |
| C48-RP1事件级协同策略 | 76 | 0.516645 | 76 | 0 |
| RS | — | 未运行/接口缺失 | — | — |
| Masked DQN | — | 未运行/接口缺失 | — | — |

耦合分组：composite-coupled 60条，IG平均J=2.620000，C48-RP1平均J=0.630000；composite-independent 16条，IG平均J=1.600000，C48-RP1平均J=0.110000；两组均76/76可行、0截断。C48决策为 SOLVER_GUIDED_PLAN 42、KEEP_IG 16、FALLBACK_IG_INVALID_PLAN 18。

`scr/scheduler.py::repair_rsr` 仅处理机器故障窗口，不能表示PT源锁定/延长占用，不能冒充复合RS。`scr/experiments/learning_exploration/train_dqn_repair.py`虽含DQN训练实现，但没有与C48观测、复合事件和正式冻结registry匹配的checkpoint；因此RS和Masked DQN标记PENDING，不填历史数值或假结果。Masked PPO按工单暂缓。

结果文件：`results/p3_c49_formal_comparison_100/formal_results.jsonl`、`summary.json`、`P3_C49_FREEZE_MANIFEST.json`、`PAPER_TABLE_4_7_MBPT.csv`。历史成熟2.99资产未覆盖，正式结果未用于训练、阈值或模型选择；未写入FORMAL_EXPERIMENT_COMPLETED.json。

可复现：
```powershell
cd D:\河海研究生\大论文\第三章\代码\gr_hm_ppo_staged_workspace_20260717
python scr\experiments\ppo_slr\run_p3_c49_formal_comparison_100.py --methods IG --resume
python scr\experiments\ppo_slr\run_p3_c49_formal_comparison_100.py --methods C48 --resume
```

