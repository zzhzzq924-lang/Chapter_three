# C45-RP1 source map

| File | Change |
|---|---|
| `scr/experiments/ppo_slr/candidate_move_generator.py` | Added opt-in `operation_keys`; `apply_repair_move` resolves the requested ready operation. Default path unchanged. |
| `scr/experiments/ppo_slr/local_rescheduling_env.py` | Added `multi_operation_candidate_mode=False`; expanded ready-operation pool only when enabled. |
| `scr/experiments/ppo_slr/p3_c45_coupled_operation_graph.py` | RepairContext/schedule/precedence/machine graph and scope audit. |
| `scr/experiments/ppo_slr/p3_c45_joint_candidate_generator.py` | Transactional depth-2/3 regeneration after every prefix, no root combinations. |
| `scr/experiments/ppo_slr/p3_c45_joint_plan_executor.py` | Fingerprint, semantic mask resolution, isolated plan replay, strict completion. |
| `scr/experiments/ppo_slr/run_p3_c45_mbpt_joint_search.py` | C45-RP1 config/output and real IG continuation. |

Original IG path and mature MB/PT defaults retain `multi_operation_candidate_mode=False`.

