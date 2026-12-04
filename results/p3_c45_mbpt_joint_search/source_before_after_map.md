# C45 source map

Original path remains unchanged and is the IG baseline:

- `run_p3_c35_operator_candidate_reward_joint_fix.py:make_env`
- `local_rescheduling_env.py:get_candidate_actions/step/final_result`
- `greedy_residual_observation.py:build_greedy_residual_observation_from_env`
- `p3_c42_rp2_dataset.py:enumerate_legal_rows`

New opt-in path:

- `p3_c45_coupled_operation_graph.py:build_coupled_graph/build_adjustable_neighborhood`
- `p3_c45_joint_candidate_generator.py:enumerate_single_moves_complete/enumerate_joint_plans`
- `p3_c45_joint_plan_executor.py:resolve_semantic_move/execute_plan/rollout_plan_then_ig`
- `run_p3_c45_mbpt_joint_search.py:run_joint`

The new path only calls the existing `env.step` and semantic action mapping; it never edits schedule arrays directly and does not alter the original candidate generator or masks.

