"""C45 semantic plan executor; every primitive goes through env.step."""
from __future__ import annotations
import copy
from greedy_residual_observation import build_greedy_residual_observation_from_env
def resolve_semantic_move(env,spec):
 for i,m in enumerate(env.get_candidate_actions()):
  if (str(m.action_type),str(m.operation_id),int(m.target_machine),int(m.insertion_start),int(m.insertion_end))==(spec['action_type'],spec['operation_id'],spec['target_machine'],spec['insertion_start'],spec['insertion_end']):return i
 return None
def execute_plan(env,plan):
 actions=[]
 for spec in plan['actions']:
  flat=resolve_semantic_move(env,spec)
  if flat is None or env.done:return {'ok':False,'actions':actions,'reason':'semantic_move_unavailable'}
  env.step(int(flat));actions.append({'flat':int(flat),'spec':spec})
 return {'ok':True,'actions':actions,'reason':'executed'}
def rollout_plan_then_ig(env,plan,max_steps=100):
 branch=copy.deepcopy(env);ex=execute_plan(branch,plan)
 if not ex['ok']:return {'explicit_valid':False,'truncated':False,'error':ex['reason'],'actions':ex['actions']}
 while not branch.done and branch.step_count<max_steps:
  o=build_greedy_residual_observation_from_env(branch);branch.step(int(o.greedy_flat_action_index))
 f=branch.final_result();return {'explicit_valid':bool(f.get('final_feasible_by_constraints',f.get('feasible'))),'truncated':bool(f.get('truncated')),'repair_complete':bool(f.get('repair_complete')),'done':bool(branch.done),'J':f.get('final_J',f.get('J')),'steps':branch.step_count,'finalization_mode':f.get('finalization_mode'),'actions':ex['actions']}

