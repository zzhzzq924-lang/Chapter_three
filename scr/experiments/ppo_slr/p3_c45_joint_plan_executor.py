"""C45 semantic plan executor; every primitive goes through env.step."""
from __future__ import annotations
import copy, hashlib, json
from greedy_residual_observation import build_greedy_residual_observation_from_env
def resolve_semantic_move(env,spec):
 for i,m in enumerate(env.get_candidate_actions()):
  if (str(m.action_type),str(m.operation_id),int(m.target_machine),int(m.insertion_start),int(m.insertion_end))==(spec['action_type'],spec['operation_id'],spec['target_machine'],spec['insertion_start'],spec['insertion_end']):return i
 return None
def state_fingerprint(env):
 try:
  from relative_ig_acceptance_gate import RelativeIGAcceptanceGate
  return RelativeIGAcceptanceGate._state_fingerprint(env)
 except Exception:
  c=getattr(env,'context',None); return hashlib.sha256(json.dumps({'step':getattr(env,'step_count',-1),'remaining':list(getattr(c,'remaining_keys',[])) if c else []},sort_keys=True,default=str).encode()).hexdigest()
def execute_plan(env,plan):
 actions=[]; start_step=int(getattr(env,'step_count',0)); root=plan.get('root_state_fingerprint')
 if root and state_fingerprint(env)!=root:return {'ok':False,'actions':[],'reason':'root_fingerprint_mismatch'}
 expected=int(plan.get('expected_primitive_steps',len(plan.get('actions',[]))))
 for spec in plan['actions']:
  flat=resolve_semantic_move(env,spec)
  if flat is None or env.done or not env.get_action_mask()[int(flat)]:return {'ok':False,'actions':actions,'reason':'semantic_move_unavailable'}
  _,_,done,info=env.step(int(flat)); actions.append({'flat':int(flat),'spec':spec,'step':int(env.step_count-1),'done':bool(done),'state_fingerprint':state_fingerprint(env)})
  if done and len(actions)<expected:return {'ok':False,'actions':actions,'reason':'plan_terminated_early'}
 return {'ok':len(actions)==expected,'actions':actions,'reason':'executed' if len(actions)==expected else 'plan_length_mismatch','start_step':start_step,'end_step':int(env.step_count)}
def rollout_plan_then_ig(env,plan,max_steps=100):
 branch=copy.deepcopy(env);ex=execute_plan(branch,plan)
 if not ex['ok']:return {'explicit_valid':False,'truncated':False,'error':ex['reason'],'actions':ex['actions']}
 # The continuation anchor is the original IG path, not the expanded
 # multi-operation candidate pool.  Preserve context and rebuild masks in
 # place; do not reset the episode.
 if getattr(branch,'multi_operation_candidate_mode',False):
  branch.multi_operation_candidate_mode=False
  branch._refresh_candidates(); branch._build_twin_state()
 while not branch.done and branch.step_count<max_steps:
  o=build_greedy_residual_observation_from_env(branch);branch.step(int(o.greedy_flat_action_index))
 f=branch.final_result(); remaining=int(getattr(branch.context,'remaining_keys',[]) and sum(k not in branch.context.completed_keys for k in branch.context.remaining_keys) or 0)
 feasible=bool(f.get('final_feasible_by_constraints',f.get('feasible')))
 explicit=bool(branch.done and not f.get('truncated') and f.get('repair_complete') and remaining==0 and feasible)
 return {'explicit_valid':explicit,'truncated':bool(f.get('truncated')),'repair_complete':bool(f.get('repair_complete')),'done':bool(branch.done),'remaining':remaining,'J':f.get('final_J',f.get('J')),'steps':branch.step_count,'finalization_mode':f.get('finalization_mode'),'actions':ex['actions']}

