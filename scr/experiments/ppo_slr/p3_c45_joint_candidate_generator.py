"""C45 semantic single and bounded joint candidate generator."""
from __future__ import annotations
import hashlib,itertools,copy
from p3_c42_rp2_dataset import enumerate_legal_rows
def _spec(env,row):
 m=env.get_candidate_actions()[int(row['flat'])]
 return {'action_type':str(m.action_type),'operation_id':str(m.operation_id),'target_machine':int(m.target_machine),'insertion_start':int(m.insertion_start),'insertion_end':int(m.insertion_end),'flat_hint':int(row['flat']),'operator':int(row.get('operator',-1)),'candidate':int(row.get('candidate',-1))}
def enumerate_single_moves_complete(env,graph,config=None):
 config=config or {}; include_equivalent=bool(config.get('include_equivalent',False))
 o=config.get('observation') if config else None
 if o is None:
  from greedy_residual_observation import build_greedy_residual_observation_from_env;o=build_greedy_residual_observation_from_env(env)
 rows=enumerate_legal_rows(env,o,check_equivalence=bool(config.get('check_equivalence',False)));out=[]
 for r in rows:
  if r.get('equivalent_to_ig') and not include_equivalent:continue
  out.append({**r,'spec':_spec(env,r),'source':'complete_legal_single'})
 return out
def enumerate_joint_plans(env,graph,config=None):
 config=config or {}; max_first=int(config.get('max_first_moves',6)); max_plans=int(config.get('max_plans',60)); depth=int(config.get('depth',3)); proto=str(config.get('protocol_hash','C45-RP1-v1'))
 singles=enumerate_single_moves_complete(env,graph,{**config,'include_equivalent':True});
 # Guarantee one legal representative per ready operation before filling the
 # global beam, so top_k cannot silently erase an otherwise admissible scope.
 selected=[]; seen_ops=set()
 for r in singles:
  op=r['spec']['operation_id']
  if op not in seen_ops: selected.append(r); seen_ops.add(op)
 for r in singles:
  if len(selected)>=max_first: break
  if r not in selected: selected.append(r)
 plans=[]; seen=set()
 def add_plan(actions, op_type, links):
  if len(actions)<1:return
  unique_ops={x['operation_id'] for x in actions};
  if len(actions)>1 and len(unique_ops)<2:return
  raw=list(actions); pid=hashlib.sha256((str(graph.get('root_fingerprint'))+repr(raw)+op_type+proto).encode()).hexdigest()[:20]
  if pid in seen:return
  seen.add(pid); plans.append({'plan_id':pid,'root_state_fingerprint':graph.get('root_fingerprint'),'operator_type':op_type,'actions':raw,'expected_primitive_steps':len(raw),'distinct_operation_count':len(unique_ops),'graph_links':links,'protocol_hash':proto})
 for r in selected: add_plan([r['spec']], 'JOINT_SINGLE', [])
 # Expand from the actual post-action environment.  This is deliberately
 # transactional: failed branches are discarded and never touch the root.
 frontier=[]
 from p3_c45_joint_plan_executor import resolve_semantic_move
 for r in selected:
  b=copy.deepcopy(env); f=resolve_semantic_move(b,r['spec'])
  if f is not None and not b.done:
   b.step(int(f)); frontier=[*frontier,([r['spec']],b,[])]
 for d in range(1, max(1,depth)):
  nxt=[]
  for actions,branch,links in frontier:
   try:
    from p3_c45_coupled_operation_graph import build_coupled_graph
    g2=build_coupled_graph(branch); o2=config.get('observation') if d==0 else None
    rows=enumerate_single_moves_complete(branch,g2,{'protocol_hash':proto,'observation':o2,'include_equivalent':True} if o2 is not None else {'protocol_hash':proto,'include_equivalent':True})
   except Exception:
    continue
   for r2 in rows[:max_first]:
    if r2['spec']['operation_id'] in {x['operation_id'] for x in actions}: continue
    b2=copy.deepcopy(branch); f2=resolve_semantic_move(b2,r2['spec'])
    if f2 is None or b2.done: continue
    b2.step(int(f2)); new_actions=actions+[r2['spec']]; new_links=links+[[actions[-1]['operation_id'],r2['spec']['operation_id']]]
    connected = False
    aop=actions[-1]['operation_id']; bop=r2['spec']['operation_id']
    connected = bop in set(g2.get('edges',{}).get(aop,[])) or aop in set(g2.get('edges',{}).get(bop,[])) or aop.split('-')[0] == bop.split('-')[0]
    if not connected: continue
    if actions[-1]['operation_id'].split('-')[0] == bop.split('-')[0]: typ='JOINT_PROPAGATION_CHAIN'
    elif r2['spec']['target_machine']!=actions[-1]['target_machine']: typ='JOINT_REASSIGN_CHAIN'
    else: typ='JOINT_REINSERT_CHAIN'
    if len(new_actions)>=2: add_plan(new_actions,typ,new_links)
    if len(new_actions)<depth: nxt.append((new_actions,b2,new_links))
    if len(plans)>=max_plans: break
   if len(plans)>=max_plans: break
  frontier=nxt
  if not frontier or len(plans)>=max_plans: break
 # Keep at least one genuinely multi-operation plan when causal replay found
 # one; singles-first ordering must not hide the new operator.
 multi=[p for p in plans if int(p.get('expected_primitive_steps',1))>=2]
 single=[p for p in plans if int(p.get('expected_primitive_steps',1))==1]
 return (multi[:max_plans] + single[:max(0,max_plans-len(multi[:max_plans]))])[:max_plans]

