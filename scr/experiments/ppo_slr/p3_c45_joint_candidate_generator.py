"""C45 semantic single and bounded joint candidate generator."""
from __future__ import annotations
import hashlib,itertools
from p3_c42_rp2_dataset import enumerate_legal_rows
def _spec(env,row):
 m=env.get_candidate_actions()[int(row['flat'])]
 return {'action_type':str(m.action_type),'operation_id':str(m.operation_id),'target_machine':int(m.target_machine),'insertion_start':int(m.insertion_start),'insertion_end':int(m.insertion_end),'flat_hint':int(row['flat']),'operator':int(row.get('operator',-1)),'candidate':int(row.get('candidate',-1))}
def enumerate_single_moves_complete(env,graph,config=None):
 o=config.get('observation') if config else None
 if o is None:
  from greedy_residual_observation import build_greedy_residual_observation_from_env;o=build_greedy_residual_observation_from_env(env)
 rows=enumerate_legal_rows(env,o,check_equivalence=True);out=[]
 for r in rows:
  if r.get('equivalent_to_ig'):continue
  out.append({**r,'spec':_spec(env,r),'source':'complete_legal_single'})
 return out
def enumerate_joint_plans(env,graph,config=None):
 config=config or {}; singles=enumerate_single_moves_complete(env,graph,config);max_first=int(config.get('max_first_moves',6));max_plans=int(config.get('max_plans',20));selected=singles[:max_first];plans=[];seen=set();proto=str(config.get('protocol_hash','C45-v1'))
 for r in selected:
  raw=[r['spec']];pid=hashlib.sha256((str(graph.get('root_fingerprint'))+repr(raw)+proto).encode()).hexdigest()[:20];plans.append({'plan_id':pid,'root_state_fingerprint':graph.get('root_fingerprint'),'operator_type':'JOINT_SINGLE','actions':raw,'expected_primitive_steps':1,'graph_links':[],'protocol_hash':proto,'source_row':r})
 for a,b in itertools.combinations(selected,2):
  if str(a['spec']['operation_id'])==str(b['spec']['operation_id']):continue
  raw=[a['spec'],b['spec']];pid=hashlib.sha256((str(graph.get('root_fingerprint'))+repr(raw)+proto).encode()).hexdigest()[:20];
  if pid in seen:continue
  seen.add(pid);plans.append({'plan_id':pid,'root_state_fingerprint':graph.get('root_fingerprint'),'operator_type':'JOINT_REASSIGN_CHAIN','actions':raw,'expected_primitive_steps':2,'graph_links':[[a['spec']['operation_id'],b['spec']['operation_id']]],'protocol_hash':proto,'source_rows':[a,b]})
  if len(plans)>=max_plans:break
 return plans

