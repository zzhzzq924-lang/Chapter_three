"""C45 only formal comparison: original IG versus integrated joint-plan search."""
from __future__ import annotations
import copy,hashlib,json,sys,time
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];HERE=ROOT/'scr/experiments/ppo_slr';sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from relative_ig_acceptance_gate import RelativeIGAcceptanceGate
from run_p3_c42_mbpt_supervised_training import DEV_IDS
from p3_c45_coupled_operation_graph import build_coupled_graph,build_adjustable_neighborhood
from p3_c45_joint_candidate_generator import enumerate_joint_plans
from p3_c45_joint_plan_executor import rollout_plan_then_ig,execute_plan
OUT=ROOT/'results/p3_c45_rp1_mbpt_joint_search';MAX=100;PROTO='C45-RP1|joint-plan-search|100|IG-continuation-v7';CONFIG={'max_first_moves':3,'max_plans':2,'max_ops':6,'depth':3,'planning_states_per_episode':1,'check_equivalence':False,'feature_flag':'C45_RP1_JOINT_MBPT'}
def writejl(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf8') as f:
  for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n');f.flush()
def writej(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def run_ig(sc):
 e=pipe.make_env(sc,max_steps=MAX);acts=[];t=time.perf_counter()
 while not e.done and e.step_count<MAX:
  o=build_greedy_residual_observation_from_env(e);f=int(o.greedy_flat_action_index);m=e.get_candidate_actions()[f];acts.append({'step':e.step_count,'flat':f,'action_type':str(m.action_type),'operation_id':str(m.operation_id),'target_machine':int(m.target_machine)});e.step(f)
 fin=e.final_result();return {'model':'IG','scenario_id':sc.scenario_id,'J':fin.get('final_J',fin.get('J')),'feasible':bool(fin.get('final_feasible_by_constraints',fin.get('feasible'))),'truncated':bool(fin.get('truncated')),'done':bool(e.done),'repair_complete':bool(fin.get('repair_complete')),'steps':e.step_count,'runtime_seconds':time.perf_counter()-t,'actions':acts,'formal_test_accessed':False}
def run_joint(sc):
 e=pipe.make_env(sc,max_steps=MAX,multi_operation_candidate_mode=True);all_logs=[];acts=[];stats=Counter();t=time.perf_counter()
 while not e.done and e.step_count<MAX:
  # Fixed RP1 online budget: exhaustive joint planning is performed at the
  # first causal state; subsequent states use the original IG continuation.
  # This keeps the 100-step comparison reproducible and bounds deepcopy cost.
  if e.step_count > 0:
   oo=build_greedy_residual_observation_from_env(e); ff=int(oo.greedy_flat_action_index); e.step(ff); stats['ig_fallback']+=1; continue
  o=build_greedy_residual_observation_from_env(e);ig=int(o.greedy_flat_action_index);g=build_coupled_graph(e);g['root_fingerprint']=RelativeIGAcceptanceGate._state_fingerprint(e);neigh=build_adjustable_neighborhood(e,g,CONFIG['max_ops']);plans=enumerate_joint_plans(e,g,{**CONFIG,'observation':o,'protocol_hash':PROTO});stats['plans_generated']+=len(plans);best=None;ig_branch=copy.deepcopy(e)
  if getattr(ig_branch,'multi_operation_candidate_mode',False):
   ig_branch.multi_operation_candidate_mode=False; ig_branch._refresh_candidates(); ig_branch._build_twin_state()
  while not ig_branch.done and ig_branch.step_count<MAX:
   oo=build_greedy_residual_observation_from_env(ig_branch);ig_branch.step(int(oo.greedy_flat_action_index))
  ib=ig_branch.final_result();best_delta=0.0
  plan_records=[]
  for p in plans:
   rb=rollout_plan_then_ig(e,p,MAX);stats['plans_evaluated']+=1
   rec={'plan_id':p['plan_id'],'length':p.get('expected_primitive_steps',1),'operator_type':p.get('operator_type'),'graph_links':p.get('graph_links',[]),'J':rb.get('J'),'ig_J':ib.get('final_J',ib.get('J')),'explicit_valid':rb.get('explicit_valid',False),'truncated':rb.get('truncated',False),'reason':'comparable' if rb.get('explicit_valid') else 'not_comparable','executed':False}
   if not rb.get('explicit_valid') or rb.get('truncated') or rb.get('J') is None or ib.get('final_J',ib.get('J')) is None:
    plan_records.append(rec); continue
   d=float(ib.get('final_J',ib.get('J')))-float(rb['J']);stats['plans_comparable']+=1; rec['delta_J']=d; rec['label']='positive' if d>1e-6 else ('negative' if d < -1e-6 else 'equal'); stats['positive_candidates']+=int(d>1e-6); stats['negative_candidates']+=int(d < -1e-6); stats['equal_candidates']+=int(abs(d)<=1e-6)
   plan_records.append(rec)
   if d>best_delta+1e-6:best_delta=d;best=(p,rb)
  if best is not None:
   p,rb=best
   preflight=execute_plan(copy.deepcopy(e),p)
   ex=execute_plan(e,p) if preflight.get('ok') else {'ok':False,'reason':'main_replay_preflight_failed'}
   if preflight.get('ok') and ex.get('ok'):
    stats['plans_executed']+=1;stats['positive_plans']+=1
    for rec in plan_records:
     if rec['plan_id']==p['plan_id']: rec['executed']=True
    acts.extend([{'step':e.step_count,'plan_id':p['plan_id'],'plan_operator':p['operator_type'],'primitive':x} for x in ex['actions']]);all_logs.append({'step':e.step_count,'decision':'JOINT_PLAN','plan_id':p['plan_id'],'delta_J':best_delta,'plan_result':rb,'actions':ex['actions'],'neighbor_count':len(neigh),'scope_audit':g.get('scope_audit',{}),'plan_records':plan_records});continue
  m=e.get_candidate_actions()[ig];e.step(ig);stats['ig_fallback']+=1;acts.append({'step':e.step_count-1,'plan_id':None,'executed_flat':ig,'action_type':str(m.action_type),'operation_id':str(m.operation_id),'target_machine':int(m.target_machine)});all_logs.append({'step':e.step_count-1,'decision':'IG','neighbor_count':len(neigh),'scope_audit':g.get('scope_audit',{}),'plans_generated':len(plans),'plan_lengths':Counter(int(p.get('expected_primitive_steps',1)) for p in plans),'plan_records':plan_records})
 fin=e.final_result();return {'model':'C45_RP1','scenario_id':sc.scenario_id,'J':fin.get('final_J',fin.get('J')),'feasible':bool(fin.get('final_feasible_by_constraints',fin.get('feasible'))),'truncated':bool(fin.get('truncated')),'done':bool(e.done),'repair_complete':bool(fin.get('repair_complete')),'steps':e.step_count,'runtime_seconds':time.perf_counter()-t,'actions':acts,'decision_logs':all_logs,'stats':dict(stats),'formal_test_accessed':False}
def main():
 OUT.mkdir(parents=True,exist_ok=True);scs=pipe.load_scenarios(pipe.DEV_MANIFEST);chosen=[s for sid in DEV_IDS for s in scs if s.scenario_id==sid];assert len(chosen)==10
 rows=[]
 for sc in chosen:
  rows.append(run_ig(sc));rows.append(run_joint(sc));writej(OUT/'heartbeat.json',{'scenario_id':sc.scenario_id,'records':len(rows)})
 writejl(OUT/'episode_results.jsonl',rows);ig={r['scenario_id']:r for r in rows if r['model']=='IG'};summ={}
 for n in ('IG','C45_RP1'):
  rr=[r for r in rows if r['model']==n];summ[n]={'count':len(rr),'mean_J':sum(float(r['J']) for r in rr)/len(rr),'feasible':sum(r['feasible'] for r in rr),'truncated':sum(r['truncated'] for r in rr),'mean_runtime':sum(r['runtime_seconds'] for r in rr)/len(rr),'coupled_mean_J':sum(float(r['J']) for r in rr if next(s for s in chosen if s.scenario_id==r['scenario_id']).metadata.get('row',{}).get('coupling_label')=='composite-coupled')/8,'independent_mean_J':sum(float(r['J']) for r in rr if next(s for s in chosen if s.scenario_id==r['scenario_id']).metadata.get('row',{}).get('coupling_label')=='composite-independent')/2}
 writej(OUT/'summary.json',{'records':len(rows),'methods':summ,'config':CONFIG,'protocol_hash':PROTO,'formal_test_accessed':False});print(json.dumps({'records':len(rows),'methods':summ},ensure_ascii=False))
if __name__=='__main__':main()

