"""C41 full 26-scenario evaluation with durable JSONL resume and profiling."""
import argparse,json,sys,time,traceback,hashlib,os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_hierarchical_policy_network_v2 import GreedyResidualHierarchicalPolicyNetworkV2
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
OUT=ROOT/'results/p3_c41_effective_learning'; OUT.mkdir(parents=True,exist_ok=True)
def model_hash(p):
 h=hashlib.sha256()
 for k,v in sorted(p.state_dict().items()): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def load_model(label):
 if label=='IG': return None,'ig'
 if label=='V1_corrected':
  p=pipe.make_policy(735); p.load_state_dict(torch.load(OUT/'B_V1_corrected.pt',map_location='cpu',weights_only=False)['policy_state_dict']); return p,model_hash(p)
 tr=pipe.load_scenarios(pipe.TRAIN_MANIFEST); e=pipe.make_env(tr[0]); o=build_greedy_residual_observation_from_env(e)
 p=GreedyResidualHierarchicalPolicyNetworkV2(len(o.global_features),len(o.operator_features[0]),len(o.candidate_feature_names),len(o.gate_features),hidden_dim=64,seed=735,gate_accept_prior=.65)
 p.load_state_dict(torch.load(OUT/'D_V2_corrected.pt',map_location='cpu',weights_only=False)['policy_state_dict']); return p,model_hash(p)
def run_one(sc,label,p,ph,max_steps):
 e=pipe.make_env(sc,max_steps=max_steps); t0=time.perf_counter(); actions=[]; step_times=[]; candidate_times=[]; errors=[]
 while not e.done and e.step_count<max_steps:
  st=time.perf_counter(); o=build_greedy_residual_observation_from_env(e); candidate_times.append(time.perf_counter()-st)
  if label=='IG': idx=int(o.greedy_flat_action_index); decision=None
  else:
   d=p.forward_observation(o,deterministic=True,forced_gate_id=INTERVENE if any(o.residual_flat_action_mask) else None); idx=int(d.flat_action_index); decision={'operator':d.selected_operator_name,'candidate':d.candidate_id,'flat':idx,'ig':int(o.greedy_flat_action_index)}
  actions.append({'step':e.step_count,'flat':idx,'ig':int(o.greedy_flat_action_index),'decision':decision}); step_times.append(time.perf_counter()-st)
  try: e.step(idx)
  except Exception: errors.append(traceback.format_exc()); break
 final=e.final_result(); row=sc.metadata.get('row',{})
 # Normalize labels from the scenario suffix; the legacy manifest row may carry
 # composite defaults even for the MB-only/PT-only counterfactual siblings.
 sid=sc.scenario_id
 if sid.endswith('_MB_only'):
  scenario_mode, event_type, coupling_label = 'MB-only', 'MB', 'single-mb'
 elif sid.endswith('_PT_only'):
  scenario_mode, event_type, coupling_label = 'PT-only', 'PT', 'single-pt'
 else:
  scenario_mode = row.get('scenario_mode','MB+PT')
  event_type = 'MB+PT'
  coupling_label = row.get('coupling_label','composite-coupled')
 return {'model':label,'checkpoint_hash':ph,'scenario_id':sc.scenario_id,'event_type':event_type,'coupling_label':coupling_label,'scenario_mode':scenario_mode,'max_steps':max_steps,'J':final.get('final_J',final.get('J')),'feasible':bool(final.get('feasible')),'done':bool(e.done),'truncated':bool(final.get('truncated')),'repair_complete':bool(final.get('repair_complete')),'stop_reason':final.get('stop_reason'),'steps':e.step_count,'remaining_decision_ops':final.get('remaining_ops'),'remaining_completion_ops':final.get('remaining_completion_ops'),'finalization_mode':final.get('finalization_mode'),'truncated_but_repair_complete':bool(final.get('truncated_but_repair_complete')),'final_feasible_by_constraints':bool(final.get('final_feasible_by_constraints')),'makespan_increase':final.get('makespan_increase'),'completion_delay_sum':final.get('completion_delay_sum'),'start_shift_sum':final.get('start_shift_sum'),'machine_change_count':final.get('machine_change_count'),'changed_ops_count':final.get('changed_ops_count'),'runtime_seconds':time.perf_counter()-t0,'max_step_seconds':max(step_times or [0]),'candidate_generation_seconds':sum(candidate_times),'alt_selected_steps':sum(1 for x in actions if x['decision'] and x['decision']['operator']=='ALT_MACHINE_INSERT'),'local_selected_steps':sum(1 for x in actions if x['decision'] and x['decision']['operator']=='LOCAL_REINSERT'),'actions':actions,'errors':errors}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--models',default='IG,V1_corrected,V2_corrected'); ap.add_argument('--limit',type=int,default=None); ap.add_argument('--max-steps',type=int,default=80); args=ap.parse_args()
 scenarios=pipe.load_scenarios(pipe.DEV_MANIFEST); scenarios=scenarios if args.limit is None else scenarios[:args.limit]
 out=OUT/(f'dev_evaluation_max{args.max_steps}.jsonl' if args.max_steps != 80 else 'dev_evaluation_forced_intervene_v2.jsonl'); existing={}
 if out.exists():
  for line in out.read_text(encoding='utf-8').splitlines():
   try:
    r=json.loads(line); existing[(r['model'],r['scenario_id'],r.get('checkpoint_hash'))]=r
   except Exception: pass
 for label in [x.strip() for x in args.models.split(',') if x.strip()]:
  p,ph=load_model(label)
  for i,sc in enumerate(scenarios,1):
   key=(label,sc.scenario_id,ph,args.max_steps)
   if key in existing: continue
   start=time.time()
   try: row=run_one(sc,label,p,ph,args.max_steps)
   except Exception: row={'model':label,'checkpoint_hash':ph,'scenario_id':sc.scenario_id,'error':traceback.format_exc(),'runtime_seconds':time.time()-start}
   with out.open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())
   (OUT/'dev_evaluation.heartbeat').write_text(json.dumps({'model':label,'scenario_index':i,'scenario_count':len(scenarios),'last_scenario':sc.scenario_id,'elapsed_seconds':time.time()-start},ensure_ascii=False),encoding='utf-8')
 print(json.dumps({'formal_test_accessed':False,'requested_models':args.models,'scenario_count':len(scenarios),'records':sum(1 for _ in out.open(encoding='utf-8'))},ensure_ascii=False))
if __name__=='__main__': main()

