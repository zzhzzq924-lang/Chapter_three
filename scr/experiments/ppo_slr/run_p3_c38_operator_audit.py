"""Read-only audit of legal ALT/LOCAL competition and V1 operator probabilities."""
import json,sys,time,os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
OUT=ROOT/'results/p3_c38_operator_collapse'; OUT.mkdir(parents=True,exist_ok=True); CK=Path(os.environ.get('P3_C38_AUDIT_CHECKPOINT_ROOT',str(ROOT/'results/p3_c36_effective_alt_training'))); SUFFIX=os.environ.get('P3_C38_AUDIT_SUFFIX','update_10'); LABELS=('A_legacy','B_rank_legacy','C_rank_relative_ig')
def one(p,s,label):
 e=pipe.make_env(s,max_steps=80); rows=[]; start=time.perf_counter()
 while not e.done and e.step_count<80:
  obs=build_greedy_residual_observation_from_env(e); candidates=e.get_candidate_actions(); mask=e.get_action_mask(); counts={'ALT_MACHINE_INSERT':0,'LOCAL_REINSERT':0,'KEEP_RIGHT_SHIFT':0}
  for i,m in enumerate(candidates):
   if i<len(mask) and mask[i] and m.action_type in counts: counts[m.action_type]+=1
  d=p.forward_observation(obs,deterministic=True,forced_gate_id=INTERVENE if any(obs.residual_flat_action_mask) else None)
  names=list(obs.operator_names); raw_probs=list(getattr(d,'operator_probs',[]) or []); probs={str(n):float(raw_probs[i]) for i,n in enumerate(names) if i<len(raw_probs)}; alt=probs.get('ALT_MACHINE_INSERT',0.0); local=probs.get('LOCAL_REINSERT',0.0)
  selected='ALT_MACHINE_INSERT' if d.selected_operator_name=='ALT_MACHINE_INSERT' else d.selected_operator_name
  status='ALT_UNAVAILABLE' if counts['ALT_MACHINE_INSERT']==0 else ('ALT_AVAILABLE_LOCAL_PREFERRED' if local>=alt else 'ACTION_MAPPING_INCONSISTENT' if selected!='ALT_MACHINE_INSERT' else 'ALT_SELECTED')
  flat=int(d.flat_action_index); move=candidates[flat] if flat<len(candidates) else None
  rows.append({'scenario_id':s.scenario_id,'step':e.step_count,'legal_alt_count':counts['ALT_MACHINE_INSERT'],'legal_local_count':counts['LOCAL_REINSERT'],'legal_keep_count':counts['KEEP_RIGHT_SHIFT'],'operator_probabilities':probs,'alt_local_probability_diff':alt-local,'selected_operator':selected,'selected_target_machine':getattr(move,'target_machine',None),'ig_flat_index':int(obs.greedy_flat_action_index),'selected_flat_index':flat,'status':status})
  e.step(flat)
 return rows,{'scenario_id':s.scenario_id,'J':e.final_result().get('final_J',e.final_result().get('J')),'steps':e.step_count,'runtime_seconds':time.perf_counter()-start}
def main():
 scenarios=pipe.load_scenarios(pipe.DEV_MANIFEST); all_rows=[]; finals=[]
 for label in LABELS:
  p=pipe.make_policy(seed=735); payload=torch.load(CK/f'{label}_{SUFFIX}.pt',map_location='cpu',weights_only=False); p.load_state_dict(payload['policy_state_dict'],strict=True)
  for s in scenarios:
   r,f=one(p,s,label); all_rows.extend([dict(x,model=label) for x in r]); finals.append(dict(f,model=label))
 (OUT/'operator_audit_steps.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in all_rows)+'\n',encoding='utf-8')
 summary=[]
 for label in LABELS:
  r=[x for x in all_rows if x['model']==label]; summary.append({'model':label,'decision_steps':len(r),'alt_available_states':sum(x['legal_alt_count']>0 for x in r),'alt_available_local_selected':sum(x['legal_alt_count']>0 and x['selected_operator']=='LOCAL_REINSERT' for x in r),'alt_selected':sum(x['selected_operator']=='ALT_MACHINE_INSERT' for x in r),'mean_alt_local_probability_diff':sum(x['alt_local_probability_diff'] for x in r)/len(r),'mapping_inconsistent':sum(x['status']=='ACTION_MAPPING_INCONSISTENT' for x in r),'legal_count_average':{k:sum(x['legal_'+k+'_count'] for x in r)/len(r) for k in ['alt','local','keep']}})
 (OUT/'operator_audit_summary.json').write_text(json.dumps({'models':summary,'finals':finals,'formal_test_accessed':False},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__': main()

