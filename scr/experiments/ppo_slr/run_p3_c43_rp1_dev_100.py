"""C43-RP1 fixed ten MB+PT development evaluation (100 steps)."""
import json,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3];HERE=ROOT/'scr/experiments/ppo_slr';sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from run_p3_c41_relative_gate_evaluation import load_v2,run_one,normalize_labels
from p3_c42_rp2_selector import RelativeIGSelector
from run_p3_c42_mbpt_supervised_training import DEV_IDS
OUT=ROOT/'results/p3_c43_rp1_mbpt_expansion';MAX=100
def loadm(n):
 b,_=load_v2();ck=torch.load(OUT/'checkpoints'/f'{n}_best.pt',map_location='cpu',weights_only=False);m=RelativeIGSelector(b,epsilon=1e-6);m.load_state_dict(ck['selector_state_dict'],strict=True);m.eval();return m,RelativeIGSelector.state_dict_hash(m.state_dict())
def runm(sc,m,n,h):
 e=pipe.make_env(sc,max_steps=MAX);acts=[];t=time.perf_counter()
 while not e.done and e.step_count<MAX:
  o=build_greedy_residual_observation_from_env(e);d=m.select_action(e,o);f=int(d.flat_action_index);mv=e.get_candidate_actions()[f];acts.append({'step':e.step_count,'ig_action':int(o.greedy_flat_action_index),'executed_action':f,'is_ig':d.is_ig,'predicted_gain':d.predicted_gain,'action_type':str(mv.action_type),'target_machine':int(mv.target_machine)});e.step(f)
 fin=e.final_result();sm,et,cl=normalize_labels(sc);return {'model':n,'scenario_id':sc.scenario_id,'checkpoint_hash':h,'max_steps':MAX,'scenario_mode':sm,'event_type':et,'coupling_label':cl,'J':fin.get('final_J',fin.get('J')),'feasible':bool(fin.get('feasible')),'final_feasible_by_constraints':bool(fin.get('final_feasible_by_constraints')),'done':bool(e.done),'repair_complete':bool(fin.get('repair_complete')),'truncated':bool(fin.get('truncated')),'steps':e.step_count,'non_equivalent_residual_count':sum(not a['is_ig'] for a in acts),'runtime_seconds':time.perf_counter()-t,'actions':acts,'formal_test_accessed':False}
def main():
 models={n:loadm(n) for n in ('D0','D1','D2')};v2,vh=load_v2();scs=pipe.load_scenarios(pipe.DEV_MANIFEST);chosen=[s for sid in DEV_IDS for s in scs if s.scenario_id==sid];rows=[]
 for sc in chosen:
  for n,m,h in [('IG',v2,'ig'),('V2_original',v2,vh)]:
   r=run_one(sc,'IG' if n=='IG' else 'actor_only',m,h,MAX,1e-6,'G0',None);r.update({'model':n,'max_steps':MAX,'formal_test_accessed':False});rows.append(r)
  for n,(m,h) in models.items():rows.append(runm(sc,m,n,h))
 (OUT/'dev_rp1_100.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in rows),encoding='utf-8');out={}
 for n in ('IG','V2_original','D0','D1','D2'):
  rr=[x for x in rows if x['model']==n];out[n]={'count':len(rr),'mean_J':sum(float(x['J']) for x in rr)/len(rr),'feasible':sum(bool(x.get('final_feasible_by_constraints',x.get('feasible'))) for x in rr),'truncated':sum(bool(x.get('truncated')) for x in rr),'mean_runtime':sum(x['runtime_seconds'] for x in rr)/len(rr),'non_equivalent_residuals':sum(x.get('non_equivalent_residual_count',0) for x in rr)}
 (OUT/'dev_rp1_summary_100.json').write_text(json.dumps({'records':len(rows),'methods':out,'formal_test_accessed':False},indent=2),encoding='utf-8');print(json.dumps({'records':len(rows),'methods':out},ensure_ascii=False))
if __name__=='__main__':main()

