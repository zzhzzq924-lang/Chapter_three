"""P3-C32: evaluate candidate-J selection in the real environment."""
from __future__ import annotations
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from run_p3_c11_v1_preservation import env,scenario
from run_p3_c27_long_term_return import rows,load_model,evaluate,CONFIG,TRAIN,DEV
from run_p3_c14_mature_restoration import run_episode
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_candidate_oracle import evaluate_candidate
OUT=ROOT/'results/p3_c32_candidate_value_policy'; CAP=80
def pay(c):
 d=getattr(c,'__dict__',{}); return {'action_type':d.get('action_type'),'operation_id':d.get('operation_id'),'target_machine':d.get('target_machine'),'start':d.get('insertion_start'),'end':d.get('insertion_end')}
def choose_indices(cands,limit=8):
 groups={}
 for i,c in enumerate(cands): groups.setdefault(str(getattr(c,'action_type','')),[]).append(i)
 out=[]
 for typ in ('ALT_MACHINE_INSERT','LOCAL_REINSERT','KEEP_RIGHT_SHIFT'):
  vals=groups.get(typ,[]); out += vals if len(vals)<=limit else [vals[0],vals[len(vals)//2],vals[-1]]
 return out[:limit]
def candidate_policy(row):
 e=env(scenario(row),max_repair_steps=CAP); trace=[]; eval_count=0; started=time.perf_counter()
 while not e.done and e.step_count<CAP:
  o=build_greedy_residual_observation_from_env(e); ig=int(o.greedy_flat_action_index); cands=e.get_candidate_actions(); ids=choose_indices(cands); best_i=ig; igm,_,ige=evaluate_candidate(e.context,cands[ig],e.objective_weights); eval_count+=1; best_j=None if igm is None else igm.get('J')
  for i in ids:
   if i==ig: continue
   m,_,err=evaluate_candidate(e.context,cands[i],e.objective_weights); eval_count+=1
   if m is not None and (best_j is None or m.get('J',1e99)<best_j-1e-9): best_i=i; best_j=m.get('J')
  _,reward,done,info=e.step(best_i); trace.append({'step':e.step_count,'ig':pay(cands[ig]),'executed':pay(cands[best_i]),'predicted_ig_J':None if igm is None else igm.get('J'),'predicted_selected_J':best_j,'reward':reward,'done':done})
 f=e.final_result(); return {'method':'candidate_value','scenario_id':row['scenario_id'],'scenario_mode':row.get('scenario_mode'),'J':f.get('J'),'feasible':f.get('feasible'),'truncated':f.get('truncated'),'steps':len(trace),'trace':trace,'candidate_evaluations':eval_count,'runtime_seconds':time.perf_counter()-started}
def main():
 OUT.mkdir(parents=True,exist_ok=True); train=rows(TRAIN); dev=rows(DEV); train_sel=[r for r in train if str(r.get('scenario_mode','')).startswith('MB+PT')][:8]; dev_sel=[r for r in dev if r.get('scenario_mode') in ('MB-only','MB+PT')]; out=[]; started=time.perf_counter()
 for r in train_sel+dev_sel:
  print(r['scenario_id'],flush=True); out.append(candidate_policy(r))
 (OUT/'candidate_value_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'C32_summary.json').write_text(json.dumps({'train_cases':len(train_sel),'dev_cases':len(dev_sel),'results':len(out),'elapsed_seconds':time.perf_counter()-started,'formal_test_accessed':False},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'train_cases':len(train_sel),'dev_cases':len(dev_sel),'formal_test_accessed':False},ensure_ascii=False))
if __name__=='__main__': main()

