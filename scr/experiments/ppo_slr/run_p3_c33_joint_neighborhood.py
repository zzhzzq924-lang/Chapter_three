"""P3-C33 low-cost candidate screening and bounded two-step neighborhood."""
from __future__ import annotations
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from run_p3_c11_v1_preservation import env,scenario
from run_p3_c27_long_term_return import rows,TRAIN,DEV
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_candidate_oracle import evaluate_candidate
from candidate_move_generator import generate_candidate_moves,apply_repair_move
from greedy_candidate_oracle import context_schedule
OUT=ROOT/'results/p3_c33_joint_neighborhood'; CAP=80
def pay(c):
 d=getattr(c,'__dict__',{}); return {'action_type':d.get('action_type'),'operation_id':d.get('operation_id'),'target_machine':d.get('target_machine'),'start':d.get('insertion_start'),'end':d.get('insertion_end')}
def screen(cands,ig):
 # deterministic state-only screen: retain IG, earliest finish per operator, and
 # machine alternatives with distinct targets. No dev labels are consulted.
 keep={ig}; seen=set()
 order=sorted(range(len(cands)),key=lambda i:(getattr(cands[i],'insertion_end',1e99),getattr(cands[i],'target_machine',0),i))
 for i in order:
  typ=str(getattr(cands[i],'action_type','')); mach=getattr(cands[i],'target_machine',None)
  key=(typ,mach)
  if typ in ('ALT_MACHINE_INSERT','LOCAL_REINSERT','KEEP_RIGHT_SHIFT') and key not in seen:
   keep.add(i); seen.add(key)
  if len(keep)>=4: break
 return sorted(keep)
def run(row,mode):
 e=env(scenario(row),max_repair_steps=CAP); trace=[]; evals=0; start=time.perf_counter()
 while not e.done and e.step_count<CAP:
  o=build_greedy_residual_observation_from_env(e); ig=int(o.greedy_flat_action_index); cands=e.get_candidate_actions(); chosen=ig; igm,_,_=evaluate_candidate(e.context,cands[ig],e.objective_weights); evals+=1; best=igm.get('J') if igm else None
  first_ids=screen(cands,ig) if mode=='C' else screen(cands,ig)[:3]
  if mode=='C':
   for i in first_ids:
    if i==ig:continue
    m,_,_=evaluate_candidate(e.context,cands[i],e.objective_weights); evals+=1
    if m and (best is None or m['J']<best-1e-9):chosen=i;best=m['J']
  else:
   # bounded two-step search; only the first action is committed to the real env
   for i in first_ids:
    if i==ig:continue
    ctx1,err=apply_repair_move(e.context,cands[i])
    if err:continue
    nxt=generate_candidate_moves(schedule=context_schedule(ctx1),disturbance_event=ctx1.event,repair_context=ctx1,top_k=8,include_stop=False)
    for j in nxt[:3]:
     m,_,_=evaluate_candidate(ctx1,j,e.objective_weights);evals+=1
     if m and (best is None or m['J']<best-1e-9):chosen=i;best=m['J']
  _,reward,done,info=e.step(chosen); trace.append({'step':e.step_count,'ig':pay(cands[ig]),'executed':pay(cands[chosen]),'reward':reward,'done':done})
 f=e.final_result(); return {'method':mode,'scenario_id':row['scenario_id'],'scenario_mode':row.get('scenario_mode'),'J':f.get('J'),'feasible':f.get('feasible'),'truncated':f.get('truncated'),'steps':len(trace),'trace':trace,'candidate_evaluations':evals,'runtime_seconds':time.perf_counter()-start,'interventions':sum(int(x['executed']!=x['ig']) for x in trace)}
def main():
 OUT.mkdir(parents=True,exist_ok=True); train=rows(TRAIN);dev=rows(DEV); train_sel=[r for r in train if str(r.get('scenario_mode','')).startswith('MB+PT')][:8]; dev_sel=[r for r in dev if r.get('scenario_mode') in ('MB-only','MB+PT')]; out=[]; st=time.perf_counter()
 for mode in ('C','D'):
  for r in train_sel+dev_sel:
   print(mode,r['scenario_id'],flush=True);out.append(run(r,mode))
 (OUT/'joint_neighborhood_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'C33_summary.json').write_text(json.dumps({'train_cases':len(train_sel),'dev_cases':len(dev_sel),'methods':['C','D'],'elapsed_seconds':time.perf_counter()-st,'formal_test_accessed':False},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'results':len(out),'formal_test_accessed':False}))
if __name__=='__main__':main()

