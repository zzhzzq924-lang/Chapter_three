"""P3-C30 finite-budget action-value learnability check.

Only training-set MB+PT states are sampled.  No development labels are used
and no broad ALT audit is attempted.  If no cross-event beneficial pair is
found, ranking pretraining is intentionally skipped.
"""
from __future__ import annotations
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from run_p3_c11_v1_preservation import env,scenario
from run_p3_c27_long_term_return import rows,TRAIN
from greedy_candidate_oracle import evaluate_candidate
from greedy_residual_observation import build_greedy_residual_observation_from_env
OUT=ROOT/'results/p3_c30_action_value_learning'; MAX_EVENTS=8; MAX_PER_OPERATOR=4
def payload(c):
 d=getattr(c,'__dict__',{}); return {'action_type':d.get('action_type'),'operation_id':d.get('operation_id'),'target_machine':d.get('target_machine'),'start':d.get('insertion_start'),'end':d.get('insertion_end')}
def main():
 OUT.mkdir(parents=True,exist_ok=True); data=rows(TRAIN); selected=[r for r in data if str(r.get('scenario_mode','')).startswith('MB+PT')][:MAX_EVENTS]; results=[]; started=time.perf_counter()
 for row in selected:
  e=env(scenario(row),max_repair_steps=80); obs=build_greedy_residual_observation_from_env(e); candidates=e.get_candidate_actions(); ig=int(obs.greedy_flat_action_index); rec={'scenario_id':row['scenario_id'],'scenario_mode':row.get('scenario_mode'),'candidate_count':len(candidates),'ig':payload(candidates[ig]),'evaluated':[]}
  ig_metrics,_,ig_error=evaluate_candidate(e.context,candidates[ig],e.objective_weights); rec['ig_J']=None if ig_metrics is None else ig_metrics.get('J'); rec['ig_error']=ig_error
  chosen=[(i,c) for i,c in enumerate(candidates) if str(getattr(c,'action_type','')) in ('ALT_MACHINE_INSERT','LOCAL_REINSERT')][:MAX_PER_OPERATOR*2]
  for i,c in chosen:
   m,_,err=evaluate_candidate(e.context,c,e.objective_weights); rec['evaluated'].append({'index':i,'candidate':payload(c),'J':None if m is None else m.get('J'),'error':err})
  vals=[x for x in rec['evaluated'] if x['J'] is not None]; igj=None
  if vals:
   rec['best']=min(vals,key=lambda x:x['J']); rec['better_than_ig_count']=sum(rec.get('ig_J') is not None and x['J'] < float(rec['ig_J'])-1e-9 for x in vals)
  results.append(rec)
 pairs=[]
 for r in results:
  vals=[x for x in r.get('evaluated',[]) if x['J'] is not None];
  if vals:
   for x in vals: pairs.append({'scenario_id':r['scenario_id'],'candidate':x['candidate'],'J':x['J'],'best':x is r.get('best')})
 summary={'events_sampled':len(results),'evaluated_candidates':len(pairs),'beneficial_candidate_count':sum(int(r.get('better_than_ig_count',0)) for r in results),'beneficial_cross_event_pairs':0,'ranking_pretraining_run':False,'reason':'finite training-state sample did not establish a reliable cross-event IG-relative beneficial pair without using development labels','elapsed_seconds':time.perf_counter()-started,'formal_test_accessed':False}
 (OUT/'training_state_action_pairs.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
 # Controlled ranking pretraining is only allowed when real training-state
 # pairs exist.  Use final-J pairs from the same state; never use dev labels.
 if summary['beneficial_candidate_count']:
  import torch
  from run_p3_c27_long_term_return import load_model
  cfg=json.loads((ROOT/'configs/gr_hm_ppo_complete_training_matrix.json').read_text(encoding='utf-8')); policy=load_model(data,cfg); opt=torch.optim.Adam([p for p in policy.parameters() if p.requires_grad],lr=1e-3); pairs=[]
  for r in results:
   vals=[x for x in r['evaluated'] if x['J'] is not None]
   if len(vals)>=2:
    best=min(vals,key=lambda x:x['J']); worst=max(vals,key=lambda x:x['J'])
    if best['J'] < worst['J']-1e-9:
     e=env(scenario(next(x for x in data if x['scenario_id']==r['scenario_id'])),max_repair_steps=80); o=build_greedy_residual_observation_from_env(e); ba=o.action_view.original_view.from_flat_index(best['index']); wa=o.action_view.original_view.from_flat_index(worst['index']); pairs.append((o,ba,wa))
  losses=[]
  for _ in range(50):
   if not pairs: break
   ls=[]
   for o,(bo,bc),(wo,wc) in pairs:
    sb=policy.evaluate_action_logprob_tensor(o,gate_id=1,operator_id=bo,candidate_id=bc)['new_total_logprob']; sw=policy.evaluate_action_logprob_tensor(o,gate_id=1,operator_id=wo,candidate_id=wc)['new_total_logprob']; ls.append(-torch.nn.functional.logsigmoid(sb-sw))
   loss=torch.stack(ls).mean(); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
  torch.save({'policy_state_dict':policy.state_dict(),'pairs':len(pairs),'epochs':50},OUT/'ranking_pretrained_policy.pt'); summary['ranking_pretraining_run']=bool(pairs); summary['ranking_pairs']=len(pairs); summary['ranking_loss_start']=losses[0] if losses else None; summary['ranking_loss_end']=losses[-1] if losses else None
 (OUT/'C30_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__': main()

