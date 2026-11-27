"""P3-C31 cross-decision-state residual value learning."""
from __future__ import annotations
import json,sys,time,random,math,os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from run_p3_c11_v1_preservation import env,scenario
from run_p3_c27_long_term_return import rows,load_model,evaluate,CONFIG,TRAIN,DEV,OUT as PREV_OUT
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_candidate_oracle import evaluate_candidate
from mature_gr_rollout_buffer import MatureGRRolloutBuffer
OUT=ROOT/'results/p3_c31_cross_state_learning'; MAX_EVENTS=70; MAX_MB=10; MAX_PER_OP=2
def pay(c):
 d=getattr(c,'__dict__',{}); return {'action_type':d.get('action_type'),'operation_id':d.get('operation_id'),'target_machine':d.get('target_machine'),'start':d.get('insertion_start'),'end':d.get('insertion_end')}
def sample_indices(items,n):
 if len(items)<=n:return items
 return [items[int(round(i*(len(items)-1)/(n-1)))] for i in range(n)] if n>1 else [items[len(items)//2]]
def build_states(data):
 selected=[r for r in data if str(r.get('scenario_mode','')).startswith('MB+PT')][:MAX_EVENTS]+[r for r in data if r.get('scenario_mode')=='MB-only'][:MAX_MB]; rows_out=[]; start=time.perf_counter()
 for ri,row in enumerate(selected):
  e=env(scenario(row),max_repair_steps=80); states=[]; step=0
  while not e.done and e.step_count<80:
   o=build_greedy_residual_observation_from_env(e); cand=e.get_candidate_actions(); types={}
   for i,c in enumerate(cand): types.setdefault(str(getattr(c,'action_type','')),[]).append(i)
   if step==0 or step%5==0 or (step>=10 and len(states)<3):
    ig=int(o.greedy_flat_action_index); im,_,ie=evaluate_candidate(e.context,cand[ig],e.objective_weights); rec={'scenario_id':row['scenario_id'],'scenario_mode':row.get('scenario_mode'),'state_step':step,'ig_J':None if im is None else im.get('J'),'ig_error':ie,'evaluated':[]}
    inds=[]
    for typ in ('ALT_MACHINE_INSERT','LOCAL_REINSERT','KEEP_RIGHT_SHIFT'):
     inds += sample_indices(types.get(typ,[]),MAX_PER_OP)
    for i in inds:
     m,_,err=evaluate_candidate(e.context,cand[i],e.objective_weights); rec['evaluated'].append({'index':i,'candidate':pay(cand[i]),'J':None if m is None else m.get('J'),'error':err})
    rows_out.append(rec); states.append(step)
    if len(states)>=3: pass
   # follow actual IG trajectory to reach later states
   _,_,done,_=e.step(int(o.greedy_flat_action_index)); step+=1
   if done: break
  print(f'{ri+1}/{len(selected)}',flush=True)
 return rows_out,time.perf_counter()-start
def pairs_from_states(states):
 pairs=[]
 for s in states:
  vals=[x for x in s['evaluated'] if x['J'] is not None]; ig=s.get('ig_J')
  if ig is None or len(vals)<2: continue
  for x in vals:
   if x['J'] < ig-1e-9: pairs.append({'scenario_id':s['scenario_id'],'state_step':s['state_step'],'kind':'better_than_ig','candidate':x,'ig_J':ig})
  best=min(vals,key=lambda x:x['J']); worst=max(vals,key=lambda x:x['J'])
  if best['J']<worst['J']-1e-9: pairs.append({'scenario_id':s['scenario_id'],'state_step':s['state_step'],'kind':'best_vs_worst','better':best,'worse':worst,'ig_J':ig})
 return pairs
def pretrain(pairs,data,cfg):
 parents=sorted(set(x['scenario_id'] for x in pairs)); random.Random(31032).shuffle(parents); cut=max(1,int(round(len(parents)*.8))); train_par=set(parents[:cut]); tr=[x for x in pairs if x['scenario_id'] in train_par]; va=[x for x in pairs if x['scenario_id'] not in train_par]; p=load_model(data,cfg); opt=torch.optim.Adam([x for x in p.parameters() if x.requires_grad],lr=1e-3); losses=[]
 def make_pair(x):
  row=next(r for r in data if r['scenario_id']==x['scenario_id']); e=env(scenario(row),max_repair_steps=80); o=build_greedy_residual_observation_from_env(e)
  if x['kind']=='best_vs_worst': a,b=x['better'],x['worse']
  else:
   vals=[z for z in next(s for s in states_global if s['scenario_id']==x['scenario_id'] and s['state_step']==x['state_step'])['evaluated'] if z['J'] is not None]; a=min(vals,key=lambda z:z['J']); b=max(vals,key=lambda z:z['J'])
  ao,ac=o.action_view.original_view.from_flat_index(a['index']); bo,bc=o.action_view.original_view.from_flat_index(b['index']); return o,ao,ac,bo,bc
 # use stored state records; replay to requested step for each pair
 def replay(x):
  row=next(r for r in data if r['scenario_id']==x['scenario_id']); e=env(scenario(row),max_repair_steps=80)
  for _ in range(x['state_step']):
   o=build_greedy_residual_observation_from_env(e); e.step(int(o.greedy_flat_action_index))
  o=build_greedy_residual_observation_from_env(e); vals=[z for z in next(s for s in states_global if s['scenario_id']==x['scenario_id'] and s['state_step']==x['state_step'])['evaluated'] if z['J'] is not None]; a=min(vals,key=lambda z:z['J']); b=max(vals,key=lambda z:z['J']); cand=e.get_candidate_actions()
  def locate(item):
   d=item['candidate']
   for j,c in enumerate(cand):
    if pay(c)==d:return j
   raise ValueError('candidate descriptor not reproducible')
  ai=locate(a); bi=locate(b); ao,ac=o.action_view.original_view.from_flat_index(ai); bo,bc=o.action_view.original_view.from_flat_index(bi); return o,ao,ac,bo,bc
 def run_epoch(xs):
  ls=[]
  for x in xs:
   try:
    o,ao,ac,bo,bc=replay(x); sa=p.evaluate_action_logprob_tensor(o,gate_id=1,operator_id=ao,candidate_id=ac)['new_total_logprob']; sb=p.evaluate_action_logprob_tensor(o,gate_id=1,operator_id=bo,candidate_id=bc)['new_total_logprob']; ls.append(-torch.nn.functional.logsigmoid(sa-sb))
   except (ValueError,StopIteration):
    continue
  if not ls:return None
  loss=torch.stack(ls).mean(); opt.zero_grad(); loss.backward(); opt.step(); return float(loss.detach())
 # C32 repair: use all deduplicated training comparisons, not a prefix.
 for _ in range(1): losses.append(run_epoch(tr))
 def accuracy(xs):
  good=0
  for x in xs:
   try:
    o,ao,ac,bo,bc=replay(x); sa=float(p.evaluate_action_logprob_tensor(o,gate_id=1,operator_id=ao,candidate_id=ac)['new_total_logprob']); sb=float(p.evaluate_action_logprob_tensor(o,gate_id=1,operator_id=bo,candidate_id=bc)['new_total_logprob']); good+=int(sa>sb)
   except (ValueError,StopIteration):
    continue
  return good/len(xs) if xs else None
 torch.save({'policy_state_dict':p.state_dict(),'train_parents':sorted(train_par),'pairs':len(tr)},OUT/'ranking_pretrained_policy.pt'); return {'policy':p,'train_pairs':len(tr),'val_pairs':len(va),'train_accuracy':accuracy(tr),'val_accuracy':accuracy(va),'loss_start':next((x for x in losses if x is not None),None),'loss_end':next((x for x in reversed(losses) if x is not None),None),'train_parent_count':len(train_par),'val_parent_count':len(parents)-len(train_par)}
def main():
 global states_global
 OUT.mkdir(parents=True,exist_ok=True); data=rows(TRAIN); cfg=json.loads(CONFIG.read_text(encoding='utf-8')); state_file=OUT/'cross_state_action_values.json'; pair_file=OUT/'cross_state_pairs.json';
 if state_file.exists() and pair_file.exists(): states=json.loads(state_file.read_text(encoding='utf-8')); pairs=json.loads(pair_file.read_text(encoding='utf-8')); elapsed=0.0
 else: states,elapsed=build_states(data); state_file.write_text(json.dumps(states,ensure_ascii=False,indent=2),encoding='utf-8'); pairs=pairs_from_states(states); pair_file.write_text(json.dumps(pairs,ensure_ascii=False,indent=2),encoding='utf-8')
 states_global=states; prep=pretrain(pairs,data,cfg) if pairs else {'train_pairs':0,'val_pairs':0,'train_accuracy':None,'val_accuracy':None,'loss_start':None,'loss_end':None}; prep.pop('policy',None); summary={'events_sampled':len(set(s['scenario_id'] for s in states)),'states':len(states),'pairs':len(pairs),'elapsed_seconds':elapsed,'pretraining':prep,'formal_test_accessed':False}; (OUT/'C31_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__': main()

