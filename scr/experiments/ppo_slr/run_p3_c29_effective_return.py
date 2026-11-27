"""P3-C29: global full-episode advantage scale and residual learning tests."""
from __future__ import annotations
import json, random, sys, time, os, math, hashlib
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from hierarchical_ppo_loss import compute_gae_returns
from greedy_residual_observation import build_greedy_residual_observation_from_env
from mature_gr_ppo_loss import compute_mature_gr_ppo_loss_tensors
from mature_gr_ppo_trainer import MatureGRPPOTrainer
from mature_gr_rollout_buffer import MatureGRRolloutBuffer
from run_p3_c11_v1_preservation import env, scenario
from run_p3_c14_mature_restoration import run_episode
from run_p3_c27_long_term_return import rows, load_model, trainer_for, collect_full, evaluate, CONFIG, TRAIN, DEV, OUT, START, CAP, ROLLOUT, EPOCHS

UPDATES=int(os.environ.get('P3_C29_UPDATES','300')); LAMBDA=0.5

def global_norm(values):
 x=torch.tensor([float(v) for v in values],dtype=torch.float32); return ((x-x.mean())/torch.clamp(x.std(unbiased=False),min=1e-8)).tolist()

def ig_j(row,policy,cache):
 k=row['scenario_id']
 if k not in cache:
  z=run_episode(row,policy,'ig',max_repair_steps=CAP); cache[k]={'J':z.get('J',z.get('final_J')),'feasible':z.get('feasible'),'truncated':z.get('truncated')}
 return cache[k]

def unit_gradient_test(policy,tr,train_rows):
 e=env(scenario(train_rows[0]),max_repair_steps=CAP); full,g,_=collect_full(tr,e)
 chunk=MatureGRRolloutBuffer(); chunk.steps=full.steps[:min(6,len(full.steps))]; chunk.set_bootstrap(0.0,True,None); raw=g['advantages'][:len(chunk)]; chunk.advantages_override=raw; chunk.returns_override=g['returns'][:len(chunk)]; chunk.normalized_advantages_override=global_norm(raw)
 grads=[]
 for sign in (1.0,-1.0):
  chunk.normalized_advantages_override=[sign*x for x in chunk.normalized_advantages_override]
  loss=compute_mature_gr_ppo_loss_tensors(policy,chunk,.2,.5,.01,.99,.95,'huber',operator_entropy_coef=0.0); policy.zero_grad(set_to_none=True); loss['total_loss_tensor'].backward(); grads.append(sum(float(p.grad.detach().abs().sum()) for n,p in policy.named_parameters() if n.startswith(('operator_scorer','candidate_scorer')) and p.grad is not None))
 return {'passed':abs(grads[0]-grads[1])>1e-9,'gradient_abs_sum_positive':grads,'state_count':len(chunk)}

def train_group(label,terminal,global_adv,tr_rows,cfg,cache):
 torch.manual_seed(0); random.seed(20261128); p=load_model(tr_rows,cfg); tr=trainer_for(p,cfg); logs=[]; episodes=[]; cursor=0; updates=0; total=0; started=time.perf_counter(); group=OUT/label; group.mkdir(parents=True,exist_ok=True); torch.save({'policy_state_dict':p.state_dict(),'update':0,'label':label,'start_checkpoint':str(START)},group/'policy_update_0.pt')
 while updates<UPDATES:
  row=tr_rows[cursor%len(tr_rows)]; cursor+=1; e=env(scenario(row),max_repair_steps=CAP); full,g,nseg=collect_full(tr,e); final=e.final_result(); gain=None; extra=0.0; ig=None
  if terminal and bool(final.get('feasible')) and not bool(final.get('truncated')):
   ig=ig_j(row,p,cache)
   if ig.get('J') is not None and final.get('J') is not None and bool(ig.get('feasible')) and not bool(ig.get('truncated')):
    gain=max(-1.0,min(1.0,(float(ig['J'])-float(final['J']))/(1.0+abs(float(ig['J']))))); extra=LAMBDA*gain
    if full.steps: full.steps[-1].reward += extra
  g=compute_gae_returns([s.reward for s in full.steps],[s.done for s in full.steps],[s.value for s in full.steps],tr.gamma,gae_lambda=tr.gae_lambda,bootstrap_value=0.0); norm=global_norm(g['advantages']) if global_adv else None
  episodes.append({'episode_id':len(episodes)+1,'scenario_id':row['scenario_id'],'steps':len(full),'J_PPO':final.get('J'),'J_IG':None if ig is None else ig.get('J'),'gain':gain,'terminal_reward_extra':extra})
  for i in range(0,len(full),ROLLOUT):
   if updates>=UPDATES: break
   chunk=MatureGRRolloutBuffer(); chunk.steps=full.steps[i:i+ROLLOUT]; chunk.set_bootstrap(0.0,True,None); chunk.advantages_override=g['advantages'][i:i+len(chunk)]; chunk.returns_override=g['returns'][i:i+len(chunk)];
   if global_adv: chunk.normalized_advantages_override=norm[i:i+len(chunk)]
   es=tr.update_epochs(chunk,EPOCHS); updates+=1; total+=len(chunk); logs.append({'update':updates,'episode_id':len(episodes),'scenario_id':row['scenario_id'],'chunk_steps':len(chunk),'gain':gain,'terminal_reward_extra':extra,'epoch_stats':es})
  if updates in (100,300): torch.save({'policy_state_dict':p.state_dict(),'update':updates,'label':label,'start_checkpoint':str(START),'global_episode_advantage_scale':global_adv,'terminal_ig_gain':terminal},group/f'policy_update_{updates}.pt')
 (group/'training_log.json').write_text(json.dumps(logs,ensure_ascii=False,indent=2),encoding='utf-8'); (group/'episode_records.json').write_text(json.dumps(episodes,ensure_ascii=False,indent=2),encoding='utf-8'); summary={'label':label,'updates':updates,'episodes':len(episodes),'env_steps':total,'elapsed_seconds':time.perf_counter()-started,'global_episode_advantage_scale':global_adv,'terminal_ig_gain':terminal,'nonzero_terminal_extra':sum(abs(float(x['terminal_reward_extra']))>1e-12 for x in episodes),'formal_test_accessed':False}; (group/'training_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); return p,summary

def main():
 OUT.mkdir(parents=True,exist_ok=True); cfg=json.loads(CONFIG.read_text(encoding='utf-8')); tr=rows(TRAIN); dev=rows(DEV); cache={}; probe=load_model(tr,cfg); trprobe=trainer_for(probe,cfg); unit=unit_gradient_test(probe,trprobe,tr); (OUT/'gradient_signal_test.json').write_text(json.dumps(unit,ensure_ascii=False,indent=2),encoding='utf-8'); models={}; summaries={}
 for label,term,glob in [('B_global_episode_advantage',False,True),('C_global_advantage_terminal_gain',True,True)]:
  p,s=train_group(label,term,glob,tr,cfg,cache); models[label]=p; summaries[label]=s
 ev=[]
 if os.environ.get('P3_C29_SKIP_EVAL') != '1':
  for label,p in models.items(): ev.extend(evaluate(p,label,dev))
 (OUT/'ig_baseline_cache.json').write_text(json.dumps(cache,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'dev_results.json').write_text(json.dumps(ev,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'C29_summary.json').write_text(json.dumps({'summaries':summaries,'gradient_test':unit,'lambda':LAMBDA,'formal_test_accessed':False},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'summaries':summaries,'gradient_test':unit,'dev_count':len(ev),'formal_test_accessed':False},ensure_ascii=False))
if __name__=='__main__': main()

