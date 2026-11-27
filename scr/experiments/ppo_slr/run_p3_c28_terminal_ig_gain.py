"""P3-C28 paired terminal IG-gain reward experiment."""
from __future__ import annotations
import json, random, sys, time, os, math
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from greedy_residual_observation import build_greedy_residual_observation_from_env
from mature_gr_ppo_trainer import MatureGRPPOTrainer
from mature_gr_rollout_buffer import MatureGRRolloutBuffer
from run_p3_c11_v1_preservation import env, scenario
from run_p3_c14_mature_restoration import run_episode
from run_p3_c27_long_term_return import rows, load_model, trainer_for, collect_full, evaluate, CONFIG, TRAIN, DEV, OUT, START, CAP, ROLLOUT, EPOCHS

UPDATES=int(os.environ.get('P3_C28_UPDATES','300')); LAMBDA=0.5

def ig_j(row,policy,cache):
 key=row['scenario_id']
 if key not in cache:
  z=run_episode(row,policy,'ig',max_repair_steps=CAP); cache[key]={'J':z.get('J',z.get('final_J')),'feasible':z.get('feasible'),'truncated':z.get('truncated')}
 return cache[key]

def train_group(label, terminal_gain, train_rows, cfg, cache):
 torch.manual_seed(0); random.seed(20261127); p=load_model(train_rows,cfg); tr=trainer_for(p,cfg); logs=[]; episodes=[]; cursor=0; updates=0; total=0; started=time.perf_counter(); ig_used={}
 while updates<UPDATES:
  row=train_rows[cursor%len(train_rows)]; cursor+=1; e=env(scenario(row),max_repair_steps=CAP); full,g,nseg=collect_full(tr,e); final=e.final_result(); extra=0.0; gain=None; ig=None
  if terminal_gain and bool(final.get('feasible')) and not bool(final.get('truncated')):
   ig=ig_j(row,p,cache); ig_used[row['scenario_id']]=ig
   if ig.get('J') is not None and final.get('J') is not None and bool(ig.get('feasible')) and not bool(ig.get('truncated')):
    gain=(float(ig['J'])-float(final['J']))/(1.0+abs(float(ig['J']))); gain=max(-1.0,min(1.0,gain)); extra=LAMBDA*gain
    if full.steps: full.steps[-1].reward += extra
  episodes.append({'episode_id':len(episodes)+1,'scenario_id':row['scenario_id'],'steps':len(full),'J_PPO':final.get('J'),'feasible':final.get('feasible'),'truncated':final.get('truncated'),'J_IG':None if ig is None else ig.get('J'),'gain':gain,'terminal_reward_extra':extra})
  # recompute full-trajectory GAE after the terminal reward has been attached
  from hierarchical_ppo_loss import compute_gae_returns
  g=compute_gae_returns([s.reward for s in full.steps],[s.done for s in full.steps],[s.value for s in full.steps],tr.gamma,gae_lambda=tr.gae_lambda,bootstrap_value=0.0)
  for i in range(0,len(full),ROLLOUT):
   if updates>=UPDATES: break
   chunk=MatureGRRolloutBuffer(); chunk.steps=full.steps[i:i+ROLLOUT]; chunk.set_bootstrap(0.0,True,None); chunk.advantages_override=g['advantages'][i:i+len(chunk.steps)]; chunk.returns_override=g['returns'][i:i+len(chunk.steps)]; es=tr.update_epochs(chunk,EPOCHS); updates+=1; total+=len(chunk); logs.append({'update':updates,'episode_id':len(episodes),'scenario_id':row['scenario_id'],'chunk_steps':len(chunk),'reward_sum':sum(s.reward for s in chunk.steps),'terminal_reward_extra':extra,'gain':gain,'epoch_stats':es})
 ck=OUT/f'{label}_update_300.pt'; torch.save({'policy_state_dict':p.state_dict(),'updates':updates,'terminal_gain_reward':terminal_gain,'lambda':LAMBDA,'start_checkpoint':str(START),'episode_cap':CAP,'rollout_steps':ROLLOUT,'ppo_epochs':EPOCHS},ck); summary={'label':label,'updates':updates,'episodes':len(episodes),'env_steps':total,'elapsed_seconds':time.perf_counter()-started,'checkpoint':str(ck),'ig_cache_count':len(ig_used),'terminal_extra_nonzero':sum(abs(float(x.get('terminal_reward_extra',0.0)))>1e-12 for x in episodes),'formal_test_accessed':False}; (OUT/f'{label}_training_log.json').write_text(json.dumps(logs,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/f'{label}_episode_records.json').write_text(json.dumps(episodes,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/f'{label}_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); return p,summary

def main():
 OUT.mkdir(parents=True,exist_ok=True); cfg=json.loads(CONFIG.read_text(encoding='utf-8')); tr=rows(TRAIN); dev=rows(DEV); cache={}; models={}; summaries={}
 for label,term in [('A_full_episode_original',False),('B_terminal_ig_gain',True)]:
  p,s=train_group(label,term,tr,cfg,cache); models[label]=p; summaries[label]=s
 ev=[]
 for label,p in models.items(): ev.extend(evaluate(p,label,dev))
 (OUT/'ig_baseline_cache.json').write_text(json.dumps(cache,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'dev_results.json').write_text(json.dumps(ev,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'C28_summary.json').write_text(json.dumps({'summaries':summaries,'lambda':LAMBDA,'updates':UPDATES,'formal_test_accessed':False},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'summaries':summaries,'dev_count':len(ev),'formal_test_accessed':False},ensure_ascii=False))
if __name__=='__main__': main()

