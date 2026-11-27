"""P3-C27: diagnose and test full-episode return credit assignment.

The baseline is the already completed P3-C26 A result.  The experimental
branch collects one whole episode with the current policy, computes GAE over
that complete trajectory, then applies four PPO epochs to six-step slices.
"""
from __future__ import annotations
import json, random, sys, time, os
from pathlib import Path
from collections import Counter
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from greedy_residual_action_space import INTERVENE
from greedy_residual_observation import build_greedy_residual_observation_from_env
from hierarchical_ppo_loss import compute_gae_returns
from mature_gr_ppo_trainer import MatureGRPPOTrainer
from mature_gr_rollout_buffer import MatureGRRolloutBuffer
from run_p3_c11_v1_preservation import env, scenario
from run_p3_c14_mature_restoration import FROZEN, TRAINABLE, load_complete_policy, run_episode

CONFIG=ROOT/'configs/gr_hm_ppo_complete_training_matrix.json'
TRAIN=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/manifests_v2/p3_c16_train_150_manifest.json'
DEV=ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json'
START=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_0.pt'
OUT=ROOT/'results/p3_c27_long_term_return'
UPDATES=int(os.environ.get('P3_C27_UPDATES','300')); ROLLOUT=6; CAP=80; EPOCHS=4

def rows(path):
 p=json.loads(path.read_text(encoding='utf-8')); return p.get('scenarios',p)
def trainer_for(p,cfg):
 q=cfg['ppo']; return MatureGRPPOTrainer(p,torch.optim.Adam([x for x in p.parameters() if x.requires_grad],lr=float(q['learning_rate'])),float(q['clip_epsilon']),float(q['value_coefficient']),float(q['entropy_coefficient']),float(q['gamma']),float(q['gae_lambda']),str(q['value_loss_mode']),float(q['max_grad_norm']),operator_entropy_coef=0.0)
def load_model(train_rows,cfg):
 probe=build_greedy_residual_observation_from_env(env(scenario(train_rows[0]),max_repair_steps=CAP)); p,*_=load_complete_policy(0,probe,cfg); p.load_state_dict(torch.load(START,map_location='cpu',weights_only=False)['policy_state_dict'],strict=True); p.train(); return p
def hashes(p):
 out={}
 for pref in FROZEN:
  h=__import__('hashlib').sha256()
  for n,x in p.named_parameters():
   if n.startswith(pref): h.update(n.encode()); h.update(x.detach().cpu().numpy().tobytes())
  out[pref]=h.hexdigest()
 return out
def collect_full(tr,e):
 full=MatureGRRolloutBuffer(); segments=0; steps=0
 while not e.done and e.step_count<CAP:
  b=tr.collect_rollout(e,ROLLOUT,forced_gate_id_when_legal=INTERVENE,reset_env=False,collect_final_result=False)
  full.steps.extend(b.steps); segments+=1; steps+=len(b)
  if not b.steps: break
 full.set_bootstrap(0.0,True,None)
 rewards=[s.reward for s in full.steps]; dones=[s.done for s in full.steps]; vals=[s.value for s in full.steps]
 g=compute_gae_returns(rewards,dones,vals,tr.gamma,gae_lambda=tr.gae_lambda,bootstrap_value=0.0)
 return full,g,segments
def train():
 cfg=json.loads(CONFIG.read_text(encoding='utf-8')); tr_rows=rows(TRAIN); torch.manual_seed(0); random.seed(20261127)
 p=load_model(tr_rows,cfg); tr=trainer_for(p,cfg); before=hashes(p); logs=[]; episodes=[]; total=0; updates=0; cursor=0; started=time.perf_counter()
 while updates<UPDATES:
  row=tr_rows[cursor%len(tr_rows)]; cursor+=1; e=env(scenario(row),max_repair_steps=CAP); full,g,nseg=collect_full(tr,e); episodes.append({'episode_id':len(episodes)+1,'scenario_id':row['scenario_id'],'steps':len(full),'segments':nseg,'J':e.final_result().get('J'),'feasible':e.final_result().get('feasible')})
  for i in range(0,len(full),ROLLOUT):
   if updates>=UPDATES: break
   chunk=MatureGRRolloutBuffer(); chunk.steps=full.steps[i:i+ROLLOUT]; chunk.set_bootstrap(0.0,True,None); chunk.advantages_override=g['advantages'][i:i+len(chunk.steps)]; chunk.returns_override=g['returns'][i:i+len(chunk.steps)]
   es=tr.update_epochs(chunk,EPOCHS); updates+=1; total+=len(chunk)
   logs.append({'update':updates,'episode_id':len(episodes),'scenario_id':row['scenario_id'],'episode_steps':len(full),'chunk_start':i,'chunk_steps':len(chunk),'epoch_stats':es,'reward_sum':sum(s.reward for s in chunk.steps),'full_episode_return':sum(s.reward for s in full.steps)})
 ck=OUT/'B_full_episode_return_update_300.pt'; torch.save({'policy_state_dict':p.state_dict(),'updates':updates,'start_checkpoint':str(START),'episode_return_credit':True,'rollout_steps':ROLLOUT,'ppo_epochs':EPOCHS,'episode_cap':CAP},ck); after=hashes(p)
 (OUT/'B_training_log.json').write_text(json.dumps(logs,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'B_episode_records.json').write_text(json.dumps(episodes,ensure_ascii=False,indent=2),encoding='utf-8'); summary={'updates':updates,'episodes':len(episodes),'env_steps':total,'elapsed_seconds':time.perf_counter()-started,'frozen_exact':before==after,'frozen_before':before,'frozen_after':after,'checkpoint':str(ck),'formal_test_accessed':False}; (OUT/'B_training_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); return p,summary
def diagnose(tr_rows,cfg):
 p=load_model(tr_rows,cfg); out=[]
 for row in tr_rows[:8]:
  e=env(scenario(row),max_repair_steps=CAP); trace=[]
  while not e.done and e.step_count<CAP:
   o=build_greedy_residual_observation_from_env(e); old=e.current_J; d=p.forward_observation(o,deterministic=True,forced_gate_id=INTERVENE if int(o.gate_mask[INTERVENE]) else None); _,r,done,info=e.step(int(d.flat_action_index)); trace.append({'step':e.step_count,'action_type':info.get('action_type'),'reward':r,'previous_J':old,'current_J':e.current_J,'done':done})
  f=e.final_result(); out.append({'scenario_id':row['scenario_id'],'scenario_mode':row.get('scenario_mode'),'trace':trace,'final_J':f.get('J'),'feasible':f.get('feasible')})
 (OUT/'return_credit_diagnostic.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
def evaluate(p,label,dev_rows):
 out=[]
 for row in dev_rows:
  z=run_episode(row,p,'actor_only',max_repair_steps=CAP); out.append({'model':label,'scenario_id':row['scenario_id'],'scenario_mode':row.get('scenario_mode'),'coupling_label':row.get('coupling_label'),'J':z.get('J',z.get('final_J')),'feasible':z.get('feasible'),'truncated':z.get('truncated'),'steps':z.get('steps',len(z.get('trace',[])))})
 return out
def main():
 OUT.mkdir(parents=True,exist_ok=True); cfg=json.loads(CONFIG.read_text(encoding='utf-8')); tr_rows=rows(TRAIN); dev_rows=rows(DEV); diagnose(tr_rows,cfg); p,s=train(); ev=evaluate(p,'B_full_episode_return',dev_rows); baseline=json.loads((ROOT/'results/p3_c26_long_horizon_training/dev_results.json').read_text(encoding='utf-8')); ev.extend([x for x in baseline if x['model'] in ('P3-C16_update_0','A_reset_update_300')]); (OUT/'dev_results.json').write_text(json.dumps(ev,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'summary':s,'dev_count':len(ev),'formal_test_accessed':False},ensure_ascii=False))
if __name__=='__main__': main()

