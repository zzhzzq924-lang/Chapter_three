"""Short, paired A/B Stage-C test for an operator-only entropy bonus."""
from __future__ import annotations
import json, random, sys, time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from mature_gr_ppo_trainer import MatureGRPPOTrainer
from greedy_residual_observation import build_greedy_residual_observation_from_env
from run_p3_c11_v1_preservation import env, scenario
from run_p3_c14_mature_restoration import load_complete_policy, run_episode, sha256_file
DEV=ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json'; TRAIN=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/manifests_v2/p3_c16_train_150_manifest.json'; CONFIG=ROOT/'configs/gr_hm_ppo_complete_training_matrix.json'; START=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_0.pt'; OUT=ROOT/'results/p3_c25_operator_entropy_ab'; UPDATES=100
def build():
 rows=json.loads(TRAIN.read_text(encoding='utf-8'))['scenarios']; probe=build_greedy_residual_observation_from_env(env(scenario(rows[0]),max_repair_steps=80)); p,*_=load_complete_policy(0,probe,json.loads(CONFIG.read_text(encoding='utf-8'))); p.load_state_dict(torch.load(START,map_location='cpu',weights_only=False)['policy_state_dict'],strict=True)
 for n,param in p.named_parameters(): param.requires_grad=not (n.startswith('global_encoder') or n.startswith('gate_scorer') or n.startswith('external_gate_model') or n.startswith('gate_reference_policy'))
 return p,rows
def train(label,extra,seed):
 p,rows=build(); opt=torch.optim.Adam([x for x in p.parameters() if x.requires_grad],lr=3e-4); t=MatureGRPPOTrainer(p,opt,.2,.5,.01,.99,.95,'huber',1.0,operator_entropy_coef=extra); rng=random.Random(91000+seed); logs=[]
 for u in range(1,UPDATES+1):
  e=env(scenario(rows[rng.randrange(len(rows))]),max_repair_steps=80); b=t.collect_rollout(e,6,forced_gate_id_when_legal=1); loss=t.update_once(b); logs.append({'update':u,'scenario_id':e.scenario_id,'steps':len(b),'loss':loss,'operator_grad_norm':loss['operator_gradient_norm'],'operator_entropy':loss.get('operator_entropy_loss'),'frozen_global':loss.get('global_encoder_parameter_change_max',0.0),'J':t.last_rollout_diagnostics['final_result'].get('final_J'),'feasible':t.last_rollout_diagnostics['final_result'].get('feasible'),'truncated':t.last_rollout_diagnostics['final_result'].get('truncated')})
 ck=OUT/f'{label}_policy_update_{UPDATES}.pt'; torch.save({'policy_state_dict':p.state_dict(),'label':label,'updates':UPDATES,'start_checkpoint':str(START),'start_sha256':sha256_file(START),'operator_entropy_coef':extra},ck); return p,logs,ck
def evaluate(p,label):
 rows=json.loads(DEV.read_text(encoding='utf-8'))['scenarios']; out=[]
 for r in rows:
  if r.get('scenario_mode') not in ('MB-only','MB+PT'): continue
  z=run_episode(r,p,'actor_only',max_repair_steps=80); z['label']=label; z['category']=r.get('coupling_label') if r.get('scenario_mode')=='MB+PT' else r.get('scenario_mode'); out.append(z)
 return out
def main():
 OUT.mkdir(parents=True,exist_ok=True); started=time.perf_counter(); all_eval=[]; meta={'formal_test_accessed':False,'updates':UPDATES,'start_checkpoint':str(START),'start_sha256':sha256_file(START),'A_operator_entropy_coef':0.0,'B_extra_operator_entropy_coef':0.05,'seeds':[91000]}
 for label,extra in (('A_original',0.0),('B_operator_entropy',0.05)):
  p,logs,ck=train(label,extra,0); (OUT/f'{label}_training.json').write_text(json.dumps(logs,ensure_ascii=False,indent=2),encoding='utf-8'); ev=evaluate(p,label); all_eval.extend(ev); meta[label]={'checkpoint':str(ck),'checkpoint_sha256':sha256_file(ck),'logs':len(logs),'eval_episodes':len(ev),'operator_selected_alt':sum(sum(1 for x in z['trace'] if x['executed'].get('action_type')=='ALT_MACHINE_INSERT') for z in ev)}
 (OUT/'dev_results.json').write_text(json.dumps(all_eval,ensure_ascii=False,indent=2),encoding='utf-8'); meta['elapsed_seconds']=time.perf_counter()-started; (OUT/'ab_summary.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=='__main__': main()

