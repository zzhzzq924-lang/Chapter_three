"""Evaluate P3-C26 checkpoints on the sealed MK07-MK08 development manifest."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from greedy_residual_observation import build_greedy_residual_observation_from_env
from run_p3_c11_v1_preservation import env, scenario
from run_p3_c14_mature_restoration import load_complete_policy, run_episode
CONFIG=ROOT/'configs/gr_hm_ppo_complete_training_matrix.json'
DEV=ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json'
OUT=ROOT/'results/p3_c26_long_horizon_training/dev_results.json'
CK={
 'P3-C16_update_0': ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_0.pt',
 'A_reset_update_300': ROOT/'results/p3_c26_long_horizon_training/A_reset_per_rollout/policy_update_300.pt',
 'B_continuous_update_300': ROOT/'results/p3_c26_long_horizon_training/B_continuous_episode/policy_update_300.pt',
}
def main():
 rows=json.loads(DEV.read_text(encoding='utf-8'))['scenarios']; cfg=json.loads(CONFIG.read_text(encoding='utf-8')); out=[]; started=time.perf_counter()
 for label,path in CK.items():
  probe=build_greedy_residual_observation_from_env(env(scenario(rows[0]),max_repair_steps=80)); p,*_=load_complete_policy(0,probe,cfg); p.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['policy_state_dict'],strict=True); p.eval()
  for i,row in enumerate(rows):
   z=run_episode(row,p,'actor_only',max_repair_steps=80)
   out.append({'model':label,'scenario_id':row['scenario_id'],'scenario_mode':row.get('scenario_mode'),'coupling_label':row.get('coupling_label'),'J':z.get('J',z.get('final_J')),'feasible':z.get('feasible'),'truncated':z.get('truncated'),'steps':z.get('steps',len(z.get('trace',[]))),'trace':z.get('trace',[])})
   print(label,i+1,len(rows),flush=True)
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'count':len(out),'elapsed_seconds':time.perf_counter()-started,'formal_test_accessed':False},ensure_ascii=False))
if __name__=='__main__': main()

