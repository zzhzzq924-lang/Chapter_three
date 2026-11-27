"""80-step IG versus existing Actor-only dev diagnostic (not a full Gate result)."""
import csv, json, statistics, sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import torch
from greedy_residual_observation import build_greedy_residual_observation_from_env
from run_p3_c11_v1_preservation import env, scenario
from run_p3_c14_mature_restoration import load_complete_policy, run_episode, sha256_file
DEV=ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json'; ACTOR=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_600.pt'; CONFIG=ROOT/'configs/gr_hm_ppo_complete_training_matrix.json'; OUT=ROOT/'results/p3_c23_dev_actor_ig_80'
def cat(r): return r.get('scenario_mode') if r.get('scenario_mode')!='MB+PT' else r.get('coupling_label')
def main():
 rows=json.loads(DEV.read_text(encoding='utf-8'))['scenarios']; obs=build_greedy_residual_observation_from_env(env(scenario(rows[0]),max_repair_steps=80)); p,*_=load_complete_policy(0,obs,json.loads(CONFIG.read_text(encoding='utf-8'))); p.load_state_dict(torch.load(ACTOR,map_location='cpu',weights_only=False)['policy_state_dict'],strict=True); p.eval(); out=[]
 for r in rows:
  for protocol,name in (('ig','IG'),('actor_only','Actor-only')):
   z=run_episode(r,p if protocol!='ig' else None,protocol,max_repair_steps=80); z.update(model=name,category=cat(r)); out.append(z)
 base={z['scenario_id']:float(z['final_J']) for z in out if z['model']=='IG'}
 for z in out:z['delta_J_vs_IG']=float(z['final_J'])-base[z['scenario_id']]
 grouped=defaultdict(list)
 for z in out: grouped[(z['category'],z['model'])].append(z)
 summary=[]
 for (c,m),v in sorted(grouped.items()): summary.append({'category':c,'model':m,'n':len(v),'mean_J':statistics.mean(float(x['final_J']) for x in v),'mean_delta_J_vs_IG':statistics.mean(float(x['delta_J_vs_IG']) for x in v),'improved':sum(x['delta_J_vs_IG']<0 for x in v),'tied':sum(abs(x['delta_J_vs_IG'])<1e-12 for x in v),'worsened':sum(x['delta_J_vs_IG']>0 for x in v),'feasible_rate':sum(bool(x['feasible']) for x in v)/len(v),'truncated':sum(bool(x['truncated']) for x in v),'mean_steps':statistics.mean(int(x['steps']) for x in v)})
 OUT.mkdir(parents=True,exist_ok=True); (OUT/'dev_raw_results.json').write_text(json.dumps({'formal_test_accessed':False,'max_repair_steps':80,'actor_sha256':sha256_file(ACTOR),'results':out,'summary':summary},ensure_ascii=False,indent=2),encoding='utf-8');
 with (OUT/'dev_summary.csv').open('w',encoding='utf-8-sig',newline='') as f: w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
 print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()

