"""Compare ALT/LOCAL/KEEP choices for mature and P3-C16 checkpoints."""
import json,sys,torch
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from greedy_residual_observation import build_greedy_residual_observation_from_env
from run_p3_c11_v1_preservation import env,scenario
from run_p3_c14_mature_restoration import load_complete_policy,sha256_file
DEV=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/manifests_v2/p3_c16_train_150_manifest.json'; CONFIG=ROOT/'configs/gr_hm_ppo_complete_training_matrix.json'; OUT=ROOT/'results/p3_c24_training_coverage'
CK={'mature600':ROOT/'results/formal_experiments/gr_hm_ppo_complete_training_matrix_20260720_145022/current_all/seed_0/checkpoints/policy_update_600.pt','p3c16_0':ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_0.pt','p3c16_200':ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_200.pt','p3c16_400':ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_400.pt','p3c16_600':ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_600.pt'}
def main():
 rows=json.loads(DEV.read_text(encoding='utf-8'))['scenarios']; probe=build_greedy_residual_observation_from_env(env(scenario(rows[0]),max_repair_steps=80)); ps={}
 for name,path in CK.items():
  p,*_=load_complete_policy(0,probe,json.loads(CONFIG.read_text(encoding='utf-8'))); p.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['policy_state_dict'],strict=True); p.eval(); ps[name]=p
 out={k:{'checkpoint':str(CK[k]),'sha256':sha256_file(CK[k]),'states':0,'selected':Counter(),'mean_alt_prob':0.0,'alt_prob_samples':[]} for k in ps}
 for row in rows:
  e=env(scenario(row),max_repair_steps=80)
  while not e.done and e.step_count<80:
   o=build_greedy_residual_observation_from_env(e); acts=e.get_candidate_actions()
   for name,p in ps.items():
    d=p.forward_observation(o,deterministic=True,forced_gate_id=1 if any(o.residual_flat_action_mask) else None); i=int(d.flat_action_index); typ=str(getattr(acts[i],'action_type','illegal')) if 0<=i<len(acts) else 'illegal'; out[name]['states']+=1; out[name]['selected'][typ]+=1; out[name]['alt_prob_samples'].append(float(d.operator_probs[1]) if len(d.operator_probs)>1 else 0.0)
   e.step(int(o.greedy_flat_action_index))
 for v in out.values(): v['selected']=dict(v['selected']); v['mean_alt_prob']=sum(v['alt_prob_samples'])/max(len(v['alt_prob_samples']),1); v['alt_prob_samples']=None
 (OUT/'checkpoint_operator_bias.json').write_text(json.dumps({'schema':'p3_c24_checkpoint_operator_bias_v1','formal_test_accessed':False,'max_repair_steps':80,'results':out},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__': main()

