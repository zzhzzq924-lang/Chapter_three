"""Check P3-C20 diagnostic proposal protocol against the mature actor_only runner."""
import json,sys,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import torch
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
from run_p3_c11_v1_preservation import env,scenario
from run_p3_c14_mature_restoration import load_complete_policy,run_episode
from run_gr_hm_ppo_untouched_confirmation_final import actor_proposal
def main():
 cfg=json.loads((ROOT/'configs/gr_hm_ppo_complete_training_matrix.json').read_text(encoding='utf-8')); rows=json.loads((ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json').read_text(encoding='utf-8'))['scenarios'][:2]; p,*_=load_complete_policy(0,build_greedy_residual_observation_from_env(env(scenario(rows[0]))),cfg); p.load_state_dict(torch.load(ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_600.pt',map_location='cpu',weights_only=False)['policy_state_dict'],strict=True); p.eval(); out=[]
 for r in rows:
  ref=run_episode(r,p,'actor_only'); e=env(scenario(r)); acts=[]
  while not e.done and e.step_count<80:
   o=build_greedy_residual_observation_from_env(e); available=bool(o.gate_mask[INTERVENE]) and any(o.residual_flat_action_mask); a=int(o.greedy_flat_action_index) if not available else int(actor_proposal(p,o)['flat_action_index']); acts.append(a); e.step(a)
  ref_acts=[int(x['executed']['index']) for x in ref['trace']]; out.append({'scenario_id':r['scenario_id'],'reference_actions':ref_acts,'diagnostic_protocol_actions':acts,'same_actions':ref_acts==acts,'reference_steps':len(ref_acts),'diagnostic_steps':len(acts),'reference_J':ref['final_J'],'diagnostic_J':e.final_result().get('final_J')})
 (ROOT/'results/p3_c20_counterfactual_full/protocol_consistency.json').write_text(json.dumps({'formal_test_accessed':False,'results':out},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__': main()

