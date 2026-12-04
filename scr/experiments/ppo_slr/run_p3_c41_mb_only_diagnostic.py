"""Trace known MB-only degradation with same-state candidate J values."""
import json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_hierarchical_policy_network_v2 import GreedyResidualHierarchicalPolicyNetworkV2
from greedy_residual_action_space import INTERVENE
from greedy_candidate_oracle import evaluate_candidate
OUT=ROOT/'results/p3_c41_effective_learning'
def make(label):
 if label=='V1':
  p=pipe.make_policy(735); p.load_state_dict(torch.load(OUT/'B_V1_corrected.pt',map_location='cpu',weights_only=False)['policy_state_dict']); return p
 tr=pipe.load_scenarios(pipe.TRAIN_MANIFEST); e=pipe.make_env(tr[0]); o=build_greedy_residual_observation_from_env(e)
 p=GreedyResidualHierarchicalPolicyNetworkV2(len(o.global_features),len(o.operator_features[0]),len(o.candidate_feature_names),len(o.gate_features),hidden_dim=64,seed=735,gate_accept_prior=.65)
 p.load_state_dict(torch.load(OUT/'D_V2_corrected.pt',map_location='cpu',weights_only=False)['policy_state_dict']); return p
def run(label):
 sc=[s for s in pipe.load_scenarios(pipe.DEV_MANIFEST) if s.scenario_id.endswith('MB_only')][0]; e=pipe.make_env(sc,max_steps=80); p=make(label); rows=[]
 while not e.done and e.step_count<80:
  o=build_greedy_residual_observation_from_env(e); d=p.forward_observation(o,deterministic=True,forced_gate_id=INTERVENE if any(o.residual_flat_action_mask) else None); cands=e.get_candidate_actions(); vals=[]
  for i,m in enumerate(cands):
   if i==o.greedy_flat_action_index: continue
   mm,_,err=evaluate_candidate(e.context,m,e.objective_weights)
   if mm is not None: vals.append({'flat':i,'action_type':m.action_type,'target_machine':m.target_machine,'J':mm['J'],'error':err})
  rows.append({'step':e.step_count,'ig_flat':o.greedy_flat_action_index,'chosen_flat':d.flat_action_index,'chosen_operator':d.selected_operator_name,'chosen_candidate':d.candidate_id,'operator_probs':d.operator_probs,'candidate_probs':d.candidate_probs,'candidate_rows':vals}); e.step(int(d.flat_action_index))
 final=e.final_result(); return {'model':label,'scenario_id':sc.scenario_id,'final_J':final.get('final_J',final.get('J')),'feasible':final.get('feasible'),'steps':e.step_count,'rows':rows}
def main():
 out=[run('V1'),run('V2')]; (OUT/'mb_only_degradation_diagnostic.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'formal_test_accessed':False,'models':len(out)},ensure_ascii=False))
if __name__=='__main__': main()

