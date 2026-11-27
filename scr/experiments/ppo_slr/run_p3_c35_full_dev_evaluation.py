"""Evaluate the frozen P3-C35 A/B/C checkpoints on all MK07--MK08 dev rows."""
import json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from run_p3_c35_operator_candidate_reward_joint_fix import load_scenarios, make_env, evaluate, OUT, START
from greedy_residual_hierarchical_policy_network import GreedyResidualHierarchicalPolicyNetwork
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE

DEV=ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json'

def load_model(path):
    scenarios=load_scenarios(DEV); e=make_env(scenarios[0]); o=build_greedy_residual_observation_from_env(e)
    p=GreedyResidualHierarchicalPolicyNetwork(len(o.global_features),len(o.operator_features[0]),len(o.candidate_feature_names),len(o.gate_features),hidden_dim=64,seed=735,gate_accept_prior=.65)
    ck=torch.load(path,map_location='cpu',weights_only=False)['policy_state_dict']; p.load_state_dict(ck,strict=True); p.eval(); return p

def main():
    scenarios=load_scenarios(DEV); all_rows=[]
    for label in ('A_legacy','B_rank_legacy','C_rank_relative_ig'):
        p=load_model(OUT/f'{label}_update_10.pt'); all_rows.extend(evaluate(p,scenarios,label))
    (OUT/'full_dev_results.json').write_text(json.dumps(all_rows,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'formal_test_accessed':False,'rows':len(all_rows),'scenarios':len(scenarios)},ensure_ascii=False))
if __name__=='__main__': main()

