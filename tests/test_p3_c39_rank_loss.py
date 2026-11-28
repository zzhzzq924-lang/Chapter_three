import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT/'scr'),str(ROOT/'scr/experiments/ppo_slr')]
from run_p3_c35_operator_candidate_reward_joint_fix import load_scenarios,TRAIN_MANIFEST,make_policy,collect_rank_pairs
from greedy_residual_rank_loss import compute_operator_value_rank_loss,compute_candidate_value_rank_loss
def test_operator_filters_same_operator_and_candidate_keeps_it():
 pairs,_=collect_rank_pairs(load_scenarios(TRAIN_MANIFEST),max_events=16); p=make_policy(seed=735)
 op=compute_operator_value_rank_loss(p,pairs); cand=compute_candidate_value_rank_loss(p,pairs)
 assert op['pair_count']==sum(int(x[1])!=int(x[3]) for x in pairs)
 assert cand['pair_count']==sum(int(x[1])==int(x[3]) and int(x[2])!=int(x[4]) for x in pairs)
 assert op['loss_tensor'] is not None and cand['loss_tensor'] is not None
def test_operator_rank_updates_trainable_layers_only():
 pairs,_=collect_rank_pairs(load_scenarios(TRAIN_MANIFEST),max_events=8); p=make_policy(seed=735)
 before={n:x.detach().clone() for n,x in p.named_parameters() if n.startswith(('global_encoder','gate_scorer'))}; opt=torch.optim.Adam(p.parameters(),lr=1e-4); loss=compute_operator_value_rank_loss(p,pairs)['loss_tensor']; opt.zero_grad(); loss.backward(); opt.step()
 assert max(float(torch.max(torch.abs(x.detach()-before[n])).item()) for n,x in p.named_parameters() if n in before)==0.0

