"""P3-C36 real-network gradient and reward-alignment tests."""
import json, math
from pathlib import Path
import torch
from run_p3_c35_operator_candidate_reward_joint_fix import make_policy, load_scenarios, collect_rank_pairs, TRAIN_MANIFEST
from greedy_residual_rank_loss import joint_residual_logprob_tensor, rank_pretrain_step
from relative_ig_reward import clipped_relative_gain

ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'results/p3_c36_effective_alt_training'; OUT.mkdir(parents=True,exist_ok=True)

def snap(p, prefix): return {n:x.detach().clone() for n,x in p.named_parameters() if n.startswith(prefix)}
def delta(p,b): return max((float(torch.max(torch.abs(x.detach()-b[n])).item()) for n,x in p.named_parameters() if n in b),default=0.0)

def main():
    policy=make_policy(735); pairs,meta=collect_rank_pairs(load_scenarios(TRAIN_MANIFEST), max_events=32)
    same=[x for x in pairs if x[1]==x[3]]
    cross=[x for x in pairs if x[1]!=x[3]]
    if not same: raise RuntimeError('no same-operator ALT candidate pair was found in bounded train sample')
    pair=same[0]; obs,bop,bcan,hop,hcan,w=pair
    before_diff=float((joint_residual_logprob_tensor(policy,obs,bop,bcan)-joint_residual_logprob_tensor(policy,obs,hop,hcan)).item())
    op_before=snap(policy,'operator_scorer'); can_before=snap(policy,'candidate_scorer'); frozen_g=snap(policy,'global_encoder'); frozen_gate=snap(policy,'gate_scorer')
    opt=torch.optim.Adam([x for x in policy.parameters() if x.requires_grad],lr=1e-3); step=rank_pretrain_step(policy,opt,[pair]); after_diff=float((joint_residual_logprob_tensor(policy,obs,bop,bcan)-joint_residual_logprob_tensor(policy,obs,hop,hcan)).item())
    cross_before=cross_after=None; cross_step=None
    if cross:
        cp=cross[0]; cross_before=float((joint_residual_logprob_tensor(policy,cp[0],cp[1],cp[2])-joint_residual_logprob_tensor(policy,cp[0],cp[3],cp[4])).item()); cross_step=rank_pretrain_step(policy,opt,[cp]); cross_after=float((joint_residual_logprob_tensor(policy,cp[0],cp[1],cp[2])-joint_residual_logprob_tensor(policy,cp[0],cp[3],cp[4])).item())
    expected=clipped_relative_gain(3.579,0.183); payload={'pair_count':len(pairs),'same_operator_pair_count':len(same),'cross_operator_pair_count':len(cross),'logp_diff_before':before_diff,'logp_diff_after':after_diff,'logp_diff_improved':after_diff>before_diff,'cross_operator_logp_diff_before':cross_before,'cross_operator_logp_diff_after':cross_after,'cross_operator_improved':cross_after>cross_before if cross else None,'operator_parameter_delta':delta(policy,op_before),'candidate_parameter_delta':delta(policy,can_before),'global_encoder_delta':delta(policy,frozen_g),'gate_scorer_delta':delta(policy,frozen_gate),'candidate_gradient_norm':step['candidate_gradient_norm'],'operator_gradient_norm':cross_step['operator_gradient_norm'] if cross else step['operator_gradient_norm'],'expected_gain_example':expected,'expected_reward_example':0.25*expected,'rank_step':step,'cross_rank_step':cross_step,'formal_test_accessed':False}
    if not payload['logp_diff_improved'] or payload['candidate_gradient_norm']<=0 or payload['candidate_parameter_delta']<=0 or (cross and not payload['cross_operator_improved']): raise AssertionError(payload)
    (OUT/'real_network_gradient_tests.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(payload,ensure_ascii=False))
if __name__=='__main__': main()

