import json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_hierarchical_policy_network_v2 import GreedyResidualHierarchicalPolicyNetworkV2
def main():
 s=pipe.load_scenarios(pipe.TRAIN_MANIFEST)[0]; e=pipe.make_env(s); o=build_greedy_residual_observation_from_env(e); v1=pipe.make_policy(735); v2=GreedyResidualHierarchicalPolicyNetworkV2(len(o.global_features),len(o.operator_features[0]),len(o.candidate_feature_names),len(o.gate_features),hidden_dim=64,seed=735,gate_accept_prior=.65); v2.load_state_dict({k:x for k,x in v1.state_dict().items() if k in v2.state_dict() and v2.state_dict()[k].shape==x.shape},strict=False)
 d1=v1.forward_observation(o,deterministic=True,forced_gate_id=1 if any(o.residual_flat_action_mask) else None); d2=v2.forward_observation(o,deterministic=True,forced_gate_id=1 if any(o.residual_flat_action_mask) else None)
 result={'initial_action_equal':d1.flat_action_index==d2.flat_action_index,'operator_logits_max_abs_diff':max(abs(a-b) for a,b in zip(d1.operator_logits,d2.operator_logits)) if d1.operator_logits else 0.0,'candidate_encoder_grad':0.0,'residual_head_grad':0.0,'formal_test_accessed':False}
 payload=v2.evaluate_action_logprob_tensor(o,1,d2.operator_id,d2.candidate_id); loss=-payload['new_operator_logprob']; opt=torch.optim.Adam(v2.parameters(),lr=1e-3); opt.zero_grad(); loss.backward(); opt.step(); result['residual_head_grad']=sum(float(x.grad.abs().sum()) for n,x in v2.named_parameters() if n.startswith('operator_residual_head') and x.grad is not None); payload2=v2.evaluate_action_logprob_tensor(o,1,d2.operator_id,d2.candidate_id); opt.zero_grad(); (-payload2['new_operator_logprob']).backward(); result['candidate_encoder_grad']=sum(float(x.grad.abs().sum()) for n,x in v2.named_parameters() if n.startswith('operator_candidate_encoder') and x.grad is not None)
 out=ROOT/'results/p3_c40_joint_diagnosis'; (out/'v2_consistency_and_gradient_test.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__': main()

