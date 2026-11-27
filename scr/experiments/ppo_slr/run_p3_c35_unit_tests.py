"""Focused P3-C35 tests: reward signs and cross-operator gradient path."""
import json, sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from relative_ig_reward import clipped_relative_gain, terminal_quality_reward
from greedy_residual_rank_loss import cross_operator_pairwise_rank_loss

class DummyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.operator_scorer=torch.nn.Parameter(torch.tensor([0.0])); self.candidate_scorer=torch.nn.Parameter(torch.tensor([0.0]))
    def evaluate_action_logprob_tensor(self, observation, gate_id, operator_id, candidate_id):
        lp=self.operator_scorer*(float(operator_id)+0.5)+self.candidate_scorer*(float(candidate_id)+0.25)
        z=lp*0.0
        return {'new_operator_logprob':lp,'new_candidate_logprob':z}

def main():
    assert clipped_relative_gain(10,8)>0 and clipped_relative_gain(8,10)<0 and clipped_relative_gain(10,10)==0
    assert terminal_quality_reward(10,8,True,True,False)>0
    assert terminal_quality_reward(10,12,True,True,False)<0
    assert terminal_quality_reward(10,8,True,True,True)==0
    p=DummyPolicy(); pairs=[(object(),1,1,0,0,1.0)]; before=p.operator_scorer.item(); out=cross_operator_pairwise_rank_loss(p,pairs); out['loss_tensor'].backward(); grad=p.operator_scorer.grad.item();
    assert grad < 0, f'beneficial operator must receive positive log-prob direction, got {grad}'
    payload={'reward_sign_tests':'passed','rank_loss_finite':True,'operator_gradient_direction':'passed','operator_gradient':grad,'candidate_gradient':p.candidate_scorer.grad.item()}
    out_path=ROOT/'results/p3_c35_operator_candidate_reward_joint_fix'; out_path.mkdir(parents=True,exist_ok=True); (out_path/'unit_test_results.json').write_text(json.dumps(payload,indent=2),encoding='utf-8'); print(json.dumps(payload))
if __name__=='__main__': main()

