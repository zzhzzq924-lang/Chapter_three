import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(ROOT/'scr'),str(ROOT/'scr/experiments/ppo_slr')]
from run_p3_c51_rp1_mbpt_module_ablation import policy_decision, THRESHOLD

def test_policy_threshold_and_roles():
    assert policy_decision('A0_FULL',True,.49,'frozen_c48_ppo')['accept'] is False
    assert policy_decision('A0_FULL',True,.51,'frozen_c48_ppo')['accept'] is True
    assert policy_decision('A1_WO_GRAPH',True,.49,'frozen_c48_ppo')['accept'] is False
    assert policy_decision('A4_WO_RESERVATION',True,.51,'frozen_c48_ppo')['accept'] is True
    assert policy_decision('A5_WO_PPO',True,.49,'supervised_only')['accept'] is False
    assert policy_decision('A5_WO_PPO',True,.51,'supervised_only')['accept'] is True

def test_no_mask_rejects_every_policy():
    for group in ('A0_FULL','A1_WO_GRAPH','A3_WO_POLICY','A4_WO_RESERVATION','A5_WO_PPO'):
        assert policy_decision(group,False,None,'none')['accept'] is False

def test_policy_removed_does_not_call_model():
    assert policy_decision('A3_WO_POLICY',True,.49,'none')['accept'] is True
    assert policy_decision('A3_WO_POLICY',True,.51,'none')['accept'] is True

if __name__=='__main__':
    test_policy_threshold_and_roles(); test_no_mask_rejects_every_policy(); test_policy_removed_does_not_call_model(); print('P3-C51-RP1 unit tests passed')

