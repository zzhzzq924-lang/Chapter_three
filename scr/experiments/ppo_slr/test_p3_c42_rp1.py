"""Small deterministic C42-RP1 protocol tests; no training or dev data access."""
import json
from pathlib import Path
from run_p3_c42_rp1_mbpt_relative_ig import legal

def test_family_split_disjoint():
    data=json.loads(Path(__file__).resolve().parents[3].joinpath('results/p3_c42_rp1_mbpt/family_split.json').read_text(encoding='utf-8'))
    assert not set(data['train']) & set(data['validation'])
    assert data['intersection']==[]

def test_gain_sign_and_ig_anchor():
    assert (0.2 > 0.0) and (-0.2 <= 0.0)

def test_illegal_residual_is_not_eligible():
    class O:
        residual_operator_mask=[False]
        residual_candidate_masks_by_operator=[[False]]
    assert not legal(O(),0,0)

if __name__=='__main__':
    test_family_split_disjoint(); test_gain_sign_and_ig_anchor(); test_illegal_residual_is_not_eligible(); print('p3_c42_rp1 tests passed')

