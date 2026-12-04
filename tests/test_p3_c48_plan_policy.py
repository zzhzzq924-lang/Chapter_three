import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scr'),str(ROOT/'scr/experiments/ppo_slr')]
from run_p3_c48_mbpt_plan_policy_training import PlanPolicy, feat

def test_plan_policy_forward_shape():
    import torch
    m=PlanPolicy(); y=m(torch.zeros((3,7)))
    assert tuple(y.shape)==(3,)

def test_training_artifacts_have_frozen_manifest():
    p=ROOT/'results/p3_c48_mbpt_plan_policy/checkpoint_manifest.json'
    d=json.loads(p.read_text(encoding='utf8'))
    assert len(d['sha256'])==64 and d['seed']==4848


