"""Evaluate C36 checkpoints on the complete MK07--MK08 development manifest.

This is actor-only diagnostic evaluation; it never reads MK09--MK10 and does
not train or alter any checkpoint.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / 'scr' / 'experiments' / 'ppo_slr'
sys.path[:0] = [str(ROOT/'scr'), str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe

OUT = ROOT / 'results' / 'p3_c36_effective_alt_training'

def main():
    scenarios = pipe.load_scenarios(pipe.DEV_MANIFEST)
    rows = []
    for label in ('A_legacy', 'B_rank_legacy', 'C_rank_relative_ig'):
        ck = OUT / f'{label}_update_10.pt'
        p = pipe.make_policy(seed=735)
        payload = torch.load(ck, map_location='cpu', weights_only=False)
        p.load_state_dict(payload['policy_state_dict'], strict=True)
        rows.extend(pipe.evaluate(p, scenarios, label))
    (OUT/'full_dev_results.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'formal_test_accessed': False, 'scenario_count': len(scenarios), 'row_count': len(rows)}, ensure_ascii=False))

if __name__ == '__main__':
    main()

