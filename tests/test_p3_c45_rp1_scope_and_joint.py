"""C45-RP1 smoke/invariant checks (no formal test data)."""
import json
from pathlib import Path

def test_rp1_result_invariants():
    p=Path("results/p3_c45_rp1_mbpt_joint_search/episode_results.jsonl")
    rows=[json.loads(x) for x in p.read_text(encoding="utf8").splitlines()]
    assert len(rows)==20
    assert {r["model"] for r in rows}=={"IG","C45_RP1"}
    assert all(r.get("formal_test_accessed") is False for r in rows)
    assert all(r.get("feasible") for r in rows)
    assert all(not r.get("truncated") for r in rows)

def test_multistep_plans_were_generated():
    rows=[json.loads(x) for x in Path("results/p3_c45_rp1_mbpt_joint_search/episode_results.jsonl").read_text(encoding="utf8").splitlines() if '"C45_RP1"' in x]
    lengths=[]
    for r in rows:
        for d in r.get("decision_logs",[]): lengths += [int(k) for k in d.get("plan_lengths",{})]
    assert any(x>=2 for x in lengths)

