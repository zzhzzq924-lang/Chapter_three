"""Compare 40- and 80-decision caps on the fixed MK07-MK08 dev set.

This is an IG-only environment audit.  It does not train or load an Actor/Gate.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "scr" / "experiments" / "ppo_slr"
sys.path[:0] = [str(ROOT / "scr"), str(HERE)]

from candidate_move_generator import count_remaining_completion_ops, count_remaining_decision_ops
from greedy_residual_observation import build_greedy_residual_observation_from_env
from run_p3_c11_v1_preservation import env, scenario

DEV = ROOT / "results" / "p3_c15_formal_composite_actor_training" / "manifests" / "p3_c15_dev_manifest.json"
OUT = ROOT / "results" / "p3_c22_step_limit_80_comparison"
CAPS = (40, 80)


def run_one(row: dict, cap: int) -> dict:
    started = time.perf_counter()
    e = env(scenario(row), max_repair_steps=cap)
    actions = []
    while not e.done and e.step_count < cap:
        obs = build_greedy_residual_observation_from_env(e)
        action = int(obs.greedy_flat_action_index)
        action_type = str(getattr(e.get_candidate_actions()[action], "action_type", ""))
        actions.append({"index": action, "type": action_type})
        e.step(action)
    pre_final_remaining = count_remaining_decision_ops(e.context)
    pre_final_completion = count_remaining_completion_ops(e.context)
    final = e.final_result()
    elapsed = time.perf_counter() - started
    return {
        "scenario_id": row["scenario_id"],
        "scenario_mode": row.get("scenario_mode"),
        "base_instance": row.get("base_instance"),
        "cap": cap,
        "steps": int(e.step_count),
        "truncated": bool(final.get("truncated", False)),
        "stop_reason": e.stop_reason,
        "remaining_ops_before_finalization": int(pre_final_remaining),
        "completion_ops_before_finalization": int(pre_final_completion),
        "deterministic_completion_ops": int(pre_final_remaining + pre_final_completion),
        "remaining_ops_after_finalization": int(final.get("remaining_ops", 0) or 0),
        "final_J": final.get("final_J"),
        "feasible": bool(final.get("feasible", False)),
        "finalization_mode": final.get("finalization_mode"),
        "runtime_seconds": elapsed,
        "trace": actions,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads(DEV.read_text(encoding="utf-8"))["scenarios"]
    limit = int(os.environ.get("P3_C22_MAX_SCENARIOS", "0") or 0)
    if limit:
        rows = rows[:limit]
    all_rows = []
    for row in rows:
        for cap in CAPS:
            print(f"[p3-c22] {row['scenario_id']} cap={cap}", flush=True)
            all_rows.append(run_one(row, cap))

    by_key = {(x["scenario_id"], x["cap"]): x for x in all_rows}
    prefix_checks = []
    for row in rows:
        a = by_key[(row["scenario_id"], 40)]["trace"]
        b = by_key[(row["scenario_id"], 80)]["trace"]
        prefix_checks.append({
            "scenario_id": row["scenario_id"],
            "prefix_40_actions_identical": a == b[: len(a)],
            "steps_40": len(a),
            "steps_80": len(b),
        })

    summary = {}
    for cap in CAPS:
        subset = [x for x in all_rows if x["cap"] == cap]
        by_mode = {}
        for mode in sorted({x["scenario_mode"] for x in subset}):
            m = [x for x in subset if x["scenario_mode"] == mode]
            js = [float(x["final_J"]) for x in m if x["final_J"] is not None]
            by_mode[mode] = {
                "scenarios": len(m),
                "truncated": sum(x["truncated"] for x in m),
                "feasible_rate": sum(x["feasible"] for x in m) / max(len(m), 1),
                "mean_steps": sum(x["steps"] for x in m) / max(len(m), 1),
                "mean_remaining_ops_before_finalization": sum(x["remaining_ops_before_finalization"] for x in m) / max(len(m), 1),
                "mean_deterministic_completion_ops": sum(x["deterministic_completion_ops"] for x in m) / max(len(m), 1),
                "mean_final_J": sum(js) / max(len(js), 1),
                "mean_runtime_seconds": sum(x["runtime_seconds"] for x in m) / max(len(m), 1),
            }
        summary[str(cap)] = {
            "scenarios": len(subset),
            "truncated": sum(x["truncated"] for x in subset),
            "feasible_rate": sum(x["feasible"] for x in subset) / max(len(subset), 1),
            "by_mode": by_mode,
        }

    (OUT / "step_limit_comparison.json").write_text(json.dumps({"schema": "p3_c22_step_limit_comparison_v1", "formal_test_accessed": False, "caps": list(CAPS), "results": all_rows, "prefix_checks": prefix_checks, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "step_limit_comparison.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        fields = [k for k in all_rows[0] if k != "trace"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row[k] for k in fields})
    (OUT / "prefix_action_checks.json").write_text(json.dumps(prefix_checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

