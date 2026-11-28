"""C40: verify proxy Local/ALT labels with explicit copied-context continuation.

Development/train events only.  The proxy is the existing evaluate_candidate
right-shift completion; the verification path applies the move to an isolated
context, runs the same completion protocol, and independently checks feasibility.
"""
from __future__ import annotations
import copy, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "scr" / "experiments" / "ppo_slr"
sys.path[:0] = [str(ROOT / "scr"), str(HERE)]

import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from candidate_move_generator import apply_repair_move, context_schedule
from greedy_candidate_oracle import (
    complete_remaining_by_right_shift,
    evaluate_candidate,
    evaluate_repair_metrics,
    objective_value,
    schedule_feasibility_errors,
)
from greedy_residual_observation import build_greedy_residual_observation_from_env

OUT = ROOT / "results" / "p3_c40_continuation_verification"
OUT.mkdir(parents=True, exist_ok=True)


def explicit_verify(env, move):
    """Run a candidate on a copied context and independently validate its schedule."""
    base = env.context
    simulated, error = apply_repair_move(base, move)
    if error:
        return {"verified": False, "error": error}
    completed, complete_error = complete_remaining_by_right_shift(simulated)
    if complete_error:
        return {"verified": False, "error": complete_error}
    schedule = context_schedule(completed)
    metrics = evaluate_repair_metrics(base.original_schedule, schedule)
    metrics["J"] = objective_value(metrics, env.objective_weights)
    errors = schedule_feasibility_errors(schedule, base.event, base.instance)
    return {
        "verified": not errors,
        "feasibility_errors": errors,
        "J_verified": float(metrics["J"]),
        "metrics_verified": metrics,
        "schedule_size": len(schedule),
    }


def main():
    scenarios = pipe.load_scenarios(pipe.TRAIN_MANIFEST)
    rows = []
    t0 = time.perf_counter()
    for scenario in scenarios[:150]:
        env = pipe.make_env(scenario, max_steps=80)
        for phase in range(3):
            if env.done:
                break
            obs = build_greedy_residual_observation_from_env(env)
            candidates = env.get_candidate_actions()
            ig_idx = int(obs.greedy_flat_action_index)
            ig_move = candidates[ig_idx] if 0 <= ig_idx < len(candidates) else None
            ig_proxy, _, ig_error = (evaluate_candidate(env.context, ig_move, env.objective_weights)
                                     if ig_move is not None else (None, None, "invalid IG index"))
            ig_j = None if ig_proxy is None else float(ig_proxy.get("J"))
            selected = []
            for idx, move in enumerate(candidates):
                if idx == ig_idx or move.action_type not in {"ALT_MACHINE_INSERT", "LOCAL_REINSERT"}:
                    continue
                # Keep the audit bounded while covering both operators and all
                # target machines that are actually exposed by the generator.
                selected.append((idx, move))
            # deterministic cap: at most 8 per operator, preserving generator order
            bounded = []
            per = {"ALT_MACHINE_INSERT": 0, "LOCAL_REINSERT": 0}
            for item in selected:
                typ = item[1].action_type
                if per[typ] < 8:
                    bounded.append(item); per[typ] += 1
            for idx, move in bounded:
                proxy, _, proxy_error = evaluate_candidate(env.context, move, env.objective_weights)
                verified = explicit_verify(env, move)
                row = {
                    "scenario_id": scenario.scenario_id,
                    "scenario_mode": scenario.metadata.get("scenario_mode", scenario.metadata.get("mode", "")),
                    "state_step": phase,
                    "candidate_index": idx,
                    "action_type": move.action_type,
                    "target_machine": int(move.target_machine),
                    "ig_index": ig_idx,
                    "ig_action_type": getattr(ig_move, "action_type", None),
                    "ig_proxy_J": ig_j,
                    "ig_proxy_error": ig_error,
                    "proxy_error": proxy_error,
                    "proxy_J": None if proxy is None else float(proxy.get("J")),
                    **verified,
                }
                if proxy is not None and verified.get("J_verified") is not None:
                    row["proxy_verified_delta"] = float(proxy["J"] - verified["J_verified"])
                    row["proxy_label"] = ("beneficial" if ig_j is not None and proxy["J"] < ig_j - 1e-9
                                           else "harmful" if ig_j is not None and proxy["J"] > ig_j + 1e-9
                                           else "equal")
                    row["verified_label"] = ("beneficial" if ig_j is not None and row["J_verified"] < ig_j - 1e-9
                                              else "harmful" if ig_j is not None and row["J_verified"] > ig_j + 1e-9
                                              else "equal")
                rows.append(row)
            # Advance only the real environment along the deterministic IG path.
            env.step(ig_idx)
    valid = [r for r in rows if r.get("verified") and r.get("proxy_J") is not None]
    agreement = sum(
        1 for r in valid
        if abs(float(r["proxy_J"]) - float(r["J_verified"])) <= 1e-9
    ) / len(valid) if valid else None
    summary = {
        "formal_test_accessed": False,
        "scenario_count": len(scenarios[:150]),
        "records": len(rows),
        "verified_records": len(valid),
        "verification_agreement_rate": agreement,
        "beneficial_verified_count": sum(1 for r in valid if r.get("verified_label") == "beneficial"),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (OUT / "continuation_records.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "continuation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

