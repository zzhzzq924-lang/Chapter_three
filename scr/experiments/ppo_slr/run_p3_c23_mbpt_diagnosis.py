"""80-step MB+PT candidate counterfactual and hierarchy-logit diagnosis."""
from __future__ import annotations
import csv, json, os, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "scr" / "experiments" / "ppo_slr"
sys.path[:0] = [str(ROOT / "scr"), str(HERE)]
import run_p3_c19_actor_quality_diagnosis as c20
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
from run_p3_c11_v1_preservation import env, scenario
from run_p3_c14_mature_restoration import load_complete_policy, sha256_file

DEV = ROOT / "results" / "p3_c15_formal_composite_actor_training" / "manifests" / "p3_c15_dev_manifest.json"
ACTOR = ROOT / "results" / "p3_c16_150_event_full_gr_hm_ppo" / "actor_training_600" / "seed_0" / "checkpoints" / "policy_update_600.pt"
CONFIG = ROOT / "configs" / "gr_hm_ppo_complete_training_matrix.json"
OUT = ROOT / "results" / "p3_c23_mbpt_diagnosis"
CAP = 80


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in json.loads(DEV.read_text(encoding="utf-8"))["scenarios"] if r.get("scenario_mode") == "MB+PT"]
    start = int(os.environ.get("P3_C23_START_INDEX", "0") or 0)
    limit = int(os.environ.get("P3_C23_LIMIT", "0") or 0)
    rows = rows[start: start + limit if limit else None]
    probe = build_greedy_residual_observation_from_env(env(scenario(rows[0]), max_repair_steps=CAP))
    policy, *_ = load_complete_policy(0, probe, json.loads(CONFIG.read_text(encoding="utf-8")))
    policy.load_state_dict(torch.load(ACTOR, map_location="cpu", weights_only=False)["policy_state_dict"], strict=True)
    policy.eval()
    state_rows, candidate_rows = [], []
    started = time.perf_counter()
    state_jsonl = OUT / "mbpt_state_rows.jsonl"
    candidate_jsonl = OUT / "mbpt_candidate_rows.jsonl"
    if start == 0:
        state_jsonl.unlink(missing_ok=True); candidate_jsonl.unlink(missing_ok=True)
    for ri, row in enumerate(rows, 1):
        print(f"[p3-c23] {ri}/{len(rows)} {row['scenario_id']}", flush=True)
        e = env(scenario(row), max_repair_steps=CAP)
        step = 0
        while not e.done and step < CAP:
            obs = build_greedy_residual_observation_from_env(e)
            actions = e.get_candidate_actions(); mask = list(e.get_action_mask())
            legal = [i for i, v in enumerate(mask) if int(v)]
            ig = int(obs.greedy_flat_action_index)
            decision = policy.forward_observation(obs, deterministic=True, forced_gate_id=INTERVENE if any(obs.residual_flat_action_mask) else None)
            actor = int(decision.flat_action_index)
            branch_results = []
            for i in legal:
                branch_results.append(c20.evaluate_branch(e, i))
            valid = [x for x in branch_results if x["valid"] and np.isfinite(x["final_J"])]
            igrec = next((x for x in branch_results if x["index"] == ig), None)
            best = min(valid, key=lambda x: x["final_J"]) if valid else None
            actorrec = next((x for x in branch_results if x["index"] == actor), None)
            state_rows.append({
                "scenario_id": row["scenario_id"], "scenario_mode": row.get("scenario_mode"), "coupling_label": row.get("coupling_label"), "step": step,
                "legal_count": len(legal), "ig_action": ig, "actor_action": actor, "best_action": best["index"] if best else None,
                "ig_J": igrec["final_J"] if igrec else None, "actor_J": actorrec["final_J"] if actorrec else None, "best_J": best["final_J"] if best else None,
                "best_gain_vs_ig": (igrec["final_J"] - best["final_J"]) if igrec and best and igrec["valid"] else None,
                "actor_gain_vs_ig": (igrec["final_J"] - actorrec["final_J"]) if igrec and actorrec and igrec["valid"] and actorrec["valid"] else None,
                "operator_id": int(getattr(decision, "operator_id", -1)), "candidate_id": int(getattr(decision, "candidate_id", -1)),
                "operator_logits": list(getattr(decision, "masked_operator_logits", [])), "operator_probs": list(getattr(decision, "operator_probs", [])),
                "candidate_logits": list(getattr(decision, "masked_candidate_logits", [])), "candidate_probs": list(getattr(decision, "candidate_probs", [])),
                "candidate_action_types": [str(getattr(a, "action_type", "")) for a in actions],
                "candidate_target_machines": [int(getattr(a, "target_machine", -1)) for a in actions],
                "truncated_candidates": sum(bool(x["truncated"]) for x in branch_results),
            })
            for x in branch_results:
                candidate_rows.append({"scenario_id": row["scenario_id"], "scenario_mode": row.get("scenario_mode"), "coupling_label": row.get("coupling_label"), "step": step, "index": x["index"], "J": x["final_J"], "valid": x["valid"], "truncated": x["truncated"], "feasible": x["feasible"], "is_ig": x["index"] == ig, "is_actor": x["index"] == actor, "is_best": bool(best and x["index"] == best["index"])})
            e.step(ig); step += 1
        with state_jsonl.open("a", encoding="utf-8") as fh:
            for x in state_rows:
                if x["scenario_id"] == row["scenario_id"]: fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        with candidate_jsonl.open("a", encoding="utf-8") as fh:
            for x in candidate_rows:
                if x["scenario_id"] == row["scenario_id"]: fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        state_rows = [x for x in state_rows if x["scenario_id"] != row["scenario_id"]]
        candidate_rows = [x for x in candidate_rows if x["scenario_id"] != row["scenario_id"]]
    state_rows = [json.loads(x) for x in state_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
    candidate_rows = [json.loads(x) for x in candidate_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
    (OUT / "mbpt_state_diagnosis.json").write_text(json.dumps({"schema": "p3_c23_mbpt_80_diagnosis_v1", "decision_cap": CAP, "actor_sha256": sha256_file(ACTOR), "formal_test_accessed": False, "states": state_rows, "elapsed_seconds": time.perf_counter() - started}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / "mbpt_candidate_results.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(candidate_rows[0])); w.writeheader(); w.writerows(candidate_rows)
    with (OUT / "mbpt_state_summary.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[k for k in state_rows[0] if k not in {"operator_logits", "operator_probs", "candidate_logits", "candidate_probs", "candidate_action_types", "candidate_target_machines"}]); w.writeheader(); w.writerows([{k:v for k,v in x.items() if k in w.fieldnames} for x in state_rows])
    print(json.dumps({"states": len(state_rows), "candidates": len(candidate_rows), "elapsed_seconds": time.perf_counter() - started}, ensure_ascii=False))


if __name__ == "__main__": main()

