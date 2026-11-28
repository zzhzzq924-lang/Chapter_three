"""Independent, model-free residual acceptance gate for C41.

This is a causal online acceptance mechanism, not the historical Risk Gate.
It compares two isolated branches with the same deterministic IG continuation.
"""
import copy
import json
import math
import hashlib
import time
from pathlib import Path
from typing import Any, Dict

from greedy_residual_observation import build_greedy_residual_observation_from_env


class RelativeIGAcceptanceGate:
    def __init__(self, epsilon: float = 1.0e-6, max_steps: int | None = None,
                 mode: str = "G0", gain_threshold: float | None = None):
        self.epsilon = float(epsilon)
        self.max_steps = max_steps
        self.mode = str(mode).upper()
        if self.mode not in {"G0", "G1", "G2", "G3"}:
            raise ValueError(f"unknown gate mode: {mode}")
        self.gain_threshold = None if gain_threshold is None else float(gain_threshold)

    @staticmethod
    def _valid_explicit_completion(final: Dict[str, Any], env: Any) -> bool:
        return bool(
            env.done
            and not final.get("truncated", False)
            and final.get("feasible", False)
            and final.get("final_feasible_by_constraints", False)
        )

    def _run_branch(self, environment: Any, first_action: int) -> Dict[str, Any]:
        branch = copy.deepcopy(environment)
        actions = []
        try:
            branch.step(int(first_action))
            actions.append(int(first_action))
            limit = int(self.max_steps or branch.max_repair_steps)
            while not branch.done and branch.step_count < limit:
                obs = build_greedy_residual_observation_from_env(branch)
                ig = int(obs.greedy_flat_action_index)
                branch.step(ig)
                actions.append(ig)
            final = branch.final_result()
            return {
                "J": final.get("final_J", final.get("J")),
                "feasible": bool(final.get("feasible")),
                "done": bool(branch.done),
                "truncated": bool(final.get("truncated")),
                "repair_complete": bool(final.get("repair_complete")),
                "stop_reason": final.get("stop_reason"),
                "steps": branch.step_count,
                "remaining_decision_ops": final.get("remaining_ops"),
                "remaining_completion_ops": final.get("remaining_completion_ops"),
                "finalization_mode": final.get("finalization_mode"),
                "final_feasible_by_constraints": bool(final.get("final_feasible_by_constraints")),
                "explicit_valid": self._valid_explicit_completion(final, branch),
                "actions": actions,
                "error": None,
            }
        except Exception as exc:  # branch failure must reject, never fall back silently
            return {
                "J": None, "feasible": False, "done": False, "truncated": False,
                "repair_complete": False, "stop_reason": "branch_exception", "steps": len(actions),
                "remaining_decision_ops": None, "remaining_completion_ops": None,
                "finalization_mode": None, "final_feasible_by_constraints": False,
                "explicit_valid": False, "actions": actions, "error": repr(exc),
            }

    def decide(self, environment: Any, ig_action: int, residual_action: int) -> Dict[str, Any]:
        started = time.perf_counter()
        ig_action = int(ig_action)
        residual_action = int(residual_action)
        if ig_action == residual_action:
            return {
                "accept": False, "executed_action": ig_action, "reason": "same_action",
                "ig_reference_J": None, "residual_reference_J": None, "predicted_gain": 0.0,
                "evaluation_time": time.perf_counter() - started, "ig_branch": None,
                "residual_branch": None, "extra_branch_steps": 0,
            }
        ig_branch = self._run_branch(environment, ig_action)
        residual_branch = self._run_branch(environment, residual_action)
        ig_j, residual_j = ig_branch.get("J"), residual_branch.get("J")
        gain = None if ig_j is None or residual_j is None else float(ig_j) - float(residual_j)
        reason = "reject_branch_not_explicitly_feasible"
        accept = False
        ig_explicit = bool(ig_branch.get("explicit_valid"))
        residual_explicit = bool(residual_branch.get("explicit_valid"))
        ig_truncated = bool(ig_branch.get("truncated"))
        residual_truncated = bool(residual_branch.get("truncated"))
        completion_advantage = (
            self.mode != "G0" and ig_truncated and residual_explicit and not residual_truncated
        )
        if completion_advantage:
            accept, reason = True, "accept_completion_advantage"
        elif not ig_explicit or not residual_explicit:
            if ig_truncated and residual_truncated:
                reason = "reject_both_truncated"
            elif residual_truncated:
                reason = "reject_residual_truncated"
            else:
                reason = "reject_branch_not_explicitly_feasible"
        elif gain is None:
            reason = "reject_missing_J"
        elif gain <= self.epsilon:
            reason = "reject_nonpositive_gain"
        elif self.mode in {"G2", "G3"} and self.gain_threshold is not None:
            gain_normalized = gain / (1.0 + abs(float(ig_j)))
            if gain_normalized >= self.gain_threshold:
                accept, reason = True, "accept_positive_gain_above_threshold"
            else:
                reason = "reject_below_gain_threshold"
        else:
            accept, reason = True, "accept_positive_gain"
        return {
            "accept": accept,
            "executed_action": residual_action if accept else ig_action,
            "reason": reason,
            "ig_reference_J": ig_j,
            "residual_reference_J": residual_j,
            "predicted_gain": gain,
            "gain_normalized": None if gain is None or ig_j is None else gain / (1.0 + abs(float(ig_j))),
            "completion_advantage": completion_advantage,
            "gate_mode": self.mode,
            "gain_threshold": self.gain_threshold,
            "evaluation_time": time.perf_counter() - started,
            "ig_branch": ig_branch,
            "residual_branch": residual_branch,
            "extra_branch_steps": int(ig_branch.get("steps", 0)) + int(residual_branch.get("steps", 0)),
        }


def calibrate_gain_thresholds(value_table_path: str | Path, train_fraction: float = 0.8) -> Dict[str, Any]:
    """Calibrate G2/G3 thresholds from MK01--MK06 training value tables only.

    Families, not rows, are split first.  The returned thresholds are frozen
    normalized gains; no development/test data is read by this function.
    """
    rows = json.loads(Path(value_table_path).read_text(encoding="utf-8"))
    families = sorted({str(r.get("family_id", r.get("scenario_id"))) for r in rows})
    cut = max(1, min(len(families) - 1, int(math.floor(len(families) * float(train_fraction)))))
    train_families = set(families[:cut])
    gains = []
    for row in rows:
        if str(row.get("family_id", row.get("scenario_id"))) not in train_families:
            continue
        ig_j = row.get("ig_J")
        if ig_j is None:
            continue
        for c in row.get("candidates", []):
            if not c.get("feasible") or c.get("J") is None:
                continue
            gain = float(ig_j) - float(c["J"])
            normalized = gain / (1.0 + abs(float(ig_j)))
            if normalized > 1.0e-6:
                gains.append(normalized)
    if not gains:
        raise ValueError("no positive training gains available for percentile calibration")
    gains.sort()
    def quantile(q: float) -> float:
        pos = (len(gains) - 1) * q
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        if lo == hi:
            return float(gains[lo])
        return float(gains[lo] + (gains[hi] - gains[lo]) * (pos - lo))
    return {
        "source": str(value_table_path), "train_fraction": train_fraction,
        "family_count": len(families), "train_family_count": len(train_families),
        "positive_gain_count": len(gains), "threshold_top10": quantile(0.90),
        "threshold_top5": quantile(0.95), "max_gain": max(gains),
    }


def load_frozen_thresholds(path: str | Path, actor_hash: str, mode: str) -> Dict[str, Any]:
    """Load a calibration artifact and fail closed for G2/G3."""
    mode = str(mode).upper()
    if mode not in {"G2", "G3"}:
        return {"mode": mode, "threshold": None}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"missing frozen calibration: {p}")
    raw = p.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if data.get("actor_hash") not in {None, actor_hash}:
        raise ValueError("calibration Actor hash mismatch")
    source = data.get("source_path")
    if data.get("source_sha256") and source and Path(source).exists():
        actual = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        if actual != data["source_sha256"]:
            raise ValueError("calibration source hash mismatch")
    key = "threshold_top10" if mode == "G2" else "threshold_top5"
    threshold = data.get(key)
    if not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
        raise ValueError(f"invalid frozen threshold for {mode}")
    return {"mode": mode, "threshold": float(threshold), "calibration_sha256": hashlib.sha256(raw).hexdigest()}

