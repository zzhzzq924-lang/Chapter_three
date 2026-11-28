"""Independent, model-free residual acceptance gate for C41.

This is a causal online acceptance mechanism, not the historical Risk Gate.
It compares two isolated branches with the same deterministic IG continuation.
"""
import copy
import time
from typing import Any, Dict

from greedy_residual_observation import build_greedy_residual_observation_from_env


class RelativeIGAcceptanceGate:
    def __init__(self, epsilon: float = 1.0e-6, max_steps: int | None = None):
        self.epsilon = float(epsilon)
        self.max_steps = max_steps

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
        if not ig_branch.get("explicit_valid") or not residual_branch.get("explicit_valid"):
            reason = "reject_branch_not_explicitly_feasible"
        elif gain is None:
            reason = "reject_missing_J"
        elif gain <= self.epsilon:
            reason = "reject_nonpositive_gain"
        else:
            accept, reason = True, "accept_positive_gain"
        return {
            "accept": accept,
            "executed_action": residual_action if accept else ig_action,
            "reason": reason,
            "ig_reference_J": ig_j,
            "residual_reference_J": residual_j,
            "predicted_gain": gain,
            "evaluation_time": time.perf_counter() - started,
            "ig_branch": ig_branch,
            "residual_branch": residual_branch,
            "extra_branch_steps": int(ig_branch.get("steps", 0)) + int(residual_branch.get("steps", 0)),
        }

