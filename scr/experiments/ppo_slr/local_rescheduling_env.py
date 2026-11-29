import copy
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from candidate_move_generator import (
    STOP,
    RepairContext,
    RepairMove,
    apply_repair_move,
    build_move_at_start,
    build_initial_repair_context,
    context_schedule,
    context_key_consistency_errors,
    count_remaining_completion_ops,
    count_remaining_decision_ops,
    generate_candidate_moves,
    next_repair_key,
)
from disturbance import (
    find_affected_operations,
    find_frozen_operations,
    find_reschedulable_operations,
)
from greedy_candidate_oracle import (
    DEFAULT_OBJECTIVE_WEIGHTS,
    complete_remaining_by_right_shift,
    evaluate_candidate,
    evaluate_repair_metrics,
    objective_value,
    schedule_feasibility_errors,
)
from hierarchical_action_space import (
    HierarchicalActionView,
    build_hierarchical_action_view,
)
from hierarchical_observation import (
    LEGACY_CANDIDATE_FEATURE_MODE,
    LIGHTWEIGHT_CANDIDATE_FEATURE_MODE,
    HierarchicalObservation,
    build_hierarchical_observation,
)
from interrupted_operation_model import (
    classify_operations_for_breakdown_rescheduling,
    operation_ids_from_keys,
)
from processing_time_disturbance import classify_processing_time_extension, build_execution_overlay
from composite_disturbance import classify_composite_event, get_mb_event, get_pt_event, is_composite_event, validate_composite_event
from local_reinsert_expansion_config import DEFAULT_LOCAL_REINSERT_EXPANSION_CONFIG
from local_repair_feasibility_guard import (
    flatten_guard_diagnostics,
    run_local_repair_feasibility_checks,
)
from reward_component_logger import compute_reward_components_for_logging
from reward_expression_variants import (
    RewardExpressionScale,
    compute_component_sum_dense_reward,
)
from immediate_greedy import IG_LEXICOGRAPHIC, select_immediate_greedy_from_env
from truncation_diagnostics import (
    diagnose_truncation_case,
    should_treat_final_result_as_feasible,
)
from twin_state import TwinState


ILLEGAL_ACTION_PENALTY = -10.0
TRUNCATED_PENALTY = -5.0
NO_CANDIDATE_PENALTY = -5.0
SUCCESS_REWARD = 1.0
INVALID_OBJECTIVE = 1.0e9
LEGACY_CANDIDATE_EVALUATION_MODE = "legacy_rollout"
IMMEDIATE_CANDIDATE_EVALUATION_MODE = "immediate_only"


class LocalReschedulingEnv:
    def __init__(
        self,
        instance: Dict,
        original_schedule: Sequence[Dict],
        disturbance_event: Dict,
        affected_operations: Optional[Sequence[Dict]] = None,
        frozen_operations: Optional[Sequence[Dict]] = None,
        adjustable_operations: Optional[Sequence[Dict]] = None,
        objective_weights: Optional[Dict] = None,
        top_k: int = 32,
        max_steps: int = 80,
        illegal_action_penalty: float = ILLEGAL_ACTION_PENALTY,
        truncated_penalty: float = TRUNCATED_PENALTY,
        no_candidate_penalty: float = NO_CANDIDATE_PENALTY,
        success_reward: float = SUCCESS_REWARD,
        scenario_id: str = "",
        reward_mode: str = "legacy",
        counterfactual_reward_scale: float = 0.25,
        reward_expression_scale: Optional[Dict[str, Any]] = None,
        enable_local_reinsert_expansion: bool = DEFAULT_LOCAL_REINSERT_EXPANSION_CONFIG.enable_local_reinsert_expansion,
        local_reinsert_expansion_mode: str = DEFAULT_LOCAL_REINSERT_EXPANSION_CONFIG.expansion_mode,
        local_reinsert_top_k_per_operation: int = DEFAULT_LOCAL_REINSERT_EXPANSION_CONFIG.top_k_per_operation,
        local_reinsert_candidate_cap_per_step: int = DEFAULT_LOCAL_REINSERT_EXPANSION_CONFIG.candidate_cap_per_step,
        local_reinsert_candidate_cap_per_operator: int = DEFAULT_LOCAL_REINSERT_EXPANSION_CONFIG.candidate_cap_per_operator,
        candidate_evaluation_mode: str = LEGACY_CANDIDATE_EVALUATION_MODE,
        candidate_feature_mode: Optional[str] = None,
        enable_cost_instrumentation: bool = True,
        dynamic_scope_enabled: bool = False,
        max_repair_steps: Optional[int] = None,
        multi_operation_candidate_mode: bool = False,
    ):
        self.instance = copy.deepcopy(instance)
        self.original_schedule = copy.deepcopy(list(original_schedule))
        self.disturbance_event = copy.deepcopy(disturbance_event)
        self.initial_affected_operations = copy.deepcopy(list(affected_operations)) if affected_operations is not None else None
        self.initial_frozen_operations = copy.deepcopy(list(frozen_operations)) if frozen_operations is not None else None
        self.initial_adjustable_operations = copy.deepcopy(list(adjustable_operations)) if adjustable_operations is not None else None
        self.objective_weights = {**DEFAULT_OBJECTIVE_WEIGHTS, **(objective_weights or {})}
        self.top_k = top_k
        # Explicit episode decision cap; max_steps remains a compatibility alias.
        self.max_repair_steps = int(max_steps if max_repair_steps is None else max_repair_steps)
        if self.max_repair_steps <= 0:
            raise ValueError("max_repair_steps must be positive")
        self.max_steps = self.max_repair_steps
        self.illegal_action_penalty = illegal_action_penalty
        self.truncated_penalty = truncated_penalty
        self.no_candidate_penalty = no_candidate_penalty
        self.success_reward = success_reward
        self.scenario_id = str(scenario_id or self.disturbance_event.get("scenario_id", ""))
        self.reward_mode = str(reward_mode or "legacy")
        self.counterfactual_reward_scale = float(counterfactual_reward_scale)
        if self.counterfactual_reward_scale < 0.0:
            raise ValueError("counterfactual_reward_scale must be non-negative")
        self._ig_reference_J: Optional[float] = None
        self.reward_expression_scale = self._resolve_reward_expression_scale(reward_expression_scale)
        self.enable_local_reinsert_expansion = bool(enable_local_reinsert_expansion)
        self.local_reinsert_expansion_mode = str(local_reinsert_expansion_mode or "topk_feasible_insertion_slots")
        self.local_reinsert_top_k_per_operation = int(local_reinsert_top_k_per_operation)
        self.local_reinsert_candidate_cap_per_step = int(local_reinsert_candidate_cap_per_step)
        self.local_reinsert_candidate_cap_per_operator = int(local_reinsert_candidate_cap_per_operator)
        self.candidate_evaluation_mode = str(candidate_evaluation_mode or LEGACY_CANDIDATE_EVALUATION_MODE)
        if self.candidate_evaluation_mode not in {
            LEGACY_CANDIDATE_EVALUATION_MODE,
            IMMEDIATE_CANDIDATE_EVALUATION_MODE,
        }:
            raise ValueError(f"unsupported candidate_evaluation_mode: {self.candidate_evaluation_mode}")
        if candidate_feature_mode is None:
            candidate_feature_mode = (
                LIGHTWEIGHT_CANDIDATE_FEATURE_MODE
                if self.candidate_evaluation_mode == IMMEDIATE_CANDIDATE_EVALUATION_MODE
                else LEGACY_CANDIDATE_FEATURE_MODE
            )
        self.candidate_feature_mode = str(candidate_feature_mode)
        if (
            self.candidate_evaluation_mode == IMMEDIATE_CANDIDATE_EVALUATION_MODE
            and self.candidate_feature_mode != LIGHTWEIGHT_CANDIDATE_FEATURE_MODE
        ):
            raise ValueError(
                "immediate_only requires candidate_feature_mode=lightweight_v1; "
                "rollout features must not be silently zero-filled"
            )
        self.enable_cost_instrumentation = bool(enable_cost_instrumentation)
        self.dynamic_scope_enabled = bool(dynamic_scope_enabled)
        self.multi_operation_candidate_mode = bool(multi_operation_candidate_mode)
        # Opt-in C47-RP2 exact plan execution.  None keeps the mature path
        # byte-for-byte compatible with historical IG/PPO calls.
        self.solver_plan_mode = False
        self.solver_plan = None
        self.solver_plan_placement_log = []
        self.reset_state()

    def reset_state(self) -> None:
        self.context: Optional[RepairContext] = None
        self.twin_state: Optional[TwinState] = None
        self.hierarchical_action_view: Optional[HierarchicalActionView] = None
        self.hierarchical_observation: Optional[HierarchicalObservation] = None
        self.candidate_actions: List[RepairMove] = []
        self.action_mask: List[int] = []
        self.candidate_invalid_reasons: Dict[int, str] = {}
        self.affected_operations: List[Dict] = []
        self.frozen_operations: List[Dict] = []
        self.adjustable_operations: List[Dict] = []
        self.legacy_affected_operations: List[Dict] = []
        self.legacy_frozen_operations: List[Dict] = []
        self.legacy_adjustable_operations: List[Dict] = []
        self.operation_classification: Dict[str, Any] = {}
        self.scope_expansion_log: List[Dict[str, Any]] = []
        self.solver_plan_placement_log = []
        self.current_metrics: Optional[Dict] = None
        self.current_J: Optional[float] = None
        self.objective_error: Optional[str] = None
        self.done = False
        self.stop_reason = ""
        self.step_count = 0
        self.illegal_action_count = 0
        self.truncated = False
        self.no_candidate_failure = False
        self.cumulative_reward = 0.0
        self.cost_metrics: Dict[str, Any] = {
            "time_unit": "seconds", "generated_candidate_count": 0,
            "legal_candidate_count": 0, "candidate_generation_time": 0.0,
            "last_candidate_generation_time": 0.0, "mask_build_time": 0.0,
            "last_mask_build_time": 0.0, "immediate_score_evaluation_count": 0,
            "immediate_score_time": 0.0, "rollout_candidate_evaluation_count": 0,
            "rollout_candidate_score_time": 0.0,
            "right_shift_completion_count_for_candidate_ranking": 0,
            "right_shift_completion_move_count": 0, "candidate_apply_count": 0,
            "candidate_evaluation_error_count": 0,
            "state_objective_snapshot_completion_count": 0,
            "objective_snapshot_time": 0.0, "last_objective_snapshot_time": 0.0,
            "candidate_annotation_rollout_count": 0,
            "candidate_annotation_duplicate_count": 0,
            "environment_transition_time": 0.0, "last_environment_transition_time": 0.0,
        }

    def enable_solver_plan(self, plan: Dict[str, Any]) -> None:
        """Enable the opt-in C47-RP2 reservation-aware execution mode."""
        self.solver_plan_mode = True
        self.solver_plan = copy.deepcopy(plan)
        self.solver_plan_placement_log = []
        if self.context is not None and not self.done:
            self._refresh_candidates()
            self._build_twin_state()

    def _solver_plan_placements(self) -> Dict[Tuple[int, int], Dict[str, Any]]:
        if not self.solver_plan:
            return {}
        return {
            (int(x["job_id"]), int(x["op_id"])): x
            for x in self.solver_plan.get("placements", [])
        }

    def _apply_solver_plan_placement(self, key: Tuple[int, int]) -> Optional[str]:
        """Apply one exact placement through the normal RepairContext path."""
        if self.context is None:
            return "missing_context"
        if key in self.context.completed_keys:
            return None
        placements = self._solver_plan_placements()
        target = placements.get(tuple(key))
        if target is None:
            return f"plan_missing_key:{key}"
        old = next((x for x in self.original_schedule if (int(x["job_id"]), int(x["op_id"])) == tuple(key)), None)
        if old is None:
            return f"original_missing_key:{key}"
        machine = int(target["machine_id"])
        start = int(target["start_time"])
        end = int(target["end_time"])
        proc = end - start
        if proc <= 0:
            return f"non_positive_plan_duration:{key}"
        prev = self.context.repaired_map.get((int(key[0]), int(key[1]) - 1))
        earliest = int(prev["end_time"]) if prev is not None else 0
        if start < earliest:
            return f"plan_precedence_violation:{key}"
        action_type = "ALT_MACHINE_INSERT" if machine != int(old["machine_id"]) else (
            "KEEP_RIGHT_SHIFT" if start >= int(old["start_time"]) else "LOCAL_REINSERT"
        )
        move = build_move_at_start(self.context, old, machine, proc, start, earliest, action_type)
        if int(move.target_machine) != machine or int(move.insertion_start) != start or int(move.insertion_end) != end:
            return f"plan_exact_move_mismatch:{key}"
        original_remaining = list(self.context.remaining_keys)
        if tuple(key) not in self.context.remaining_keys:
            self.context.remaining_keys.append(tuple(key))
            if tuple(key) not in self.context.scope_keys:
                self.context.scope_keys.add(tuple(key))
        next_context, error = apply_repair_move(self.context, move)
        if error:
            self.context.remaining_keys = original_remaining
            return f"plan_apply_error:{key}:{error}"
        self.context = next_context
        self.scope_expansion_log = self.context.scope_expansion_log
        self.solver_plan_placement_log.append({"key": list(key), "machine": machine, "start": start, "end": end, "action_type": action_type})
        return None

    def _complete_solver_plan_until_decision_ready(self) -> Optional[str]:
        if self.context is None:
            return None
        placements = self._solver_plan_placements()
        guard = len(placements) + 1
        for _ in range(guard):
            decision_key = next_repair_key(self.context)
            if decision_key is None:
                return None
            if not self._predecessor_ready(decision_key):
                pred = (int(decision_key[0]), int(decision_key[1]) - 1)
                support = pred if pred in placements and pred not in self.context.completed_keys else None
                if support is None:
                    return f"plan_no_ready_support:{decision_key}"
                error = self._ensure_solver_plan_ready(support, set())
                if error:
                    return error
                continue
            target = placements.get(tuple(decision_key))
            if target is None:
                return f"plan_missing_decision:{decision_key}"
            # Preserve plan reservations that must precede this decision on
            # its target machine.  They are support placements, not policy
            # actions, and are applied only when their own predecessor is ready.
            same_machine = [
                (k, p) for k, p in placements.items()
                if k != tuple(decision_key) and k not in self.context.completed_keys
                and int(p["machine_id"]) == int(target["machine_id"])
                and int(p["start_time"]) < int(target["start_time"])
            ]
            if same_machine:
                if same_machine:
                    support = min(same_machine, key=lambda x: (int(x[1]["start_time"]), x[0][0], x[0][1]))[0]
                    error = self._ensure_solver_plan_ready(support, set())
                    if error:
                        return error
                    continue
            return None
        return "plan_support_guard_exceeded"

    def _ensure_solver_plan_ready(self, key: Tuple[int, int], visiting: set) -> Optional[str]:
        if self.context is None or key in self.context.completed_keys:
            return None
        if tuple(key) in visiting:
            return f"plan_precedence_cycle:{key}"
        visiting.add(tuple(key))
        pred = (int(key[0]), int(key[1]) - 1)
        if int(key[1]) > 1 and pred not in self.context.completed_keys:
            placements = self._solver_plan_placements()
            if pred not in placements:
                return f"plan_missing_predecessor:{key}"
            error = self._ensure_solver_plan_ready(pred, visiting)
            if error:
                return error
        return self._apply_solver_plan_placement(tuple(key))

    def _complete_solver_plan_all(self) -> Tuple[RepairContext, Optional[str]]:
        if self.context is None:
            return self.context, "missing_context"
        placements = self._solver_plan_placements()
        guard = len(placements) + 1
        for _ in range(guard):
            pending = [k for k in placements if k not in self.context.completed_keys]
            if not pending:
                return self.context, None
            ready = []
            for key in pending:
                pred = (int(key[0]), int(key[1]) - 1)
                if int(key[1]) <= 1 or pred in self.context.completed_keys:
                    ready.append(key)
            if not ready:
                return self.context, "plan_no_topological_ready_key"
            key = min(ready, key=lambda k: (int(placements[k]["start_time"]), k[0], k[1]))
            error = self._apply_solver_plan_placement(key)
            if error:
                return self.context, error
        return self.context, "plan_completion_guard_exceeded"

    def reset(
        self,
        affected_operations: Optional[Sequence[Dict]] = None,
        frozen_operations: Optional[Sequence[Dict]] = None,
        adjustable_operations: Optional[Sequence[Dict]] = None,
    ) -> TwinState:
        self.reset_state()
        if is_composite_event(self.disturbance_event):
            validate_composite_event(self.disturbance_event)
        self.affected_operations, self.frozen_operations, self.adjustable_operations = self._resolve_operation_sets(
            affected_operations=affected_operations,
            frozen_operations=frozen_operations,
            adjustable_operations=adjustable_operations,
        )
        context_frozen_operations = self.frozen_operations
        locked_keys = None
        if is_composite_event(self.disturbance_event):
            pt_event = get_pt_event(self.disturbance_event)
            _, source_map = build_execution_overlay(self.original_schedule, pt_event)
            source_key = tuple(int(x) for x in pt_event["source_operation_key"])
            context_frozen_operations = [
                copy.deepcopy(source_map[source_key]) if (int(op["job_id"]), int(op["op_id"])) == source_key else copy.deepcopy(op)
                for op in self.frozen_operations
            ]
            locked_keys = {source_key}
        self.context = build_initial_repair_context(
            instance=self.instance,
            original_schedule=self.original_schedule,
            frozen_ops=context_frozen_operations,
            reschedulable_ops=self.adjustable_operations,
            event=self.disturbance_event,
            locked_keys=locked_keys or ({tuple(int(x) for x in self.disturbance_event["source_operation_key"])} if self.disturbance_event.get("type") == "processing_time_extension" else None),
            dynamic_scope_enabled=self.dynamic_scope_enabled,
        )
        self.scope_expansion_log = self.context.scope_expansion_log
        support_error = (
            self._complete_solver_plan_until_decision_ready()
            if self.solver_plan_mode
            else self._complete_support_operations_until_next_decision_ready()
        )
        self.current_metrics, self.current_J, self.objective_error = self._objective_snapshot(self.context)
        if support_error:
            self.objective_error = support_error
        self._refresh_candidates()
        self._build_twin_state()
        if self.reward_mode in ("relative_ig_quality_reward", "relative_ig_quality_reward_v2"):
            self._ig_reference_J = self._compute_ig_reference_J()
        return self.get_twin_state()

    def get_twin_state(self) -> TwinState:
        if self.twin_state is None:
            raise RuntimeError("environment has not been reset")
        return self.twin_state

    def get_candidate_actions(self) -> List[RepairMove]:
        return copy.deepcopy(self.candidate_actions)

    def get_action_mask(self) -> List[int]:
        return list(self.action_mask)

    def get_hierarchical_action_view(self) -> HierarchicalActionView:
        if self.hierarchical_action_view is None:
            raise RuntimeError("environment has not been reset")
        return copy.deepcopy(self.hierarchical_action_view)

    def get_operator_mask(self) -> List[int]:
        return self.get_hierarchical_action_view().operator_mask

    def get_candidate_mask(self, operator_id: int) -> List[int]:
        view = self.get_hierarchical_action_view()
        if operator_id < 0 or operator_id >= len(view.operators):
            raise IndexError(f"operator_id out of range: {operator_id}")
        return list(view.candidate_masks_by_operator.get(operator_id, []))

    def get_hierarchical_observation(self) -> HierarchicalObservation:
        if self.hierarchical_observation is None:
            raise RuntimeError("environment has not been reset")
        return copy.deepcopy(self.hierarchical_observation)

    def step_hierarchical(self, operator_id: int, candidate_id: int) -> Tuple[TwinState, float, bool, Dict[str, Any]]:
        transition_start = time.perf_counter()
        if self.context is None or self.twin_state is None or self.hierarchical_action_view is None:
            raise RuntimeError("environment has not been reset")
        if self.done:
            self._record_environment_transition(transition_start)
            return self.get_twin_state(), 0.0, True, self._info(extra={"already_done": True})

        illegal_reason = self._hierarchical_illegal_action_reason(operator_id, candidate_id)
        if illegal_reason:
            self.done = True
            self.stop_reason = f"illegal_hierarchical_action:{illegal_reason}"
            self.illegal_action_count += 1
            reward = self.illegal_action_penalty
            self.cumulative_reward += reward
            self._record_environment_transition(transition_start)
            return self.get_twin_state(), reward, True, self._info(extra={
                "illegal": True,
                "illegal_reason": illegal_reason,
                "operator_id": operator_id,
                "candidate_id": candidate_id,
                "previous_J": self.current_J,
                "current_J": self.current_J,
                "raw_reward": reward,
            })

        flat_action_index = self.hierarchical_action_view.to_flat_index(operator_id, candidate_id)
        return self.step(flat_action_index)

    def step(self, action_index: int) -> Tuple[TwinState, float, bool, Dict[str, Any]]:
        transition_start = time.perf_counter()
        if self.context is None or self.twin_state is None:
            raise RuntimeError("environment has not been reset")
        if self.done:
            self._record_environment_transition(transition_start)
            return self.get_twin_state(), 0.0, True, self._info(extra={"already_done": True})

        previous_J = self.current_J if self.current_J is not None else INVALID_OBJECTIVE
        illegal_reason = self._illegal_action_reason(action_index)
        if illegal_reason:
            self.done = True
            self.stop_reason = f"illegal_action:{illegal_reason}"
            self.illegal_action_count += 1
            reward = self.illegal_action_penalty
            self.cumulative_reward += reward
            self._record_environment_transition(transition_start)
            return self.get_twin_state(), reward, True, self._info(extra={
                "illegal": True,
                "illegal_reason": illegal_reason,
                "action_id": action_index,
                "previous_J": previous_J,
                "current_J": previous_J,
                "raw_reward": reward,
                "legacy_raw_reward": reward,
                "reward_mode": self.reward_mode,
                "reward_mode_applied": "legacy_safety_override",
                "reward_mode_fallback_to_legacy": "yes",
            })

        selected = self.candidate_actions[action_index]
        safety_penalty = 0.0
        cf_snapshot = self._counterfactual_gain(action_index)
        next_context, apply_error = apply_repair_move(self.context, selected)
        if apply_error:
            self.done = True
            self.stop_reason = f"apply_error:{apply_error}"
            self.illegal_action_count += 1
            reward = self.illegal_action_penalty
            self.cumulative_reward += reward
            self._record_environment_transition(transition_start)
            return self.get_twin_state(), reward, True, self._info(extra={
                "illegal": True,
                "apply_error": apply_error,
                "selected_action": self._move_debug(selected),
                "action_id": action_index,
                "previous_J": previous_J,
                "current_J": previous_J,
                "raw_reward": reward,
                "legacy_raw_reward": reward,
                "reward_mode": self.reward_mode,
                "reward_mode_applied": "legacy_safety_override",
                "reward_mode_fallback_to_legacy": "yes",
            })

        self.context = next_context
        self.scope_expansion_log = self.context.scope_expansion_log
        consistency_errors = context_key_consistency_errors(self.context)
        if consistency_errors:
            self.done = True
            self.stop_reason = "context_key_inconsistency:" + ";".join(consistency_errors)
            self.no_candidate_failure = True
        self.step_count += 1
        support_error = (
            self._complete_solver_plan_until_decision_ready()
            if self.solver_plan_mode
            else self._complete_support_operations_until_next_decision_ready()
        )
        self.current_metrics, self.current_J, self.objective_error = self._objective_snapshot(self.context)
        if consistency_errors:
            self.objective_error = self.stop_reason
        elif support_error:
            self.objective_error = support_error
        current_J = self.current_J if self.current_J is not None else INVALID_OBJECTIVE
        reward = previous_J - current_J

        remaining_ops = count_remaining_decision_ops(self.context)
        selected_stop = selected.action_type == STOP
        self._refresh_candidates()

        terminal_feasible = False
        if selected_stop and remaining_ops == 0:
            terminal_feasible = self._is_completed_schedule_feasible()
            self.done = True
            self.stop_reason = "stop_selected_legal"
        elif selected_stop:
            self.done = True
            self.stop_reason = "stop_selected_illegal"
            self.illegal_action_count += 1
            reward += self.illegal_action_penalty
            safety_penalty += self.illegal_action_penalty
        elif remaining_ops == 0:
            terminal_feasible = self._is_completed_schedule_feasible()
            self.done = True
            self.stop_reason = "repair_complete"
        elif consistency_errors:
            reward += self.no_candidate_penalty
            safety_penalty += self.no_candidate_penalty
        elif support_error:
            self.done = True
            self.no_candidate_failure = True
            self.stop_reason = f"support_completion_error:{support_error}"
            reward += self.no_candidate_penalty
            safety_penalty += self.no_candidate_penalty
        elif self.valid_action_count() <= 0:
            self.done = True
            self.no_candidate_failure = True
            self.stop_reason = "no_valid_candidate"
            reward += self.no_candidate_penalty
            safety_penalty += self.no_candidate_penalty
        elif self.step_count >= self.max_repair_steps:
            self.done = True
            self.truncated = True
            self.stop_reason = "max_steps_reached"
            reward += self.truncated_penalty
            safety_penalty += self.truncated_penalty

        if self.done and terminal_feasible and self.illegal_action_count == 0 and not self.truncated and self.reward_mode not in ("relative_ig_quality_reward", "relative_ig_quality_reward_v2"):
            reward += self.success_reward

        legacy_reward = reward
        reward, reward_mode_extra = self._apply_optional_reward_mode(
            legacy_reward=legacy_reward,
            previous_J=previous_J,
            current_J=current_J,
            selected=selected,
            action_index=action_index,
            cf_snapshot=cf_snapshot,
            safety_penalty=safety_penalty,
            terminal_feasible=terminal_feasible,
        )
        self.cumulative_reward += reward
        self._build_twin_state()
        info = self._info(extra={
            "illegal": False,
            "selected_action": self._move_debug(selected),
            "action_id": action_index,
            "previous_J": previous_J,
            "current_J": current_J,
            "raw_reward": reward,
            "legacy_raw_reward": legacy_reward,
            "objective_error": self.objective_error or "",
            **reward_mode_extra,
        })
        self._record_environment_transition(transition_start)
        return self.get_twin_state(), reward, self.done, info

    def _counterfactual_gain(self, action_index: int) -> Dict[str, Any]:
        """Same-state deterministic continuation gain relative to the IG move."""
        if self.reward_mode not in ("relative_ig_quality_reward", "relative_ig_quality_reward_v2") or self.context is None:
            return {"valid": False, "gain": None, "ig_J": None, "action_J": None, "reason": "reward_mode_disabled"}
        if not (0 <= int(action_index) < len(self.candidate_actions)):
            return {"valid": False, "gain": None, "ig_J": None, "action_J": None, "reason": "action_index_out_of_range"}
        try:
            ig_index = int(select_immediate_greedy_from_env(self, IG_LEXICOGRAPHIC).selected_flat_action)
            if int(action_index) == ig_index:
                return {"valid": True, "gain": 0.0, "ig_J": None, "action_J": None, "reason": "same_as_ig"}
            ig_metrics, _, ig_error = evaluate_candidate(self.context, self.candidate_actions[ig_index], self.objective_weights)
            res_metrics, _, res_error = evaluate_candidate(self.context, self.candidate_actions[int(action_index)], self.objective_weights)
            if ig_error or res_error or ig_metrics is None or res_metrics is None:
                return {"valid": False, "gain": None, "ig_J": None, "action_J": None, "reason": f"ig_error={ig_error};action_error={res_error}"}
            ig_j = float(ig_metrics.get("J", objective_value(ig_metrics, self.objective_weights)))
            res_j = float(res_metrics.get("J", objective_value(res_metrics, self.objective_weights)))
            if not (math.isfinite(ig_j) and math.isfinite(res_j)):
                return {"valid": False, "gain": None, "ig_J": ig_j, "action_J": res_j, "reason": "non_finite_J"}
            return {"valid": True, "gain": max(-1.0, min(1.0, (ig_j - res_j) / (1.0 + abs(ig_j)))), "ig_J": ig_j, "action_J": res_j, "reason": "evaluated"}
        except Exception as exc:
            return {"valid": False, "gain": None, "ig_J": None, "action_J": None, "reason": f"{type(exc).__name__}: {exc}"}

    def _compute_ig_reference_J(self) -> Optional[float]:
        """Run deterministic IG from reset on a private copy."""
        try:
            shadow = copy.deepcopy(self)
            shadow.reward_mode = "legacy"
            shadow._ig_reference_J = None
            for _ in range(int(shadow.max_repair_steps)):
                if shadow.done:
                    break
                selection = select_immediate_greedy_from_env(shadow, IG_LEXICOGRAPHIC)
                shadow.step(int(selection.selected_flat_action))
            result = shadow.final_result()
            if result.get("feasible") is not True or result.get("truncated") is True or shadow.done is not True:
                return None
            value = result.get("final_J", result.get("J"))
            return None if value is None else float(value)
        except Exception:
            return None

    def final_result(self) -> Dict[str, Any]:
        if self.context is None:
            raise RuntimeError("environment has not been reset")

        before_final_schedule = context_schedule(self.context)
        context_before_finalization = copy.deepcopy(self.context)
        before_final_guard = run_local_repair_feasibility_checks(
            original_schedule=self.original_schedule,
            repaired_schedule=before_final_schedule,
            disturbance_event=self.disturbance_event,
            instance=self.instance,
        )
        if self.solver_plan_mode:
            completed_context, complete_error = self._complete_solver_plan_all()
            finalization_mode = "solver_plan_reservation_exact"
        else:
            completed_context, complete_error = complete_remaining_by_right_shift(self.context)
            finalization_mode = "deterministic_right_shift_copy"
        repaired_schedule = context_schedule(completed_context)
        context_mutated_by_finalization = (
            context_schedule(self.context) != context_schedule(context_before_finalization)
            or self.context.remaining_keys != context_before_finalization.remaining_keys
            or self.context.completed_keys != context_before_finalization.completed_keys
        )
        metrics, metric_error = self._evaluate_metrics(repaired_schedule)
        after_final_guard = run_local_repair_feasibility_checks(
            original_schedule=self.original_schedule,
            repaired_schedule=repaired_schedule,
            disturbance_event=self.disturbance_event,
            instance=self.instance,
        )
        before_breakdown_count = int(
            before_final_guard.get("summary", {}).get("breakdown_window_violation_count", 0) or 0
        )
        after_breakdown_count = int(
            after_final_guard.get("summary", {}).get("breakdown_window_violation_count", 0) or 0
        )
        final_breakdown_violations = [
            error for error in after_final_guard.get("full_errors", [])
            if error.get("violation_type") == "breakdown_window_violation"
        ]
        feasibility_errors = []
        if not metric_error:
            feasibility_errors = schedule_feasibility_errors(
                repaired_schedule,
                self.disturbance_event,
                instance=self.instance,
            )
        if complete_error:
            feasibility_errors.append(f"complete_error:{complete_error}")
        if metric_error:
            feasibility_errors.append(f"metric_error:{metric_error}")

        final_J = objective_value(metrics, self.objective_weights) if metrics is not None else None
        remaining_ops = count_remaining_decision_ops(completed_context)
        remaining_completion_ops = count_remaining_completion_ops(completed_context)
        guard_diagnostics = flatten_guard_diagnostics("repair", after_final_guard)
        repair_error_count = int(guard_diagnostics.get("repair_error_count", 0) or 0)
        max_steps_reached = bool(self.truncated or self.stop_reason == "max_steps_reached")
        repair_complete = remaining_ops == 0 and remaining_completion_ops == 0
        constraint_probe = {
            "remaining_ops": remaining_ops,
            "remaining_completion_ops": remaining_completion_ops,
            "illegal": self.illegal_action_count,
            "repair_error_count": repair_error_count,
            "breakdown_window_violation_count": guard_diagnostics.get("breakdown_window_violation_count", 0),
            "schedule_incomplete_count": guard_diagnostics.get("schedule_incomplete_count", 0),
            "machine_overlap_count": guard_diagnostics.get("machine_overlap_count", 0),
            "precedence_violation_count": guard_diagnostics.get("precedence_violation_count", 0),
            "truncated": self.truncated,
            "max_steps_reached": max_steps_reached,
            "done": self.done,
            "explicit_episode_done": bool(self.done),
            "finalization_mode": finalization_mode,
            "finalization_mutated_context": bool(context_mutated_by_finalization),
            "finalization_is_not_a_policy_step": True,
            "termination_semantics": (
                "explicit_step_termination" if self.done else
                "feasible_completion_available_but_episode_not_terminated"
            ),
            "stop_reason": self.stop_reason,
        }
        final_feasible_by_constraints = (
            should_treat_final_result_as_feasible(constraint_probe)
            and not complete_error
            and not metric_error
            and not feasibility_errors
        )
        truncation_diagnostic = diagnose_truncation_case(
            {
                **constraint_probe,
                "feasible": final_feasible_by_constraints,
                "repair_error_types": guard_diagnostics.get("repair_error_types", []),
            }
        )
        truncation_reason = truncation_diagnostic["truncation_reason"]
        true_unfinished_truncation = truncation_reason == "max_steps_with_remaining_ops"
        final_feasible_by_episode_status = (
            self.illegal_action_count == 0
            and not self.no_candidate_failure
            and repair_complete
            and not complete_error
            and not metric_error
            and not true_unfinished_truncation
        )
        feasible = bool(final_feasible_by_constraints and final_feasible_by_episode_status)
        truncated_but_repair_complete = bool(
            self.truncated and repair_complete and final_feasible_by_constraints
        )

        return {
            "feasible": feasible,
            "final_feasible": feasible,
            "makespan_increase": metrics.get("makespan_increase") if metrics else None,
            "completion_delay_sum": metrics.get("completion_delay_sum") if metrics else None,
            "start_shift_sum": metrics.get("start_shift_sum") if metrics else None,
            "machine_change_count": metrics.get("machine_change_count") if metrics else None,
            "changed_ops_count": metrics.get("changed_ops_count") if metrics else None,
            "J": final_J,
            "final_J": final_J,
            "illegal": self.illegal_action_count,
            "invalid_action_count": self.illegal_action_count,
            "truncated": self.truncated,
            "max_steps_reached": max_steps_reached,
            "repair_complete": repair_complete,
            "final_feasible_by_constraints": final_feasible_by_constraints,
            "final_feasible_by_episode_status": final_feasible_by_episode_status,
            "truncation_reason": truncation_reason,
            "truncated_but_repair_complete": truncated_but_repair_complete,
            "steps": self.step_count,
            "remaining_ops": remaining_ops,
            "remaining_completion_ops": remaining_completion_ops,
            "valid_action_count": self.valid_action_count(),
            "done": self.done,
            "explicit_episode_done": bool(self.done),
            "finalization_mode": finalization_mode,
            "finalization_mutated_context": bool(context_mutated_by_finalization),
            "finalization_is_not_a_policy_step": True,
            "termination_semantics": (
                "explicit_step_termination" if self.done else
                "feasible_completion_available_but_episode_not_terminated"
            ),
            "stop_reason": self.stop_reason,
            "cumulative_reward": self.cumulative_reward,
            "operator_mask": self.get_operator_mask() if self.hierarchical_action_view is not None else [],
            "feasibility_errors": ";".join(feasibility_errors),
            "final_schedule_operation_count": len(repaired_schedule),
            "final_schedule": copy.deepcopy(repaired_schedule),
            "final_schedule_complete": copy.deepcopy(repaired_schedule),
            "original_schedule_operation_count": len(self.original_schedule),
            "before_final_breakdown_window_violation_count": before_breakdown_count,
            "after_final_breakdown_window_violation_count": after_breakdown_count,
            "final_breakdown_window_violations": final_breakdown_violations,
            "final_completion_introduced_breakdown_conflict": after_breakdown_count > before_breakdown_count,
            "final_completion_resolved_breakdown_conflict": after_breakdown_count < before_breakdown_count,
            **guard_diagnostics,
            **self._operation_classification_diagnostics(),
            "feasibility_guard_called": True,
            "mask_precheck_supported": "yes",
            "mask_precheck_reason": (
                "candidate breakdown-window precheck masks candidate actions whose target machine "
                "and insertion interval overlap the active machine breakdown window; full post-action "
                "and final diagnostics are still reported by the feasibility guard"
            ),
        }

    def valid_action_count(self) -> int:
        return sum(1 for value in self.action_mask if int(value) > 0)

    def get_cost_metrics(self) -> Dict[str, Any]:
        """Return an immutable snapshot of P1 cost counters and timers."""

        return copy.deepcopy(self.cost_metrics)

    def record_immediate_greedy_cost(self, evaluation_count: int, elapsed_seconds: float) -> None:
        if not self.enable_cost_instrumentation:
            return
        self.cost_metrics["immediate_score_evaluation_count"] += int(evaluation_count)
        self.cost_metrics["immediate_score_time"] += float(elapsed_seconds)

    def record_rollout_candidate_cost(
        self,
        elapsed_seconds: float,
        completion_move_count: int,
        error: bool = False,
        duplicate: bool = False,
    ) -> None:
        if not self.enable_cost_instrumentation:
            return
        self.cost_metrics["rollout_candidate_evaluation_count"] += 1
        self.cost_metrics["rollout_candidate_score_time"] += float(elapsed_seconds)
        self.cost_metrics["right_shift_completion_count_for_candidate_ranking"] += 1
        self.cost_metrics["right_shift_completion_move_count"] += int(completion_move_count)
        self.cost_metrics["candidate_apply_count"] += 1
        self.cost_metrics["candidate_evaluation_error_count"] += 1 if error else 0
        self.cost_metrics["candidate_annotation_duplicate_count"] += 1 if duplicate else 0

    def _resolve_operation_sets(
        self,
        affected_operations: Optional[Sequence[Dict]] = None,
        frozen_operations: Optional[Sequence[Dict]] = None,
        adjustable_operations: Optional[Sequence[Dict]] = None,
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        if is_composite_event(self.disturbance_event) and affected_operations is None and frozen_operations is None and adjustable_operations is None:
            self.operation_classification = classify_composite_event(self.original_schedule, self.disturbance_event)
            affected = copy.deepcopy(self.operation_classification["affected_operations"])
            frozen = copy.deepcopy(self.operation_classification["frozen_operations"])
            adjustable = copy.deepcopy(self.operation_classification["adjustable_operations"])
            self.legacy_affected_operations = copy.deepcopy(affected)
            self.legacy_frozen_operations = copy.deepcopy(frozen)
            self.legacy_adjustable_operations = copy.deepcopy(adjustable)
            return affected, frozen, adjustable
        affected = (
            copy.deepcopy(list(affected_operations))
            if affected_operations is not None
            else copy.deepcopy(self.initial_affected_operations)
            if self.initial_affected_operations is not None
            else find_affected_operations(self.original_schedule, self.disturbance_event)
        )
        frozen = (
            copy.deepcopy(list(frozen_operations))
            if frozen_operations is not None
            else copy.deepcopy(self.initial_frozen_operations)
            if self.initial_frozen_operations is not None
            else find_frozen_operations(self.original_schedule, self.disturbance_event["start_time"])
        )
        adjustable = (
            copy.deepcopy(list(adjustable_operations))
            if adjustable_operations is not None
            else copy.deepcopy(self.initial_adjustable_operations)
            if self.initial_adjustable_operations is not None
            else find_reschedulable_operations(affected, frozen)
        )
        self.legacy_affected_operations = copy.deepcopy(affected)
        self.legacy_frozen_operations = copy.deepcopy(frozen)
        self.legacy_adjustable_operations = copy.deepcopy(adjustable)

        if self.disturbance_event.get("type") == "processing_time_extension":
            self.operation_classification = classify_processing_time_extension(
                original_schedule=self.original_schedule,
                event=self.disturbance_event,
            )
        else:
            self.operation_classification = classify_operations_for_breakdown_rescheduling(
                original_schedule=self.original_schedule,
                disturbance_event=self.disturbance_event,
                detect_time=int(self.disturbance_event["start_time"]),
            )
        return (
            copy.deepcopy(self.operation_classification["affected_operations"]),
            copy.deepcopy(self.operation_classification["frozen_operations"]),
            copy.deepcopy(self.operation_classification["adjustable_operations"]),
        )

    def _refresh_candidates(self) -> None:
        if self.context is None:
            self.candidate_actions = []
            self.action_mask = []
            return
        generation_start = time.perf_counter()
        operation_keys = None
        if self.multi_operation_candidate_mode:
            # Only genuinely ready, unfinished, non-frozen operations enter
            # the expanded pool.  Future/not-ready operations remain graph
            # nodes for planning but cannot become primitive actions.
            ready = []
            for key in list(self.context.remaining_keys):
                if key in self.context.completed_keys or key in self.context.locked_keys:
                    continue
                if self._predecessor_ready(key):
                    ready.append(tuple(key))
            operation_keys = ready or None
        self.candidate_actions = generate_candidate_moves(
            schedule=context_schedule(self.context),
            disturbance_event=self.disturbance_event,
            repair_context=self.context,
            top_k=self.top_k,
            include_stop=True,
            enable_local_reinsert_expansion=self.enable_local_reinsert_expansion,
            local_reinsert_expansion_mode=self.local_reinsert_expansion_mode,
            local_reinsert_top_k_per_operation=self.local_reinsert_top_k_per_operation,
            local_reinsert_candidate_cap_per_step=self.local_reinsert_candidate_cap_per_step,
            local_reinsert_candidate_cap_per_operator=self.local_reinsert_candidate_cap_per_operator,
            operation_keys=operation_keys,
        )
        if self.enable_cost_instrumentation:
            generation_elapsed = time.perf_counter() - generation_start
            self.cost_metrics["candidate_generation_time"] += generation_elapsed
            self.cost_metrics["last_candidate_generation_time"] = generation_elapsed
            self.cost_metrics["generated_candidate_count"] += len(self.candidate_actions)
        mask_start = time.perf_counter()
        self.action_mask = []
        self.candidate_invalid_reasons = {}
        for index, move in enumerate(self.candidate_actions):
            invalid_reason = self._candidate_mask_invalid_reason(move)
            if invalid_reason:
                self.action_mask.append(0)
                self.candidate_invalid_reasons[index] = invalid_reason
                move.feasibility_reason = invalid_reason
                move.debug_info = dict(getattr(move, "debug_info", {}) or {})
                move.debug_info["invalid_reason"] = invalid_reason
            else:
                self.action_mask.append(1)
        if self.enable_cost_instrumentation:
            mask_elapsed = time.perf_counter() - mask_start
            self.cost_metrics["mask_build_time"] += mask_elapsed
            self.cost_metrics["last_mask_build_time"] = mask_elapsed
            self.cost_metrics["legal_candidate_count"] += self.valid_action_count()
        if self.candidate_evaluation_mode == LEGACY_CANDIDATE_EVALUATION_MODE:
            self._annotate_candidate_objective_features()
        self._refresh_hierarchical_action_view()

    def _annotate_candidate_objective_features(self) -> None:
        if self.context is None:
            return
        current_J = self.current_J if self.current_J is not None else INVALID_OBJECTIVE
        for index, move in enumerate(self.candidate_actions):
            debug_info = dict(getattr(move, "debug_info", {}) or {})
            candidate_J = INVALID_OBJECTIVE
            delta_J = -INVALID_OBJECTIVE
            error = ""
            if index >= len(self.action_mask) or int(self.action_mask[index]) <= 0:
                error = debug_info.get("invalid_reason", "masked_candidate")
            elif move.action_type == STOP:
                if count_remaining_decision_ops(self.context) == 0:
                    candidate_J = current_J
                    delta_J = 0.0
                else:
                    error = "stop_not_allowed_before_repair_complete"
            else:
                evaluation_start = time.perf_counter()
                metrics, _, candidate_error = evaluate_candidate(self.context, move, self.objective_weights)
                if self.enable_cost_instrumentation:
                    self.cost_metrics["candidate_annotation_rollout_count"] += 1
                    self.record_rollout_candidate_cost(
                        elapsed_seconds=time.perf_counter() - evaluation_start,
                        completion_move_count=max(count_remaining_completion_ops(self.context) - 1, 0),
                        error=bool(candidate_error or metrics is None),
                    )
                if candidate_error or metrics is None:
                    error = candidate_error or "candidate_metric_missing"
                else:
                    candidate_J = float(metrics.get("J", INVALID_OBJECTIVE))
                    delta_J = float(current_J) - candidate_J
            debug_info["one_step_candidate_J"] = float(candidate_J)
            debug_info["one_step_delta_J"] = float(delta_J)
            debug_info["one_step_error_flag"] = 1 if error else 0
            debug_info["one_step_error"] = error
            move.debug_info = debug_info

    def _candidate_mask_invalid_reason(self, move: RepairMove) -> str:
        if move.operation_id in set(operation_ids_from_keys(getattr(self.context, "locked_keys", set())) if self.context else []):
            return "locked_operation"
        if self._candidate_overlaps_breakdown_window(move):
            return "breakdown_window_conflict"
        return ""

    def _candidate_overlaps_breakdown_window(self, move: RepairMove) -> bool:
        mb_event = get_mb_event(self.disturbance_event)
        if mb_event is None:
            return False
        if move.action_type == STOP:
            return False
        target_machine = getattr(move, "target_machine", None)
        if target_machine is None:
            return False
        if int(target_machine) != int(mb_event["machine_id"]):
            return False
        start_time = int(getattr(move, "insertion_start", 0))
        end_time = int(getattr(move, "insertion_end", 0))
        breakdown_start = int(mb_event["start_time"])
        breakdown_end = int(mb_event["end_time"])
        return start_time < breakdown_end and breakdown_start < end_time

    def _refresh_hierarchical_action_view(self) -> None:
        self.hierarchical_action_view = build_hierarchical_action_view(
            candidate_actions=self.candidate_actions,
            action_mask=self.action_mask,
            is_done=self.done,
        )

    def _complete_support_operations_until_next_decision_ready(self) -> Optional[str]:
        if self.context is None:
            return None

        # TODO: This is a minimal compatibility bridge for the current
        # RepairContext design. Future LocalReschedulingEnv versions should
        # model support/completion operations explicitly in TwinState.
        guard = len(self.context.all_repair_keys) + 1
        for _ in range(guard):
            decision_key = next_repair_key(self.context)
            if decision_key is None:
                return None
            if self._predecessor_ready(decision_key):
                return None

            original_remaining_keys = list(self.context.remaining_keys)
            self.context.remaining_keys = list(self.context.all_repair_keys)
            support_key = next_repair_key(self.context)
            self.context.remaining_keys = original_remaining_keys

            if support_key is None:
                return f"missing predecessor for decision key {decision_key}"
            if support_key == decision_key:
                return f"predecessor not completed for decision key {decision_key}"

            self.context.remaining_keys = list(self.context.all_repair_keys)
            candidates = generate_candidate_moves(
                schedule=context_schedule(self.context),
                disturbance_event=self.disturbance_event,
                repair_context=self.context,
                top_k=max(self.top_k, 64),
                include_stop=False,
            )
            self.context.remaining_keys = original_remaining_keys
            if not candidates:
                return f"no support candidate before decision key {decision_key}"

            selected = self._select_support_completion_move(candidates)
            self.context.remaining_keys = list(self.context.all_repair_keys)
            next_context, error = apply_repair_move(self.context, selected)
            next_context.remaining_keys = original_remaining_keys
            self.context = next_context
            if error:
                return f"support apply error before decision key {decision_key}: {error}"

        return "support completion guard exceeded"

    def _predecessor_ready(self, key: Tuple[int, int]) -> bool:
        if self.context is None:
            return False
        job_id, op_id = key
        if op_id <= 1:
            return True
        return (job_id, op_id - 1) in self.context.completed_keys

    @staticmethod
    def _select_support_completion_move(candidates: List[RepairMove]) -> RepairMove:
        keep_candidates = [
            candidate for candidate in candidates
            if candidate.target_machine == candidate.original_machine
        ]
        if keep_candidates:
            return min(keep_candidates, key=lambda item: item.insertion_end)
        return min(candidates, key=lambda item: item.insertion_end)

    def _build_twin_state(self) -> None:
        if self.context is None:
            raise RuntimeError("environment has not been reset")
        self.twin_state = TwinState.from_repair_context(
            repair_context=self.context,
            affected_operations=self.affected_operations,
            frozen_operations=self.frozen_operations,
            adjustable_operations=self.adjustable_operations,
            candidate_actions=self.candidate_actions,
            action_mask=self.action_mask,
            objective_breakdown=self.current_metrics,
            current_J=self.current_J,
        )
        if self.hierarchical_action_view is not None:
            self.hierarchical_observation = build_hierarchical_observation(
                twin_state=self.twin_state,
                hierarchical_action_view=self.hierarchical_action_view,
                extra_global_values=self._observation_extra_global_values(),
                candidate_feature_mode=self.candidate_feature_mode,
            )

    def _observation_extra_global_values(self) -> Dict[str, Any]:
        return {
            "remaining_ops": count_remaining_decision_ops(self.context) if self.context is not None else 0,
            "current_step": self.step_count,
        }

    def _objective_snapshot(self, context: RepairContext) -> Tuple[Optional[Dict], Optional[float], Optional[str]]:
        objective_start = time.perf_counter()
        completed_context, complete_error = complete_remaining_by_right_shift(context)
        repaired_schedule = context_schedule(completed_context)
        metrics, metric_error = self._evaluate_metrics(repaired_schedule)
        if metrics is None:
            result = (None, INVALID_OBJECTIVE, complete_error or metric_error)
            self._record_objective_snapshot(objective_start)
            return result
        current_J = objective_value(metrics, self.objective_weights)
        if complete_error or metric_error:
            result = (metrics, current_J, complete_error or metric_error)
            self._record_objective_snapshot(objective_start)
            return result
        result = (metrics, current_J, None)
        self._record_objective_snapshot(objective_start)
        return result

    def _record_objective_snapshot(self, start_time: float) -> None:
        if not self.enable_cost_instrumentation:
            return
        self.cost_metrics["state_objective_snapshot_completion_count"] += 1
        elapsed = time.perf_counter() - start_time
        self.cost_metrics["objective_snapshot_time"] += elapsed
        self.cost_metrics["last_objective_snapshot_time"] = elapsed

    def _record_environment_transition(self, start_time: float) -> None:
        if not self.enable_cost_instrumentation:
            return
        elapsed = time.perf_counter() - start_time
        self.cost_metrics["environment_transition_time"] += elapsed
        self.cost_metrics["last_environment_transition_time"] = elapsed

    def _evaluate_metrics(self, repaired_schedule: List[Dict]) -> Tuple[Optional[Dict], Optional[str]]:
        try:
            return evaluate_repair_metrics(self.original_schedule, repaired_schedule), None
        except Exception as exc:  # pragma: no cover - used for explicit smoke failure reporting.
            return None, f"{type(exc).__name__}: {exc}"

    def _illegal_action_reason(self, action_index: int) -> str:
        if not isinstance(action_index, int):
            return "action_index_not_int"
        if action_index < 0:
            return "action_index_negative"
        if action_index >= len(self.action_mask):
            return "action_index_out_of_range"
        if not self.action_mask[action_index]:
            return "action_mask_zero"
        if action_index >= len(self.candidate_actions):
            return "candidate_action_missing"
        return ""

    def _hierarchical_illegal_action_reason(self, operator_id: int, candidate_id: int) -> str:
        if self.hierarchical_action_view is None:
            return "hierarchical_view_missing"
        if not isinstance(operator_id, int):
            return "operator_id_not_int"
        if not isinstance(candidate_id, int):
            return "candidate_id_not_int"
        if operator_id < 0 or operator_id >= len(self.hierarchical_action_view.operators):
            return "operator_id_out_of_range"
        if int(self.hierarchical_action_view.operator_mask[operator_id]) <= 0:
            return "operator_mask_zero"
        candidate_mask = self.hierarchical_action_view.candidate_masks_by_operator.get(operator_id, [])
        if candidate_id < 0 or candidate_id >= len(candidate_mask):
            return "candidate_id_out_of_range"
        if int(candidate_mask[candidate_id]) <= 0:
            return "candidate_mask_zero"
        if (operator_id, candidate_id) not in self.hierarchical_action_view.hierarchical_to_flat:
            return "hierarchical_mapping_missing"
        return ""

    def _is_completed_schedule_feasible(self) -> bool:
        if self.context is None:
            return False
        completed_context, complete_error = complete_remaining_by_right_shift(self.context)
        if complete_error:
            return False
        repaired_schedule = context_schedule(completed_context)
        return not schedule_feasibility_errors(
            repaired_schedule,
            self.disturbance_event,
            instance=self.instance,
        )

    @staticmethod
    def _move_debug(move: RepairMove) -> Dict[str, Any]:
        return {
            "operation_id": move.operation_id,
            "action_type": move.action_type,
            "original_machine": move.original_machine,
            "target_machine": move.target_machine,
            "insertion_start": move.insertion_start,
            "insertion_end": move.insertion_end,
        }

    def _apply_optional_reward_mode(
        self,
        legacy_reward: float,
        previous_J: float,
        current_J: float,
        selected: RepairMove,
        action_index: int,
        cf_snapshot: Optional[Dict[str, Any]] = None,
        safety_penalty: float = 0.0,
        terminal_feasible: bool = False,
    ) -> Tuple[float, Dict[str, Any]]:
        base = {
            "reward_mode": self.reward_mode,
            "reward_mode_applied": "legacy",
            "reward_mode_fallback_to_legacy": "no",
            "reward_mode_warning": "",
        }
        if self.reward_mode == "legacy":
            return legacy_reward, base
        if self.reward_mode in ("relative_ig_quality_reward", "relative_ig_quality_reward_v2"):
            quality = 0.0
            if self.done and not self.truncated and self.illegal_action_count == 0 and self._ig_reference_J is not None:
                final_payload = self.final_result()
                final_j = final_payload.get("final_J", final_payload.get("J"))
                if final_payload.get("feasible") and final_j is not None:
                    quality = max(-1.0, min(1.0, (self._ig_reference_J - float(final_j)) / (1.0 + abs(self._ig_reference_J))))
            snapshot = cf_snapshot or {"valid": False, "gain": None, "ig_J": None, "action_J": None, "reason": "missing_snapshot"}
            cf_valid = bool(snapshot.get("valid"))
            cf_gain = float(snapshot["gain"]) if cf_valid and snapshot.get("gain") is not None else 0.0
            cf_extra = float(self.counterfactual_reward_scale) * cf_gain
            terminal_extra = quality if self.done and not self.truncated else 0.0
            if self.reward_mode == "relative_ig_quality_reward_v2":
                failed_terminal = bool(
                    self.done
                    and (
                        self.truncated
                        or self.illegal_action_count > 0
                        or self.no_candidate_failure
                        or not terminal_feasible
                    )
                )
                # Safety penalties cannot be cancelled by a positive proxy gain.
                base_reward = float(safety_penalty) if failed_terminal else (
                    float(safety_penalty) + cf_extra + terminal_extra
                )
                if failed_terminal:
                    terminal_extra = 0.0
            else:
                base_reward = legacy_reward + cf_extra + terminal_extra
            base.update({
                "reward_mode_applied": self.reward_mode,
                "terminal_quality": quality,
                "terminal_quality_extra": terminal_extra,
                "counterfactual_gain": cf_gain,
                "counterfactual_valid": cf_valid,
                "counterfactual_reason": snapshot.get("reason", ""),
                "proxy_candidate_gain": cf_gain,
                "verified_continuation_gain": None,
                "counterfactual_reward_extra": cf_extra,
                "ig_reference_J": self._ig_reference_J,
                "dense_previous_current_J": legacy_reward,
                "safety_penalty": float(safety_penalty),
                "terminal_feasible": bool(terminal_feasible),
                "terminal_quality_suppressed": bool(self.reward_mode == "relative_ig_quality_reward_v2" and failed_terminal) if self.reward_mode == "relative_ig_quality_reward_v2" else False,
            })
            if cf_valid:
                assert abs(float(base["counterfactual_gain"]) - cf_gain) < 1.0e-9
            return base_reward, base
        if self.reward_mode != "component_sum_dense":
            raise ValueError(f"unsupported reward_mode: {self.reward_mode}")
        if self.reward_expression_scale is None:
            base.update({
                "reward_mode_applied": "legacy",
                "reward_mode_fallback_to_legacy": "yes",
                "reward_mode_warning": "missing_reward_expression_scale",
            })
            return legacy_reward, base

        selected_debug = self._move_debug(selected)
        diagnostics = {
            "done": self.done,
            "stop_reason": self.stop_reason,
            "remaining_ops": count_remaining_decision_ops(self.context) if self.context is not None else 0,
            "valid_action_count": self.valid_action_count(),
            "illegal": False,
            "invalid_action_count": self.illegal_action_count,
            "truncated": self.truncated,
            "selected_action": selected_debug,
            "action_id": action_index,
            "previous_J": previous_J,
            "current_J": current_J,
            **flatten_guard_diagnostics("repair", self._current_repair_guard_diagnostics()),
            **self._operation_classification_diagnostics(),
        }
        component_log = compute_reward_components_for_logging(
            step_id=self.step_count,
            scenario_id=self.scenario_id,
            operation_id=selected_debug.get("operation_id", ""),
            action_id=action_index,
            operator_name=selected_debug.get("action_type", ""),
            raw_reward=legacy_reward,
            previous_J=previous_J,
            current_J=current_J,
            metrics=self.current_metrics,
            diagnostics=diagnostics,
            notes="optional_reward_mode_component_sum_dense",
        )
        expression = compute_component_sum_dense_reward(
            component_log,
            self.reward_expression_scale,
        )
        new_reward = expression.get("reward_7ac")
        if new_reward is None:
            base.update({
                "reward_mode_applied": "legacy",
                "reward_mode_fallback_to_legacy": "yes",
                "reward_mode_warning": expression.get("reward_7ac_missing_reason", "missing_reward_7ac"),
            })
            return legacy_reward, base
        base.update({
            "reward_mode_applied": "component_sum_dense",
            "reward_mode_fallback_to_legacy": "no",
            "reward_mode_component_sum": component_log.get("total_logged_reward_component_sum"),
            "reward_mode_unclipped": expression.get("reward_7ac_unclipped"),
            "reward_mode_clipped": expression.get("reward_7ac_clipped"),
            "reward_mode_clip_applied": expression.get("reward_7ac_clip_applied"),
            "reward_mode_scale": self.reward_expression_scale.scale,
            "reward_mode_scale_name": self.reward_expression_scale.scale_name,
        })
        return float(new_reward), base

    def _info(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        mask_diagnostics = self._action_mask_diagnostics()
        info = {
            "done": self.done,
            "stop_reason": self.stop_reason,
            "step": self.step_count,
            "remaining_ops": count_remaining_decision_ops(self.context) if self.context is not None else 0,
            "candidate_count": len(self.candidate_actions),
            "valid_action_count": self.valid_action_count(),
            "action_mask": list(self.action_mask),
            "feasibility_guard_called": self.context is not None,
            "action_mask_consistency_checked": True,
            "reward_mode": self.reward_mode,
            **mask_diagnostics,
            **self._operation_classification_diagnostics(),
        }
        if self.context is not None:
            info.update(flatten_guard_diagnostics("repair", self._current_repair_guard_diagnostics()))
        if extra:
            info.update(extra)
        self._attach_reward_component_logging(info)
        return info

    def _attach_reward_component_logging(self, info: Dict[str, Any]) -> None:
        if "raw_reward" not in info:
            info["reward_component_logging_enabled"] = False
            return
        selected_action = info.get("selected_action", {}) or {}
        operator_name = selected_action.get("action_type", info.get("operator_name", ""))
        operation_id = selected_action.get("operation_id", info.get("operation_id", ""))
        log_row = compute_reward_components_for_logging(
            step_id=info.get("step", self.step_count),
            scenario_id=self.scenario_id,
            operation_id=operation_id,
            action_id=info.get("action_id"),
            operator_name=operator_name,
            raw_reward=info.get("raw_reward"),
            previous_J=info.get("previous_J"),
            current_J=info.get("current_J", self.current_J),
            metrics=self.current_metrics,
            diagnostics=info,
            notes="logging_only_reward_return_value_unchanged",
        )
        info["reward_components"] = log_row
        info["reward_component_logging_enabled"] = True
        info["reward_components_logged"] = True
        info["reward_component_missing_fields"] = log_row.get("missing_component_fields", "")
        info["reward_finalJ_alignment_warning"] = log_row.get("reward_finalJ_alignment_warning", "")

    @staticmethod
    def _resolve_reward_expression_scale(
        reward_expression_scale: Optional[Dict[str, Any]],
    ) -> Optional[RewardExpressionScale]:
        if reward_expression_scale is None:
            return None
        if isinstance(reward_expression_scale, RewardExpressionScale):
            return reward_expression_scale
        return RewardExpressionScale(
            scale_name=str(reward_expression_scale.get("scale_name", "custom")),
            source_field=str(reward_expression_scale.get("source_field", "total_logged_reward_component_sum")),
            center=float(reward_expression_scale.get("center", 0.0)),
            scale=float(reward_expression_scale.get("scale", 1.0)),
            clip_abs=float(reward_expression_scale.get("clip_abs", 5.0)),
            sample_count=int(reward_expression_scale.get("sample_count", 0) or 0),
            notes=str(reward_expression_scale.get("notes", "")),
        )

    def _current_repair_guard_diagnostics(self) -> Dict[str, Any]:
        if self.context is None:
            return run_local_repair_feasibility_checks(
                original_schedule=self.original_schedule,
                repaired_schedule=[],
                disturbance_event=self.disturbance_event,
                instance=self.instance,
            )
        return run_local_repair_feasibility_checks(
            original_schedule=self.original_schedule,
            repaired_schedule=context_schedule(self.context),
            disturbance_event=self.disturbance_event,
            instance=self.instance,
        )

    def _action_mask_diagnostics(self) -> Dict[str, Any]:
        invalid_reason_counts: Dict[str, int] = {}
        for index, move in enumerate(self.candidate_actions):
            if index >= len(self.action_mask) or int(self.action_mask[index]) <= 0:
                reason = (
                    self.candidate_invalid_reasons.get(index)
                    or getattr(move, "feasibility_reason", "masked_out")
                    or "masked_out"
                )
                invalid_reason_counts[reason] = invalid_reason_counts.get(reason, 0) + 1
        if self.context is not None:
            for reason, count in self.context.generation_failure_reasons.items():
                invalid_reason_counts[reason] = invalid_reason_counts.get(reason, 0) + int(count)
        return {
            "invalid_candidate_reason_counts": invalid_reason_counts,
            "candidate_invalid_reasons": dict(self.candidate_invalid_reasons),
            "breakdown_window_conflict_masked_count": invalid_reason_counts.get("breakdown_window_conflict", 0),
            "mask_precheck_supported": "yes",
            "mask_precheck_reason": (
                "candidate breakdown-window precheck masks flat actions that target the failed machine "
                "inside the active breakdown interval; post-action and final diagnostics remain separate"
            ),
        }

    def _operation_classification_diagnostics(self) -> Dict[str, Any]:
        classification = self.operation_classification or {}
        summary = dict(classification.get("classification_summary", {}) or {})
        interrupted_keys = classification.get("interrupted_keys", [])
        forced_keys = classification.get("forced_repair_keys", [])
        frozen_keys = classification.get("frozen_keys", [])
        adjustable_keys = classification.get("adjustable_keys", [])
        completed_frozen_keys = classification.get("completed_frozen_keys", [])
        future_adjustable_keys = classification.get("future_adjustable_keys", [])
        interrupted_frozen_keys = classification.get("interrupted_operation_frozen_keys", [])
        return {
            "legacy_affected_count": len(self.legacy_affected_operations),
            "legacy_frozen_count": len(self.legacy_frozen_operations),
            "legacy_adjustable_count": len(self.legacy_adjustable_operations),
            "completed_frozen_count": int(summary.get("completed_frozen_count", len(completed_frozen_keys)) or 0),
            "interrupted_operation_count": int(summary.get("interrupted_operation_count", len(interrupted_keys)) or 0),
            "interrupted_operations": operation_ids_from_keys(interrupted_keys),
            "forced_repair_operation_count": int(
                summary.get("forced_repair_operation_count", len(forced_keys)) or 0
            ),
            "forced_repair_operations": operation_ids_from_keys(forced_keys),
            "future_adjustable_count": int(summary.get("future_adjustable_count", len(future_adjustable_keys)) or 0),
            "interrupted_operation_frozen_count": int(
                classification.get("interrupted_operation_frozen_count", len(interrupted_frozen_keys)) or 0
            ),
            "interrupted_operation_frozen_keys": operation_ids_from_keys(interrupted_frozen_keys),
            "operation_classification_summary": summary,
            "new_frozen_count": len(frozen_keys),
            "new_adjustable_count": len(adjustable_keys),
        }

