"""Three-level GR rollout records using mature HM-PPO bootstrap semantics."""

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch

from greedy_residual_action_space import ACCEPT_GREEDY, INTERVENE


@dataclass
class MatureGRRolloutStep:
    observation: Any
    gate_id: int
    operator_id: int
    candidate_id: int
    flat_action_index: int
    old_gate_logprob: float
    old_operator_logprob: float
    old_candidate_logprob: float
    old_total_logprob: float
    reward: float
    done: bool
    value: float
    previous_J: float
    current_J: float
    info: Dict[str, Any] = field(default_factory=dict)


class MatureGRRolloutBuffer:
    def __init__(self):
        self.steps: List[MatureGRRolloutStep] = []
        self.bootstrap_value = 0.0
        self.bootstrap_done = True
        self.bootstrap_observation = None
        # Optional full-episode credit assignment prepared by long-horizon
        # training.  When unset, mature rollout-local GAE is unchanged.
        self.advantages_override = None
        self.returns_override = None
        self.normalized_advantages_override = None

    def add(self, step: MatureGRRolloutStep) -> None:
        errors = validate_step(step)
        if errors:
            raise ValueError(f"invalid mature GR rollout step: {errors}")
        self.steps.append(copy.deepcopy(step))

    def clear(self) -> None:
        self.steps.clear()
        self.bootstrap_value = 0.0
        self.bootstrap_done = True
        self.bootstrap_observation = None
        self.advantages_override = None
        self.returns_override = None
        self.normalized_advantages_override = None

    def set_bootstrap(self, value: float, done: bool, observation: Any = None) -> None:
        self.bootstrap_done = bool(done)
        self.bootstrap_value = 0.0 if self.bootstrap_done else float(value)
        self.bootstrap_observation = copy.deepcopy(observation)

    def __len__(self) -> int:
        return len(self.steps)

    def as_list(self) -> List[MatureGRRolloutStep]:
        return copy.deepcopy(self.steps)

    def validate_basic_consistency(self) -> Dict[str, Any]:
        errors: List[str] = []
        if not self.steps:
            errors.append("rollout buffer is empty")
        if not _finite(self.bootstrap_value):
            errors.append("bootstrap value is non-finite")
        if self.bootstrap_done and abs(float(self.bootstrap_value)) > 1.0e-12:
            errors.append("terminal bootstrap value must be zero")
        for index, step in enumerate(self.steps):
            errors.extend(f"step[{index}]:{error}" for error in validate_step(step))
        return {
            "ok": not errors,
            "errors": errors,
            "step_count": len(self.steps),
            "has_nan_or_inf": any("non-finite" in error for error in errors),
        }


def step_from_decision(
    observation: Any,
    decision: Any,
    reward: float,
    done: bool,
    previous_J: float,
    current_J: float,
    info: Dict[str, Any],
) -> MatureGRRolloutStep:
    return MatureGRRolloutStep(
        observation=copy.deepcopy(observation),
        gate_id=int(decision.gate_id),
        operator_id=int(decision.operator_id),
        candidate_id=int(decision.candidate_id),
        flat_action_index=int(decision.flat_action_index),
        old_gate_logprob=float(decision.gate_logprob),
        old_operator_logprob=float(decision.operator_logprob),
        old_candidate_logprob=float(decision.candidate_logprob),
        old_total_logprob=float(decision.total_logprob),
        reward=float(reward),
        done=bool(done),
        value=float(decision.value),
        previous_J=float(previous_J),
        current_J=float(current_J),
        info=copy.deepcopy(info),
    )


def validate_step(step: MatureGRRolloutStep) -> List[str]:
    errors: List[str] = []
    for name in (
        "old_gate_logprob",
        "old_operator_logprob",
        "old_candidate_logprob",
        "old_total_logprob",
        "reward",
        "value",
        "previous_J",
        "current_J",
    ):
        if not _finite(getattr(step, name)):
            errors.append(f"{name} is non-finite")
    observation = step.observation
    if step.gate_id < 0 or step.gate_id >= len(observation.gate_mask):
        errors.append("gate id out of range")
        return errors
    if int(observation.gate_mask[step.gate_id]) <= 0:
        errors.append("gate action is masked")
    if step.flat_action_index < 0 or step.flat_action_index >= len(
        observation.original_flat_action_mask
    ):
        errors.append("flat action out of range")
        return errors
    if int(observation.original_flat_action_mask[step.flat_action_index]) <= 0:
        errors.append("flat action is illegal")
    if step.gate_id == ACCEPT_GREEDY:
        if step.flat_action_index != int(observation.greedy_flat_action_index):
            errors.append("ACCEPT did not execute IG")
        if abs(step.old_operator_logprob) > 1.0e-12 or abs(step.old_candidate_logprob) > 1.0e-12:
            errors.append("ACCEPT contains residual log-prob")
        if abs(step.old_total_logprob - step.old_gate_logprob) > 1.0e-6:
            errors.append("ACCEPT total log-prob is not Gate-only")
    elif step.gate_id == INTERVENE:
        if step.flat_action_index == int(observation.greedy_flat_action_index):
            errors.append("INTERVENE selected IG")
        if int(observation.residual_flat_action_mask[step.flat_action_index]) <= 0:
            errors.append("INTERVENE flat action is outside residual mask")
        candidate_mask = observation.residual_candidate_masks_by_operator.get(
            step.operator_id, []
        )
        if step.operator_id < 0 or step.operator_id >= len(observation.residual_operator_mask):
            errors.append("residual operator out of range")
        elif int(observation.residual_operator_mask[step.operator_id]) <= 0:
            errors.append("residual operator is masked")
        if step.candidate_id < 0 or step.candidate_id >= len(candidate_mask):
            errors.append("residual candidate out of range")
        elif int(candidate_mask[step.candidate_id]) <= 0:
            errors.append("residual candidate is masked")
        expected = float(
            (
                torch.tensor(step.old_gate_logprob, dtype=torch.float32)
                + torch.tensor(step.old_operator_logprob, dtype=torch.float32)
                + torch.tensor(step.old_candidate_logprob, dtype=torch.float32)
            ).item()
        )
        if abs(step.old_total_logprob - expected) > 1.0e-6:
            errors.append("INTERVENE joint log-prob is not Gate+operator+candidate")
    else:
        errors.append(f"unsupported gate id {step.gate_id}")
    return errors


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False

