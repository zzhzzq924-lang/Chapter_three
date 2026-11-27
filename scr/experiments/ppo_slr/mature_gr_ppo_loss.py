"""Mature HM-PPO clipped objective extended with the GR Gate path."""

import math
from typing import Any, Dict

import torch
import torch.nn.functional as F

from hierarchical_ppo_loss import (
    _ensure_finite_dict,
    _mean,
    _normalize_advantages,
    compute_gae_returns,
)


def compute_mature_gr_ppo_loss_tensors(
    policy: Any,
    rollout_buffer: Any,
    clip_eps: float,
    value_coef: float,
    entropy_coef: float,
    gamma: float,
    gae_lambda: float,
    value_loss_mode: str,
    operator_entropy_coef: float | None = None,
) -> Dict[str, Any]:
    steps = rollout_buffer.as_list()
    if not steps:
        raise ValueError("rollout buffer is empty")
    rewards = [float(step.reward) for step in steps]
    dones = [bool(step.done) for step in steps]
    old_values = [float(step.value) for step in steps]
    bootstrap_value = float(rollout_buffer.bootstrap_value)
    if getattr(rollout_buffer, "advantages_override", None) is not None:
        # C27 full-episode mode supplies GAE computed over the complete
        # trajectory, then slices it into six-step PPO minibatches.  This is
        # deliberately opt-in; mature rollout-local semantics are unchanged.
        raw_advantages = list(rollout_buffer.advantages_override)
        gae = {
            "advantages": raw_advantages,
            "returns": list(rollout_buffer.returns_override),
        }
    else:
        gae = compute_gae_returns(
            rewards,
            dones,
            old_values,
            gamma,
            gae_lambda=gae_lambda,
            bootstrap_value=bootstrap_value,
        )
    if getattr(rollout_buffer, "normalized_advantages_override", None) is not None:
        normalized = list(rollout_buffer.normalized_advantages_override)
        advantages = {
            "advantages_before_norm": list(gae["advantages"]),
            "advantages_after_norm": normalized,
            "advantages": normalized,
        }
    else:
        advantages = _normalize_advantages(gae["advantages"])

    objectives = []
    value_errors = []
    entropies = []
    operator_entropies = []
    ratios = []
    step_losses = []
    current_values = []
    for index, step in enumerate(steps):
        evaluation = policy.evaluate_action_logprob_tensor(
            step.observation,
            gate_id=step.gate_id,
            operator_id=step.operator_id,
            candidate_id=step.candidate_id,
        )
        old_logprob = torch.tensor(float(step.old_total_logprob), dtype=torch.float32)
        new_logprob = evaluation["new_total_logprob"]
        ratio = torch.exp(new_logprob - old_logprob)
        clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        advantage = torch.tensor(
            float(advantages["advantages_after_norm"][index]), dtype=torch.float32
        )
        return_value = torch.tensor(float(gae["returns"][index]), dtype=torch.float32)
        current_value = evaluation["value"]
        objective = torch.minimum(ratio * advantage, clipped_ratio * advantage)
        if value_loss_mode == "huber":
            value_error = F.smooth_l1_loss(current_value, return_value, reduction="none")
        elif value_loss_mode == "mse":
            value_error = (return_value - current_value) ** 2
        else:
            raise ValueError(f"unsupported value_loss_mode: {value_loss_mode}")
        entropy = evaluation["total_entropy"]
        operator_entropy = evaluation["operator_entropy"]
        objectives.append(objective)
        value_errors.append(value_error)
        entropies.append(entropy)
        operator_entropies.append(operator_entropy)
        ratio_value = float(ratio.detach().item())
        ratios.append(ratio_value)
        current_values.append(float(current_value.detach().item()))
        step_losses.append(
            {
                "step_idx": index,
                "gate_id": int(step.gate_id),
                "old_total_logprob": float(old_logprob.item()),
                "new_total_logprob": float(new_logprob.detach().item()),
                "logprob_diff": float((new_logprob - old_logprob).detach().item()),
                "ratio": ratio_value,
                "clipped_ratio": float(clipped_ratio.detach().item()),
                "advantage": float(advantage.item()),
                "entropy": float(entropy.detach().item()),
                "current_value": float(current_value.detach().item()),
            }
        )
    policy_loss_tensor = -torch.stack(objectives).mean()
    value_loss_tensor = torch.stack(value_errors).mean()
    entropy_loss_tensor = -torch.stack(entropies).mean()
    operator_entropy_loss_tensor = -torch.stack(operator_entropies).mean()
    extra_operator_entropy_coef = float(operator_entropy_coef or 0.0)
    total_loss_tensor = (
        policy_loss_tensor
        + value_coef * value_loss_tensor
        + entropy_coef * entropy_loss_tensor
        + extra_operator_entropy_coef * operator_entropy_loss_tensor
    )
    diffs = [row["logprob_diff"] for row in step_losses]
    accept_rows = [row for row in step_losses if row["gate_id"] == 0]
    intervention_rows = [row for row in step_losses if row["gate_id"] == 1]
    summary = {
        "rollout_steps": len(steps),
        "returns": gae["returns"],
        "old_values": old_values,
        "current_values": current_values,
        "advantages_before_norm": advantages["advantages_before_norm"],
        "advantages_after_norm": advantages["advantages_after_norm"],
        "step_losses": step_losses,
        "ratios": ratios,
        "policy_loss": float(policy_loss_tensor.detach().item()),
        "value_loss": float(value_loss_tensor.detach().item()),
        "entropy_loss": float(entropy_loss_tensor.detach().item()),
        "operator_entropy_loss": float(operator_entropy_loss_tensor.detach().item()),
        "operator_entropy_coef": extra_operator_entropy_coef,
        "total_loss": float(total_loss_tensor.detach().item()),
        "mean_ratio": _mean(ratios),
        "max_ratio_deviation_from_1": max(abs(ratio - 1.0) for ratio in ratios),
        "approx_kl": _mean([(math.exp(diff) - 1.0) - diff for diff in diffs]),
        "clip_fraction": sum(abs(ratio - 1.0) > clip_eps for ratio in ratios) / len(ratios),
        "accept_step_count": len(accept_rows),
        "intervention_step_count": len(intervention_rows),
        "accept_mean_advantage": _row_mean(accept_rows, "advantage"),
        "intervention_mean_advantage": _row_mean(intervention_rows, "advantage"),
        "accept_mean_abs_advantage": _row_mean_abs(accept_rows, "advantage"),
        "intervention_mean_abs_advantage": _row_mean_abs(
            intervention_rows, "advantage"
        ),
        "accept_mean_ratio": _row_mean(accept_rows, "ratio", default=1.0),
        "intervention_mean_ratio": _row_mean(
            intervention_rows, "ratio", default=1.0
        ),
        "accept_clip_fraction": _row_fraction_clipped(
            accept_rows, "ratio", clip_eps
        ),
        "intervention_clip_fraction": _row_fraction_clipped(
            intervention_rows, "ratio", clip_eps
        ),
        "mean_entropy": _mean([row["entropy"] for row in step_losses]),
        "mean_value": _mean(current_values),
        "mean_return": _mean(gae["returns"]),
        "gae_enabled": True,
        "gae_lambda": float(gae_lambda),
        "bootstrap_value": bootstrap_value,
        "value_loss_mode": value_loss_mode,
        "policy_loss_tensor": policy_loss_tensor,
        "value_loss_tensor": value_loss_tensor,
        "entropy_loss_tensor": entropy_loss_tensor,
        "total_loss_tensor": total_loss_tensor,
    }
    _ensure_finite_dict(
        {key: value for key, value in summary.items() if not key.endswith("_tensor")},
        "mature_gr_ppo_loss",
    )
    return summary


def _row_mean(
    rows: Any, key: str, default: float = 0.0
) -> float:
    if not rows:
        return float(default)
    return _mean([float(row[key]) for row in rows])


def _row_mean_abs(rows: Any, key: str) -> float:
    if not rows:
        return 0.0
    return _mean([abs(float(row[key])) for row in rows])


def _row_fraction_clipped(rows: Any, key: str, clip_eps: float) -> float:
    if not rows:
        return 0.0
    return sum(abs(float(row[key]) - 1.0) > clip_eps for row in rows) / len(rows)

