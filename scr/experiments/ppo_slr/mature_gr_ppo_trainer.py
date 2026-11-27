"""GR action collection with the mature HM-PPO update machinery."""

import math
from typing import Any, Dict

import torch

from greedy_residual_action_space import ACCEPT_GREEDY, INTERVENE
from greedy_residual_observation import build_greedy_residual_observation_from_env
from hierarchical_ppo_trainer_minimal import (
    _gradient_stats,
    _loss_summary_finite,
    _parameter_change_stats,
    _snapshot_parameters,
)
from mature_gr_ppo_loss import compute_mature_gr_ppo_loss_tensors
from mature_gr_rollout_buffer import (
    MatureGRRolloutBuffer,
    step_from_decision,
)


class MatureGRPPOTrainer:
    def __init__(
        self,
        policy: Any,
        optimizer: torch.optim.Optimizer,
        clip_eps: float,
        value_coef: float,
        entropy_coef: float,
        gamma: float,
        gae_lambda: float,
        value_loss_mode: str,
        max_grad_norm: float,
        operator_entropy_coef: float | None = None,
    ):
        self.policy = policy
        self.optimizer = optimizer
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.value_loss_mode = value_loss_mode
        self.max_grad_norm = max_grad_norm
        self.operator_entropy_coef = operator_entropy_coef
        self.last_rollout_diagnostics: Dict[str, Any] = {}

    def collect_rollout(
        self,
        env: Any,
        max_steps: int,
        forced_gate_id_when_legal: int | None = None,
        reset_env: bool = True,
        collect_final_result: bool = True,
    ) -> MatureGRRolloutBuffer:
        if reset_env:
            env.reset()
        buffer = MatureGRRolloutBuffer()
        accept_count = 0
        intervene_count = 0
        forced_gate_count = 0
        forced_gate_fallback_count = 0
        illegal_count = 0
        empty_residual_count = 0
        cost_before = env.get_cost_metrics()
        for _ in range(max_steps):
            observation = build_greedy_residual_observation_from_env(env)
            forced_gate_id = forced_gate_id_when_legal
            if forced_gate_id is not None:
                if int(observation.gate_mask[forced_gate_id]) > 0:
                    forced_gate_count += 1
                else:
                    forced_gate_id = None
                    forced_gate_fallback_count += 1
            decision = self.policy.forward_observation(
                observation,
                deterministic=False,
                forced_gate_id=forced_gate_id,
            )
            accept_count += int(decision.gate_id == ACCEPT_GREEDY)
            intervene_count += int(decision.gate_id == INTERVENE)
            if decision.gate_id == INTERVENE and not any(observation.residual_flat_action_mask):
                empty_residual_count += 1
            previous_J = float(env.current_J)
            _, reward, done, info = env.step(int(decision.flat_action_index))
            illegal_count += int(bool(info.get("illegal", False)))
            buffer.add(
                step_from_decision(
                    observation,
                    decision,
                    reward,
                    done,
                    previous_J,
                    float(info.get("current_J", env.current_J)),
                    info,
                )
            )
            if done:
                break
        if buffer.steps and not buffer.steps[-1].done:
            bootstrap_observation = build_greedy_residual_observation_from_env(env)
            buffer.set_bootstrap(
                self.policy.evaluate_value(bootstrap_observation),
                False,
                bootstrap_observation,
            )
        else:
            buffer.set_bootstrap(0.0, True, None)
        validation = buffer.validate_basic_consistency()
        cost_after = env.get_cost_metrics()
        cost_delta = {
            key: float(cost_after.get(key, 0.0)) - float(cost_before.get(key, 0.0))
            for key in cost_after
            if isinstance(cost_after.get(key), (int, float))
        }
        hidden_cost = sum(
            int(cost_delta.get(key, 0))
            for key in (
                "candidate_annotation_rollout_count",
                "rollout_candidate_evaluation_count",
                "right_shift_completion_count_for_candidate_ranking",
            )
        )
        self.last_rollout_diagnostics = {
            "rollout_steps": len(buffer),
            "episode_done": bool(env.done),
            # Finalization is an expensive deterministic evaluation and is
            # never a policy step.  Long-horizon training may defer it until
            # episode evaluation while legacy callers retain the old default.
            "final_result": env.final_result() if collect_final_result else None,
            "accept_count": accept_count,
            "intervention_count": intervene_count,
            "forced_gate_id_when_legal": forced_gate_id_when_legal,
            "forced_gate_count": forced_gate_count,
            "forced_gate_fallback_count": forced_gate_fallback_count,
            "illegal_action_count": illegal_count,
            "empty_residual_branch_count": empty_residual_count,
            "buffer_consistency_ok": validation["ok"],
            "buffer_validation": validation,
            "bootstrap_value": float(buffer.bootstrap_value),
            "bootstrap_done": bool(buffer.bootstrap_done),
            "hidden_rollout_cost": hidden_cost,
            "cost_delta": cost_delta,
        }
        if illegal_count or empty_residual_count or hidden_cost or not validation["ok"]:
            raise RuntimeError(f"unsafe GR rollout: {self.last_rollout_diagnostics}")
        return buffer

    def update_epochs(self, buffer: MatureGRRolloutBuffer, epochs: int = 4) -> list[Dict[str, Any]]:
        """Apply PPO updates to one fixed rollout; old log-probs remain in buffer."""
        if int(epochs) <= 0:
            raise ValueError("epochs must be positive")
        return [self.update_once(buffer) for _ in range(int(epochs))]

    def update_once(self, buffer: MatureGRRolloutBuffer) -> Dict[str, Any]:
        params_before = _snapshot_parameters(self.policy)
        loss = compute_mature_gr_ppo_loss_tensors(
            self.policy,
            buffer,
            self.clip_eps,
            self.value_coef,
            self.entropy_coef,
            self.gamma,
            self.gae_lambda,
            self.value_loss_mode,
            operator_entropy_coef=self.operator_entropy_coef,
        )
        self.optimizer.zero_grad(set_to_none=True)
        loss["total_loss_tensor"].backward()
        gate_grad_norm = _prefix_gradient_norm(self.policy, "gate_scorer")
        external_gate_grad_norm = _prefix_gradient_norm(
            self.policy, "external_gate_model"
        )
        gate_reference_grad_norm = _prefix_gradient_norm(
            self.policy, "gate_reference_policy"
        )
        global_encoder_grad_norm = _prefix_gradient_norm(
            self.policy, "global_encoder"
        )
        operator_grad_norm = _prefix_gradient_norm(self.policy, "operator_scorer")
        candidate_grad_norm = _prefix_gradient_norm(self.policy, "candidate_scorer")
        value_grad_norm = _prefix_gradient_norm(self.policy, "value_head")
        grad_before = _gradient_stats(self.policy)
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        grad_after = _gradient_stats(self.policy)
        if not grad_after["grad_finite"]:
            raise RuntimeError("non-finite gradient after clipping")
        self.optimizer.step()
        changes = _parameter_change_stats(params_before, self.policy)
        post_mask = _post_update_mask_check(self.policy, buffer.steps[0].observation)
        nan_or_inf = not (
            _loss_summary_finite(loss)
            and grad_before["grad_finite"]
            and grad_after["grad_finite"]
            and changes["param_change_finite"]
            and post_mask["updated_action_valid"]
            and post_mask["updated_mask_effective"]
        )
        return {
            "total_loss_before_update": loss["total_loss"],
            "policy_loss": loss["policy_loss"],
            "value_loss": loss["value_loss"],
            "entropy_loss": loss["entropy_loss"],
            "operator_entropy_loss": loss.get("operator_entropy_loss", 0.0),
            "operator_entropy_coef": loss.get("operator_entropy_coef", 0.0),
            "mean_ratio_before_update": loss["mean_ratio"],
            "max_ratio_deviation_before_update": loss["max_ratio_deviation_from_1"],
            "approx_kl": loss["approx_kl"],
            "clip_fraction": loss["clip_fraction"],
            "accept_step_count": int(loss["accept_step_count"]),
            "intervention_step_count": int(loss["intervention_step_count"]),
            "accept_mean_advantage": loss["accept_mean_advantage"],
            "intervention_mean_advantage": loss["intervention_mean_advantage"],
            "accept_mean_abs_advantage": loss["accept_mean_abs_advantage"],
            "intervention_mean_abs_advantage": loss[
                "intervention_mean_abs_advantage"
            ],
            "accept_mean_ratio": loss["accept_mean_ratio"],
            "intervention_mean_ratio": loss["intervention_mean_ratio"],
            "accept_clip_fraction": loss["accept_clip_fraction"],
            "intervention_clip_fraction": loss["intervention_clip_fraction"],
            "total_grad_norm_before_clip": grad_before["total_grad_norm"],
            "total_grad_norm_after_clip": grad_after["total_grad_norm"],
            "gate_gradient_norm": gate_grad_norm,
            "external_gate_gradient_norm": external_gate_grad_norm,
            "gate_reference_gradient_norm": gate_reference_grad_norm,
            "global_encoder_gradient_norm": global_encoder_grad_norm,
            "operator_gradient_norm": operator_grad_norm,
            "candidate_gradient_norm": candidate_grad_norm,
            "value_gradient_norm": value_grad_norm,
            "gae_enabled": bool(loss["gae_enabled"]),
            "gae_lambda": float(loss["gae_lambda"]),
            "bootstrap_value": float(loss["bootstrap_value"]),
            "mean_return": float(loss["mean_return"]),
            "mean_value": float(loss["mean_value"]),
            "mean_entropy": float(loss["mean_entropy"]),
            "optimizer_step_executed": True,
            "optimizer_step_count": 1,
            "nan_or_inf_found": nan_or_inf,
            "value_loss_mode": loss["value_loss_mode"],
            **changes,
            **post_mask,
        }


def _post_update_mask_check(policy: Any, observation: Any) -> Dict[str, Any]:
    decision = policy.forward_observation(observation, deterministic=True)
    gate_valid = int(observation.gate_mask[decision.gate_id]) > 0
    flat_valid = int(observation.original_flat_action_mask[decision.flat_action_index]) > 0
    if decision.gate_id == INTERVENE:
        residual_valid = int(observation.residual_flat_action_mask[decision.flat_action_index]) > 0
    else:
        residual_valid = decision.flat_action_index == observation.greedy_flat_action_index
    invalid_gate_probs = all(
        probability <= 1.0e-7
        for probability, valid in zip(decision.gate_probs, observation.gate_mask)
        if int(valid) <= 0
    )
    return {
        "updated_action_valid": bool(gate_valid and flat_valid and residual_valid),
        "updated_mask_effective": bool(invalid_gate_probs),
        "updated_gate_id": int(decision.gate_id),
        "updated_flat_action_index": int(decision.flat_action_index),
    }


def _prefix_gradient_norm(policy: Any, prefix: str) -> float:
    squared = 0.0
    for name, parameter in policy.named_parameters():
        if name.startswith(prefix) and parameter.grad is not None:
            squared += float(torch.sum(parameter.grad.detach() ** 2).item())
    return math.sqrt(squared)

