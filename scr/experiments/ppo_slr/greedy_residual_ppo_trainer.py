"""Single-seed development trainer for preregistered GR-HM-PPO P3."""

import json
import math
import random
import statistics
from collections import Counter
from typing import Any, Dict, List, Sequence

import torch

from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_ppo_loss import compute_greedy_residual_ppo_loss_tensors
from greedy_residual_rank_loss import cross_operator_pairwise_rank_loss, compute_operator_value_rank_loss, compute_candidate_value_rank_loss
from operator_rank_sampler import CyclicGroupedRankSampler
from greedy_residual_rollout_buffer import GreedyResidualRolloutBuffer, step_from_observation_decision
from gr_p2_smoke_utils import make_immediate_env


class GreedyResidualPPOTrainer:
    def __init__(self, policy: Any, scenarios: Sequence[Any], config: Dict[str, Any]):
        self.policy = policy
        self.scenarios = list(scenarios)
        self.config = dict(config)
        self.rng = random.Random(int(config["seed"]))
        self.scenario_order = list(range(len(self.scenarios)))
        self.rng.shuffle(self.scenario_order)
        self.scenario_cursor = 0
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=float(config["learning_rate"])
        )
        self.current_env = None
        self.current_scenario = None
        self.current_observation = None
        self.current_episode_reward = 0.0
        self.current_episode_step = 0
        self.current_episode_index = -1
        self.last_cost_snapshot: Dict[str, float] = {}
        self.environment_steps = 0
        self.episodes_completed = 0
        self.episode_rows: List[Dict[str, Any]] = []
        self.step_rows: List[Dict[str, Any]] = []
        self.rank_pairs = list(self.config.get("rank_pairs", []))
        self.rank_metadata = list(self.config.get("rank_metadata", []))
        self.rank_loss_coefficient = float(self.config.get("rank_loss_coefficient", 0.0))
        self.rank_sampler = CyclicGroupedRankSampler(self.rank_pairs, self.rank_metadata, int(config["seed"])+1000003, 32) if self.rank_pairs else None

    def sample_balanced_rank_batch(self, batch_size: int = 32):
        """Sample balanced rank tasks without letting one parent dominate."""
        if self.rank_sampler is not None:
            return self.rank_sampler.next_batch(batch_size)
        if not self.rank_pairs: return ([], {})
        groups = {"beneficial": [], "safe_over_harmful": [], "candidate": []}
        for i, meta in enumerate(self.rank_metadata):
            if int(meta.get("best_operator_id", -1)) == int(meta.get("worst_operator_id", -2)):
                groups["candidate"].append(i)
            elif meta.get("best_label") == "beneficial":
                groups["beneficial"].append(i)
            else:
                groups["safe_over_harmful"].append(i)
        selected=[]; used_parents=set()
        while len(selected)<min(int(batch_size),len(self.rank_pairs)):
            progressed=False
            for name in ("beneficial","safe_over_harmful","candidate"):
                pool=groups[name]
                for idx in pool:
                    parent=self.rank_metadata[idx].get("scenario_id") if idx<len(self.rank_metadata) else None
                    if parent not in used_parents or len(selected)>=batch_size-3:
                        if idx not in selected: selected.append(idx); used_parents.add(parent); progressed=True; break
                if len(selected)>=batch_size: break
            if not progressed: break
        if len(selected)<min(int(batch_size),len(self.rank_pairs)):
            selected.extend(i for i in range(len(self.rank_pairs)) if i not in selected[:batch_size-len(selected)])
        return [self.rank_pairs[i] for i in selected[:batch_size]], {'sample_ids':selected[:batch_size]}

    def run_update(self, update: int) -> Dict[str, Any]:
        rollout = self._collect_rollout(update)
        buffer = rollout["buffer"]
        validation = buffer.validate_basic_consistency()
        if not validation["ok"]:
            raise RuntimeError(f"GR training buffer validation failed: {validation['errors']}")

        first_loss = compute_greedy_residual_ppo_loss_tensors(
            policy=self.policy,
            rollout_buffer=buffer,
            clip_eps=float(self.config["clip_range"]),
            value_coef=float(self.config["value_coefficient"]),
            entropy_coef=float(self.config["entropy_coefficient"]),
            gamma=float(self.config["gamma"]),
            gae_lambda=float(self.config["gae_lambda"]),
        )
        if first_loss["max_ratio_deviation_from_1"] > 1.0e-6:
            raise RuntimeError(
                "old/new logprob mismatch before PPO update: "
                f"{first_loss['max_ratio_deviation_from_1']}"
            )
        path_rows = _path_advantage_rows(buffer.as_list(), first_loss, update)
        gate_before = _parameter_snapshot(self.policy, "gate_scorer")
        epoch_rows = []
        gradient_rows = []
        rank_batch, rank_sampling_row = self.sample_balanced_rank_batch(32) if self.rank_pairs and self.rank_loss_coefficient > 0.0 else ([], {})
        for epoch in range(int(self.config["ppo_epochs"])):
            loss = compute_greedy_residual_ppo_loss_tensors(
                policy=self.policy,
                rollout_buffer=buffer,
                clip_eps=float(self.config["clip_range"]),
                value_coef=float(self.config["value_coefficient"]),
                entropy_coef=float(self.config["entropy_coefficient"]),
                gamma=float(self.config["gamma"]),
                gae_lambda=float(self.config["gae_lambda"]),
            )
            ppo_loss_tensor = loss["total_loss_tensor"]
            rank_payload = {}
            if self.rank_pairs and self.rank_loss_coefficient > 0.0:
                op_rank = compute_operator_value_rank_loss(self.policy, rank_batch)
                cand_rank = compute_candidate_value_rank_loss(self.policy, rank_batch)
                rank_loss_tensor = ppo_loss_tensor.new_zeros(())
                if op_rank["loss_tensor"] is not None: rank_loss_tensor = rank_loss_tensor + op_rank["loss_tensor"]
                if cand_rank["loss_tensor"] is not None: rank_loss_tensor = rank_loss_tensor + cand_rank["loss_tensor"]
                rank_payload = {"operator": op_rank, "candidate": cand_rank}
            else:
                rank_loss_tensor = ppo_loss_tensor.new_zeros(())
            total_update_loss = ppo_loss_tensor + self.rank_loss_coefficient * rank_loss_tensor
            self.optimizer.zero_grad(set_to_none=True)
            total_update_loss.backward()
            gradients = {
                "gate_gradient_norm": _gradient_norm(self.policy, "gate_scorer"),
                "operator_gradient_norm": _gradient_norm(self.policy, "operator_scorer"),
                "candidate_gradient_norm": _gradient_norm(self.policy, "candidate_scorer"),
                "value_gradient_norm": _gradient_norm(self.policy, "value_head"),
            }
            if not all(math.isfinite(float(value)) for value in gradients.values()):
                raise RuntimeError(f"non-finite gradient at update={update}, epoch={epoch}")
            total_gradient_norm = float(torch.nn.utils.clip_grad_norm_(
                self.policy.parameters(), float(self.config["max_grad_norm"])
            ).item())
            if not math.isfinite(total_gradient_norm):
                raise RuntimeError(f"non-finite total gradient norm at update={update}, epoch={epoch}")
            self.optimizer.step()
            epoch_rows.append({
                "policy_loss": loss["policy_loss"],
                "value_loss": loss["value_loss"],
                "entropy_loss": loss["entropy_loss"],
                "total_loss": loss["total_loss"],
                "rank_loss": float(rank_loss_tensor.detach().item()),
                "operator_rank_loss": float(rank_payload["operator"]["loss_tensor"].detach().item()) if rank_payload and rank_payload.get("operator",{}).get("loss_tensor") is not None else 0.0,
                "candidate_rank_loss": float(rank_payload["candidate"]["loss_tensor"].detach().item()) if rank_payload and rank_payload.get("candidate",{}).get("loss_tensor") is not None else 0.0,
                "rank_sampling": rank_sampling_row,
                "rank_loss_coefficient": self.rank_loss_coefficient,
                "total_update_loss": float(total_update_loss.detach().item()),
                "approximate_KL": loss["approx_kl"],
                "clip_fraction": loss["clip_fraction"],
                "mean_entropy": loss["mean_entropy"],
                "total_gradient_norm": total_gradient_norm,
            })
            gradient_rows.append({"update": update, "epoch": epoch, **gradients, "total_gradient_norm": total_gradient_norm})
        gate_parameter_change = _parameter_change_norm(self.policy, "gate_scorer", gate_before)
        update_episodes = rollout["completed_episode_rows"]
        update_row = {
            "update": int(update),
            "environment_steps": int(self.environment_steps),
            "episodes_completed": int(self.episodes_completed),
            "episodes_completed_in_update": len(update_episodes),
            "mean_episode_reward": _mean([row["episode_reward"] for row in update_episodes]),
            "mean_episode_final_J": _mean([row["final_J"] for row in update_episodes]),
            "feasible_rate": _mean([row["feasible"] for row in update_episodes]),
            "policy_loss": _mean([row["policy_loss"] for row in epoch_rows]),
            "value_loss": _mean([row["value_loss"] for row in epoch_rows]),
            "total_loss": _mean([row["total_loss"] for row in epoch_rows]),
            "entropy_bonus": _mean([row["mean_entropy"] for row in epoch_rows]),
            "approximate_KL": _mean([row["approximate_KL"] for row in epoch_rows]),
            "clip_fraction": _mean([row["clip_fraction"] for row in epoch_rows]),
            "explained_variance": _explained_variance(first_loss["returns"], first_loss["current_values"]),
            "learning_rate": float(self.config["learning_rate"]),
            "total_gradient_norm": _mean([row["total_gradient_norm"] for row in epoch_rows]),
            **rollout["gate_summary"],
            **rollout["residual_summary"],
            "gate_gradient_norm": _mean([row["gate_gradient_norm"] for row in gradient_rows]),
            "operator_gradient_norm": _mean([row["operator_gradient_norm"] for row in gradient_rows]),
            "candidate_gradient_norm": _mean([row["candidate_gradient_norm"] for row in gradient_rows]),
            "gate_parameter_change_norm": gate_parameter_change,
            **rollout["cost_delta"],
            "pre_update_max_ratio_deviation_from_1": first_loss["max_ratio_deviation_from_1"],
        }
        for path_row in path_rows:
            if path_row["path"] == "ACCEPT_GREEDY":
                update_row["accept_path_mean_advantage"] = path_row["mean_advantage"]
                update_row["accept_path_positive_advantage_rate"] = path_row["positive_advantage_rate"]
                update_row["accept_sample_fraction"] = path_row["sample_fraction"]
            else:
                update_row["intervene_path_mean_advantage"] = path_row["mean_advantage"]
                update_row["intervene_path_positive_advantage_rate"] = path_row["positive_advantage_rate"]
                update_row["intervene_sample_fraction"] = path_row["sample_fraction"]
        return {
            "update_row": update_row,
            "path_rows": path_rows,
            "gradient_rows": gradient_rows,
            "new_episode_rows": update_episodes,
            "new_step_rows": rollout["step_rows"],
            "cost_row": {"update": int(update), **rollout["cost_delta"]},
        }

    def _collect_rollout(self, update: int) -> Dict[str, Any]:
        buffer = GreedyResidualRolloutBuffer()
        rollout_step_rows: List[Dict[str, Any]] = []
        completed_episode_rows: List[Dict[str, Any]] = []
        decisions = []
        cost_delta: Counter = Counter()
        empty_residual_branch_count = 0
        illegal_action_count = 0
        for _ in range(int(self.config["rollout_steps"])):
            self._ensure_active_episode()
            observation = self.current_observation
            forced_gate_id = self.config.get("forced_gate_id")
            effective_forced_gate = None if forced_gate_id is None or not any(observation.residual_flat_action_mask) else int(forced_gate_id)
            decision = self.policy.forward_observation(
                observation,
                deterministic=False,
                forced_gate_id=effective_forced_gate,
            )
            if decision.intervention_selected and not any(observation.residual_flat_action_mask):
                empty_residual_branch_count += 1
            previous_J = float(self.current_env.current_J)
            _, reward, done, info = self.current_env.step(int(decision.flat_action_index))
            illegal_action_count += 1 if bool(info.get("illegal", False)) else 0
            if illegal_action_count > 0 or empty_residual_branch_count > 0:
                raise RuntimeError(
                    f"unsafe training transition: illegal={illegal_action_count}, "
                    f"empty_residual={empty_residual_branch_count}"
                )
            costs = self.current_env.get_cost_metrics()
            delta = _counter_delta(costs, self.last_cost_snapshot)
            cost_delta.update(delta)
            self.last_cost_snapshot = {
                key: float(value) for key, value in costs.items() if isinstance(value, (int, float))
            }
            self.current_episode_reward += float(reward)
            step = step_from_observation_decision(
                observation=observation,
                decision=decision,
                reward=reward,
                done=done,
                previous_J=previous_J,
                current_J=float(info.get("current_J", self.current_env.current_J)),
                remaining_ops=int(info.get("remaining_ops", 0)),
                valid_action_count=int(info.get("valid_action_count", self.current_env.valid_action_count())),
                valid_operator_count=sum(observation.original_operator_mask),
                info=info,
                episode_index=self.current_episode_index,
                step_index=self.current_episode_step,
            )
            buffer.add(step)
            decisions.append(decision)
            rollout_step_rows.append({
                "update": int(update),
                "environment_step": int(self.environment_steps + 1),
                "episode_index": int(self.current_episode_index),
                "scenario_id": self.current_scenario.scenario_id,
                "instance_name": self.current_scenario.instance_name,
                "episode_step": int(self.current_episode_step),
                "gate_id": int(decision.gate_id),
                "gate_name": decision.gate_name,
                "accept_probability": decision.gate_probs[0],
                "intervention_probability": decision.gate_probs[1],
                "gate_logit_accept": decision.gate_logits[0],
                "gate_logit_intervene": decision.gate_logits[1],
                "gate_entropy": decision.gate_entropy,
                "operator_entropy": decision.operator_entropy,
                "candidate_entropy": decision.candidate_entropy,
                "operator_name": decision.selected_operator_name,
                "candidate_rank": decision.selected_candidate_rank,
                "flat_action_index": decision.flat_action_index,
                "greedy_flat_action_index": observation.greedy_flat_action_index,
                "reward": reward,
                "previous_J": previous_J,
                "current_J": info.get("current_J", self.current_env.current_J),
                "value": decision.value,
                "done": int(done),
                "legal_candidate_count": sum(observation.original_flat_action_mask),
                "legal_operator_count": sum(observation.original_operator_mask),
            })
            self.environment_steps += 1
            self.current_episode_step += 1
            if done:
                final_result = self.current_env.final_result()
                episode_row = {
                    "completed_at_update": int(update),
                    "episode_index": int(self.current_episode_index),
                    "scenario_id": self.current_scenario.scenario_id,
                    "instance_name": self.current_scenario.instance_name,
                    "episode_steps": int(self.current_episode_step),
                    "episode_reward": float(self.current_episode_reward),
                    "feasible": int(bool(final_result.get("feasible"))),
                    "final_J": final_result.get("final_J"),
                    "illegal_action_count": int(final_result.get("invalid_action_count", 0)),
                    "remaining_ops": int(final_result.get("remaining_ops", 0)),
                    "stop_reason": final_result.get("stop_reason", ""),
                }
                completed_episode_rows.append(episode_row)
                self.episode_rows.append(episode_row)
                self.episodes_completed += 1
                self.current_env = None
                self.current_scenario = None
                self.current_observation = None
            else:
                self.current_observation = build_greedy_residual_observation_from_env(
                    self.current_env
                )
        if self.current_env is not None and not self.current_env.done:
            bootstrap_value = self.policy.evaluate_value(self.current_observation)
            buffer.set_bootstrap(bootstrap_value, False, self.current_observation)
        else:
            buffer.set_bootstrap(0.0, True, None)
        self.step_rows.extend(rollout_step_rows)
        _assert_rollout_cost_zero(cost_delta)
        return {
            "buffer": buffer,
            "step_rows": rollout_step_rows,
            "completed_episode_rows": completed_episode_rows,
            "gate_summary": _gate_summary(decisions),
            "residual_summary": {
                **_residual_summary(decisions),
                "empty_residual_branch_count": empty_residual_branch_count,
                "illegal_action_count": illegal_action_count,
            },
            "cost_delta": {
                "candidate_annotation_rollout_count": int(cost_delta.get("candidate_annotation_rollout_count", 0)),
                "rollout_candidate_evaluation_count": int(cost_delta.get("rollout_candidate_evaluation_count", 0)),
                "right_shift_completion_count_for_candidate_ranking": int(
                    cost_delta.get("right_shift_completion_count_for_candidate_ranking", 0)
                ),
                "state_objective_snapshot_completion_count": int(
                    cost_delta.get("state_objective_snapshot_completion_count", 0)
                ),
            },
        }

    def _ensure_active_episode(self) -> None:
        if self.current_env is not None:
            return
        if self.scenario_cursor >= len(self.scenario_order):
            self.rng.shuffle(self.scenario_order)
            self.scenario_cursor = 0
        scenario_index = self.scenario_order[self.scenario_cursor]
        self.scenario_cursor += 1
        self.current_scenario = self.scenarios[scenario_index]
        factory = self.config.get("environment_factory")
        if factory is not None:
            self.current_env = factory(
                self.current_scenario,
                max_steps=int(self.config["max_episode_steps"]),
                reward_mode=str(self.config.get("reward_mode", "legacy")),
            )
        else:
            self.current_env = make_immediate_env(
                self.current_scenario,
                max_steps=int(self.config["max_episode_steps"]),
                reward_mode=str(self.config.get("reward_mode", "legacy")),
                counterfactual_reward_scale=float(self.config.get("counterfactual_reward_scale", 0.25)),
            )
        self.current_observation = build_greedy_residual_observation_from_env(self.current_env)
        self.current_episode_reward = 0.0
        self.current_episode_step = 0
        self.current_episode_index += 1
        self.last_cost_snapshot = {}


def _gate_summary(decisions):
    accept_count = sum(1 for decision in decisions if int(decision.gate_id) == 0)
    intervention_count = len(decisions) - accept_count
    return {
        "gate_accept_count": accept_count,
        "gate_intervention_count": intervention_count,
        "intervention_rate": intervention_count / len(decisions) if decisions else 0.0,
        "mean_accept_probability": _mean([decision.gate_probs[0] for decision in decisions]),
        "mean_intervention_probability": _mean([decision.gate_probs[1] for decision in decisions]),
        "gate_logit_accept_mean": _mean([decision.gate_logits[0] for decision in decisions]),
        "gate_logit_intervene_mean": _mean([decision.gate_logits[1] for decision in decisions]),
        "gate_logit_gap_mean": _mean([
            decision.gate_logits[0] - decision.gate_logits[1] for decision in decisions
        ]),
        "gate_entropy": _mean([decision.gate_entropy for decision in decisions]),
    }


def _residual_summary(decisions):
    interventions = [decision for decision in decisions if decision.intervention_selected]
    operator_usage = Counter(decision.selected_operator_name for decision in interventions)
    rank_usage = Counter(int(decision.selected_candidate_rank) for decision in interventions)
    return {
        "intervention_operator_usage": json.dumps(operator_usage, ensure_ascii=False, sort_keys=True),
        "intervention_candidate_rank_mean": _mean([
            decision.selected_candidate_rank for decision in interventions
        ]),
        "intervention_candidate_rank_distribution": json.dumps(
            rank_usage, ensure_ascii=False, sort_keys=True
        ),
        "operator_entropy_on_intervention": _mean([
            decision.operator_entropy for decision in interventions
        ]),
        "candidate_entropy_on_intervention": _mean([
            decision.candidate_entropy for decision in interventions
        ]),
    }


def _path_advantage_rows(steps, loss, update):
    rows = []
    total_count = len(steps)
    for gate_id, path_name in ((0, "ACCEPT_GREEDY"), (1, "INTERVENE")):
        indices = [index for index, step in enumerate(steps) if int(step.gate_id) == gate_id]
        advantages = [loss["advantages_after_norm"][index] for index in indices]
        returns = [loss["returns"][index] for index in indices]
        rewards = [steps[index].reward for index in indices]
        values = [steps[index].value for index in indices]
        value_errors = [
            abs(float(loss["returns"][index]) - float(steps[index].value)) for index in indices
        ]
        rows.append({
            "update": int(update),
            "path": path_name,
            "sample_count": len(indices),
            "sample_fraction": len(indices) / total_count if total_count else 0.0,
            "mean_advantage": _mean(advantages),
            "median_advantage": _median(advantages),
            "advantage_std": _std(advantages),
            "positive_advantage_rate": _mean([float(value) > 0.0 for value in advantages]),
            "mean_return": _mean(returns),
            "mean_reward": _mean(rewards),
            "mean_value": _mean(values),
            "value_error": _mean(value_errors),
        })
    return rows


def _counter_delta(current, previous):
    return {
        key: float(value) - float(previous.get(key, 0.0))
        for key, value in current.items()
        if isinstance(value, (int, float))
    }


def _assert_rollout_cost_zero(costs):
    for key in (
        "candidate_annotation_rollout_count",
        "rollout_candidate_evaluation_count",
        "right_shift_completion_count_for_candidate_ranking",
    ):
        if int(costs.get(key, 0)) != 0:
            raise RuntimeError(f"hidden candidate rollout detected: {key}={costs.get(key)}")


def _parameter_snapshot(model, prefix):
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if name.startswith(prefix)
    }


def _parameter_change_norm(model, prefix, before):
    squared = 0.0
    for name, parameter in model.named_parameters():
        if name.startswith(prefix):
            difference = parameter.detach() - before[name]
            squared += float(torch.sum(difference * difference).item())
    return math.sqrt(squared)


def _gradient_norm(model, prefix):
    squared = 0.0
    for name, parameter in model.named_parameters():
        if name.startswith(prefix) and parameter.grad is not None:
            squared += float(torch.sum(parameter.grad.detach() ** 2).item())
    return math.sqrt(squared)


def _explained_variance(returns, values):
    if not returns:
        return 0.0
    mean_return = _mean(returns)
    variance = _mean([(float(value) - mean_return) ** 2 for value in returns])
    if variance <= 1.0e-12:
        return 0.0
    errors = [float(ret) - float(value) for ret, value in zip(returns, values)]
    mean_error = _mean(errors)
    error_variance = _mean([(error - mean_error) ** 2 for error in errors])
    return 1.0 - error_variance / variance


def _mean(values):
    clean = [float(value) for value in values if value is not None]
    return sum(clean) / len(clean) if clean else 0.0


def _median(values):
    clean = [float(value) for value in values if value is not None]
    return float(statistics.median(clean)) if clean else 0.0


def _std(values):
    clean = [float(value) for value in values if value is not None]
    return float(statistics.pstdev(clean)) if len(clean) > 1 else 0.0

