"""Greedy-Residual Hierarchical Mask-PPO policy used by P2 smoke tests."""

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional

import torch
from torch import nn
from torch.distributions import Categorical

from greedy_residual_action_space import ACCEPT_GREEDY, GATE_NAMES, INTERVENE
from hierarchical_policy_network import HierarchicalPolicyNetwork


@dataclass
class GreedyResidualPolicyDecision:
    gate_logits: List[float]
    masked_gate_logits: List[float]
    gate_probs: List[float]
    gate_id: int
    gate_name: str
    gate_logprob: float
    gate_entropy: float
    intervention_selected: bool
    residual_branch_sampled: bool
    operator_logits: List[float]
    masked_operator_logits: List[float]
    operator_probs: List[float]
    operator_id: int
    selected_operator_name: str
    operator_logprob: float
    operator_entropy: float
    candidate_logits: List[float]
    masked_candidate_logits: List[float]
    candidate_probs: List[float]
    candidate_id: int
    candidate_logprob: float
    candidate_entropy: float
    flat_action_index: int
    total_logprob: float
    total_entropy: float
    value: float
    selected_action_equals_greedy: bool
    selected_candidate_rank: int
    greedy_flat_action_index: int
    gate_selection_time: float
    operator_candidate_selection_time: float


@dataclass
class GreedyResidualLogprobEvaluation:
    new_gate_logprob: float
    new_operator_logprob: float
    new_candidate_logprob: float
    new_total_logprob: float
    gate_entropy: float
    operator_entropy: float
    candidate_entropy: float
    total_entropy: float
    gate_probs: List[float]
    operator_probs: List[float]
    candidate_probs: List[float]
    value: float


class GreedyResidualHierarchicalPolicyNetwork(HierarchicalPolicyNetwork):
    """Legacy-compatible HM heads plus an isolated two-action Gate head."""

    def __init__(
        self,
        global_feature_dim: int,
        operator_feature_dim: int,
        candidate_feature_dim: int,
        gate_feature_dim: int,
        hidden_dim: int = 64,
        mask_value: float = -1.0e9,
        seed: int = 7,
        gate_accept_prior: Optional[float] = None,
    ):
        super().__init__(
            global_feature_dim=global_feature_dim,
            operator_feature_dim=operator_feature_dim,
            candidate_feature_dim=candidate_feature_dim,
            hidden_dim=hidden_dim,
            mask_value=mask_value,
            seed=seed,
        )
        self.gate_feature_dim = int(gate_feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.gate_scorer = nn.Sequential(
            nn.Linear(hidden_dim + gate_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, len(GATE_NAMES)),
        )
        if gate_accept_prior is not None:
            self.initialize_gate_prior(float(gate_accept_prior))

    def initialize_gate_prior(self, accept_probability: float) -> None:
        if not 0.0 < float(accept_probability) < 1.0:
            raise ValueError("accept_probability must be in (0, 1)")
        final_layer = self.gate_scorer[-1]
        if not isinstance(final_layer, nn.Linear) or final_layer.out_features != len(GATE_NAMES):
            raise RuntimeError("unexpected Gate final layer structure")
        intervene_probability = 1.0 - float(accept_probability)
        with torch.no_grad():
            final_layer.weight.zero_()
            final_layer.bias.copy_(torch.tensor([
                math.log(float(accept_probability)),
                math.log(float(intervene_probability)),
            ], dtype=final_layer.bias.dtype, device=final_layer.bias.device))

    @torch.no_grad()
    def forward_observation(
        self,
        observation: Any,
        deterministic: bool = False,
        forced_gate_id: Optional[int] = None,
    ) -> GreedyResidualPolicyDecision:
        payload = self._evaluate_path_tensors(
            observation=observation,
            gate_id=None,
            operator_id=None,
            candidate_id=None,
            deterministic=deterministic,
            forced_gate_id=forced_gate_id,
            sample_action=True,
        )
        return GreedyResidualPolicyDecision(
            gate_logits=self._tolist(payload["gate_logits"]),
            masked_gate_logits=self._tolist(payload["masked_gate_logits"]),
            gate_probs=self._tolist(payload["gate_probs"]),
            gate_id=int(payload["gate_id"]),
            gate_name=GATE_NAMES[int(payload["gate_id"])],
            gate_logprob=float(payload["gate_logprob"].item()),
            gate_entropy=float(payload["gate_entropy"].item()),
            intervention_selected=bool(payload["gate_id"] == INTERVENE),
            residual_branch_sampled=bool(payload["gate_id"] == INTERVENE),
            operator_logits=self._tolist(payload["operator_logits"]),
            masked_operator_logits=self._tolist(payload["masked_operator_logits"]),
            operator_probs=self._tolist(payload["operator_probs"]),
            operator_id=int(payload["operator_id"]),
            selected_operator_name=str(observation.operator_names[int(payload["operator_id"])]),
            operator_logprob=float(payload["operator_logprob"].item()),
            operator_entropy=float(payload["operator_entropy"].item()),
            candidate_logits=self._tolist(payload["candidate_logits"]),
            masked_candidate_logits=self._tolist(payload["masked_candidate_logits"]),
            candidate_probs=self._tolist(payload["candidate_probs"]),
            candidate_id=int(payload["candidate_id"]),
            candidate_logprob=float(payload["candidate_logprob"].item()),
            candidate_entropy=float(payload["candidate_entropy"].item()),
            flat_action_index=int(payload["flat_action_index"]),
            total_logprob=float(payload["total_logprob"].item()),
            total_entropy=float(payload["total_entropy"].item()),
            value=float(payload["value"].item()),
            selected_action_equals_greedy=bool(
                int(payload["flat_action_index"]) == int(observation.greedy_flat_action_index)
            ),
            selected_candidate_rank=int(
                observation.candidate_ranks_by_flat_action.get(int(payload["flat_action_index"]), 0)
            ),
            greedy_flat_action_index=int(observation.greedy_flat_action_index),
            gate_selection_time=float(payload.get("gate_selection_time", 0.0)),
            operator_candidate_selection_time=float(
                payload.get("operator_candidate_selection_time", 0.0)
            ),
        )

    @torch.no_grad()
    def evaluate_action_logprob(
        self,
        observation: Any,
        gate_id: int,
        operator_id: int,
        candidate_id: int,
    ) -> GreedyResidualLogprobEvaluation:
        payload = self.evaluate_action_logprob_tensor(
            observation=observation,
            gate_id=gate_id,
            operator_id=operator_id,
            candidate_id=candidate_id,
        )
        return GreedyResidualLogprobEvaluation(
            new_gate_logprob=float(payload["new_gate_logprob"].item()),
            new_operator_logprob=float(payload["new_operator_logprob"].item()),
            new_candidate_logprob=float(payload["new_candidate_logprob"].item()),
            new_total_logprob=float(payload["new_total_logprob"].item()),
            gate_entropy=float(payload["gate_entropy"].item()),
            operator_entropy=float(payload["operator_entropy"].item()),
            candidate_entropy=float(payload["candidate_entropy"].item()),
            total_entropy=float(payload["total_entropy"].item()),
            gate_probs=self._tolist(payload["gate_probs"]),
            operator_probs=self._tolist(payload["operator_probs"]),
            candidate_probs=self._tolist(payload["candidate_probs"]),
            value=float(payload["value"].item()),
        )

    def evaluate_action_logprob_tensor(
        self,
        observation: Any,
        gate_id: int,
        operator_id: int,
        candidate_id: int,
    ) -> Dict[str, Any]:
        return self._evaluate_path_tensors(
            observation=observation,
            gate_id=int(gate_id),
            operator_id=int(operator_id),
            candidate_id=int(candidate_id),
            deterministic=True,
            forced_gate_id=None,
            sample_action=False,
        )

    def _evaluate_path_tensors(
        self,
        observation: Any,
        gate_id: Optional[int],
        operator_id: Optional[int],
        candidate_id: Optional[int],
        deterministic: bool,
        forced_gate_id: Optional[int],
        sample_action: bool,
    ) -> Dict[str, Any]:
        evaluation_start = time.perf_counter()
        device = next(self.parameters()).device
        global_features = torch.tensor(
            observation.global_features, dtype=torch.float32, device=device
        ).unsqueeze(0)
        operator_features = torch.tensor(
            observation.operator_features, dtype=torch.float32, device=device
        )
        gate_features = torch.tensor(
            observation.gate_features, dtype=torch.float32, device=device
        )
        gate_mask = torch.tensor(observation.gate_mask, dtype=torch.bool, device=device)
        if gate_features.numel() != self.gate_feature_dim:
            raise ValueError(
                f"gate feature dimension mismatch: {gate_features.numel()} != {self.gate_feature_dim}"
            )
        if gate_mask.numel() != len(GATE_NAMES) or not bool(gate_mask.any()):
            raise ValueError("invalid or empty Gate mask")

        global_embedding = self.global_encoder(global_features).squeeze(0)
        value = self.value_head(global_embedding).squeeze(-1)
        stabilized_gate_features = torch.sign(gate_features) * torch.log1p(torch.abs(gate_features))
        gate_input = torch.cat([global_embedding, stabilized_gate_features], dim=0)
        gate_logits = self.gate_scorer(gate_input)
        masked_gate_logits = self._apply_mask(gate_logits, gate_mask)
        gate_distribution = Categorical(logits=masked_gate_logits)

        if sample_action:
            selected_gate_id = self._select_index(
                distribution=gate_distribution,
                masked_logits=masked_gate_logits,
                deterministic=deterministic,
                forced_index=forced_gate_id,
                mask=gate_mask,
                label="gate",
            )
        else:
            selected_gate_id = int(gate_id)
            self._validate_selected_index(selected_gate_id, gate_mask, "gate")
        gate_tensor = torch.tensor(selected_gate_id, dtype=torch.long, device=device)
        gate_logprob = gate_distribution.log_prob(gate_tensor)
        gate_entropy = gate_distribution.entropy()
        gate_selection_time = time.perf_counter() - evaluation_start

        empty = torch.empty(0, dtype=torch.float32, device=device)
        zero = global_embedding.sum() * 0.0
        if selected_gate_id == ACCEPT_GREEDY:
            selected_operator_id = int(observation.greedy_operator_id)
            selected_candidate_id = int(observation.greedy_candidate_id)
            if not sample_action:
                if int(operator_id) != selected_operator_id or int(candidate_id) != selected_candidate_id:
                    raise ValueError("ACCEPT path action does not match the saved frozen IG action")
            flat_action_index = int(observation.greedy_flat_action_index)
            return {
                "gate_logits": gate_logits,
                "masked_gate_logits": masked_gate_logits,
                "gate_probs": torch.softmax(masked_gate_logits, dim=0),
                "gate_id": selected_gate_id,
                "gate_logprob": gate_logprob,
                "gate_entropy": gate_entropy,
                "operator_logits": empty,
                "masked_operator_logits": empty,
                "operator_probs": empty,
                "operator_id": selected_operator_id,
                "operator_logprob": zero,
                "operator_entropy": zero,
                "candidate_logits": empty,
                "masked_candidate_logits": empty,
                "candidate_probs": empty,
                "candidate_id": selected_candidate_id,
                "candidate_logprob": zero,
                "candidate_entropy": zero,
                "flat_action_index": flat_action_index,
                "total_logprob": gate_logprob,
                "total_entropy": gate_entropy,
                "value": value,
                "new_gate_logprob": gate_logprob,
                "new_operator_logprob": zero,
                "new_candidate_logprob": zero,
                "new_total_logprob": gate_logprob,
                "gate_selection_time": gate_selection_time,
                "operator_candidate_selection_time": 0.0,
            }

        residual_start = time.perf_counter()
        residual_operator_mask = torch.tensor(
            observation.residual_operator_mask, dtype=torch.bool, device=device
        )
        if residual_operator_mask.numel() != operator_features.shape[0]:
            raise ValueError("residual operator mask length mismatch")
        if not bool(residual_operator_mask.any()):
            raise ValueError("INTERVENE entered an empty residual operator space")
        expanded_global = global_embedding.unsqueeze(0).expand(operator_features.shape[0], -1)
        operator_input = torch.cat([expanded_global, operator_features], dim=1)
        operator_logits = self._compute_operator_logits(global_embedding, operator_features, observation, residual_operator_mask)
        masked_operator_logits = self._apply_mask(operator_logits, residual_operator_mask)
        operator_distribution = Categorical(logits=masked_operator_logits)
        if sample_action:
            selected_operator_id = self._select_index(
                distribution=operator_distribution,
                masked_logits=masked_operator_logits,
                deterministic=deterministic,
                forced_index=None,
                mask=residual_operator_mask,
                label="residual operator",
            )
        else:
            selected_operator_id = int(operator_id)
            self._validate_selected_index(
                selected_operator_id, residual_operator_mask, "residual operator"
            )
        operator_tensor = torch.tensor(selected_operator_id, dtype=torch.long, device=device)
        operator_logprob = operator_distribution.log_prob(operator_tensor)
        operator_entropy = operator_distribution.entropy()

        candidate_rows = observation.candidate_features_by_operator.get(selected_operator_id, [])
        candidate_mask_values = observation.residual_candidate_masks_by_operator.get(
            selected_operator_id, []
        )
        if not candidate_rows:
            raise ValueError(f"residual operator {selected_operator_id} has no candidate rows")
        candidate_features = torch.tensor(candidate_rows, dtype=torch.float32, device=device)
        candidate_features = self._align_candidate_features(candidate_features)
        candidate_mask = torch.tensor(candidate_mask_values, dtype=torch.bool, device=device)
        if candidate_mask.numel() != candidate_features.shape[0] or not bool(candidate_mask.any()):
            raise ValueError(f"invalid residual candidate mask for operator {selected_operator_id}")

        selected_operator_features = operator_features[selected_operator_id].unsqueeze(0).expand(
            candidate_features.shape[0], -1
        )
        expanded_global_candidates = global_embedding.unsqueeze(0).expand(
            candidate_features.shape[0], -1
        )
        candidate_input = torch.cat(
            [expanded_global_candidates, selected_operator_features, candidate_features], dim=1
        )
        candidate_logits = self.candidate_scorer(candidate_input).squeeze(-1)
        masked_candidate_logits = self._apply_mask(candidate_logits, candidate_mask)
        candidate_distribution = Categorical(logits=masked_candidate_logits)
        if sample_action:
            selected_candidate_id = self._select_index(
                distribution=candidate_distribution,
                masked_logits=masked_candidate_logits,
                deterministic=deterministic,
                forced_index=None,
                mask=candidate_mask,
                label="residual candidate",
            )
        else:
            selected_candidate_id = int(candidate_id)
            self._validate_selected_index(
                selected_candidate_id, candidate_mask, "residual candidate"
            )
        candidate_tensor = torch.tensor(selected_candidate_id, dtype=torch.long, device=device)
        candidate_logprob = candidate_distribution.log_prob(candidate_tensor)
        candidate_entropy = candidate_distribution.entropy()
        flat_action_index = int(candidate_rows[selected_candidate_id][0])
        if flat_action_index == int(observation.greedy_flat_action_index):
            raise ValueError("INTERVENE selected the exact frozen IG flat action")

        total_logprob = gate_logprob + operator_logprob + candidate_logprob
        total_entropy = gate_entropy + operator_entropy + candidate_entropy
        return {
            "gate_logits": gate_logits,
            "masked_gate_logits": masked_gate_logits,
            "gate_probs": torch.softmax(masked_gate_logits, dim=0),
            "gate_id": selected_gate_id,
            "gate_logprob": gate_logprob,
            "gate_entropy": gate_entropy,
            "operator_logits": operator_logits,
            "masked_operator_logits": masked_operator_logits,
            "operator_probs": torch.softmax(masked_operator_logits, dim=0),
            "operator_id": selected_operator_id,
            "operator_logprob": operator_logprob,
            "operator_entropy": operator_entropy,
            "candidate_logits": candidate_logits,
            "masked_candidate_logits": masked_candidate_logits,
            "candidate_probs": torch.softmax(masked_candidate_logits, dim=0),
            "candidate_id": selected_candidate_id,
            "candidate_logprob": candidate_logprob,
            "candidate_entropy": candidate_entropy,
            "flat_action_index": flat_action_index,
            "total_logprob": total_logprob,
            "total_entropy": total_entropy,
            "value": value,
            "new_gate_logprob": gate_logprob,
            "new_operator_logprob": operator_logprob,
            "new_candidate_logprob": candidate_logprob,
            "new_total_logprob": total_logprob,
            "gate_selection_time": gate_selection_time,
            "operator_candidate_selection_time": time.perf_counter() - residual_start,
        }

    def _compute_operator_logits(self, global_embedding, operator_features, observation, residual_operator_mask):
        expanded_global = global_embedding.unsqueeze(0).expand(operator_features.shape[0], -1)
        return self.operator_scorer(torch.cat([expanded_global, operator_features], dim=1)).squeeze(-1)

    @staticmethod
    def _select_index(
        distribution: Categorical,
        masked_logits: torch.Tensor,
        deterministic: bool,
        forced_index: Optional[int],
        mask: torch.Tensor,
        label: str,
    ) -> int:
        if forced_index is not None:
            GreedyResidualHierarchicalPolicyNetwork._validate_selected_index(
                int(forced_index), mask, label
            )
            return int(forced_index)
        if deterministic:
            return int(torch.argmax(masked_logits).item())
        return int(distribution.sample().item())

    @staticmethod
    def _validate_selected_index(index: int, mask: torch.Tensor, label: str) -> None:
        if index < 0 or index >= int(mask.numel()):
            raise ValueError(f"{label} index out of range: {index}")
        if not bool(mask[index]):
            raise ValueError(f"{label} index is illegal under the saved mask: {index}")

