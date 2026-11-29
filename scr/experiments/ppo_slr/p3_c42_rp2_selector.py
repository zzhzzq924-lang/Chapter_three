"""All-candidate Relative-IG selector for C42-RP2."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from torch import nn

from greedy_residual_action_space import INTERVENE
from relative_ig_acceptance_gate import RelativeIGAcceptanceGate


@dataclass
class SelectionDecision:
    flat_action_index: int
    is_ig: bool
    reason: str
    predicted_gain: float
    scored_candidates: List[Dict[str, Any]]


class RelativeIGSelector(nn.Module):
    """Score every legal non-equivalent residual before comparing with IG=0."""

    def __init__(self, base: nn.Module, epsilon: float = 1.0e-6, hidden_dim: int = 64):
        super().__init__()
        self.base = base
        self.epsilon = float(epsilon)
        dim = int(base.hidden_dim + base.operator_feature_dim + base.candidate_feature_dim + 2)
        self.gain_head = nn.Sequential(nn.Linear(dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self._equivalence_cache: Dict[tuple, bool] = {}
        self.score_override: Optional[Dict[int, float]] = None

    @staticmethod
    def state_dict_hash(state_dict: Dict[str, torch.Tensor]) -> str:
        h = hashlib.sha256()
        for name, value in sorted(state_dict.items()):
            h.update(name.encode("utf-8")); h.update(value.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def _candidate_rows(self, obs: Any) -> List[Dict[str, Any]]:
        rows = []
        for op, op_ok in enumerate(obs.residual_operator_mask):
            if not op_ok: continue
            masks = obs.residual_candidate_masks_by_operator.get(op, [])
            feats = obs.candidate_features_by_operator.get(op, [])
            for can, ok in enumerate(masks):
                if not ok: continue
                if can >= len(feats): raise RuntimeError("candidate mask/feature mismatch")
                flat = int(round(float(feats[can][0])))
                if tuple(map(int, obs.action_view.original_view.from_flat_index(flat))) != (int(op), int(can)):
                    raise RuntimeError("original flat/operator/candidate roundtrip mismatch")
                if flat == int(obs.greedy_flat_action_index) or not obs.original_flat_action_mask[flat]:
                    raise RuntimeError("residual candidate maps to IG or illegal flat")
                rows.append({"operator": int(op), "candidate": int(can), "flat": flat})
        return rows

    def _is_equivalent(self, env: Any, ig: int, flat: int) -> bool:
        if env is None: return False
        fp = RelativeIGAcceptanceGate._state_fingerprint(env); key = (fp, int(ig), int(flat))
        if key not in self._equivalence_cache:
            self._equivalence_cache[key] = RelativeIGAcceptanceGate(max_steps=getattr(env, "max_repair_steps", 100), mode="G0", cache_size=0)._equivalent_next_state(env, ig, flat)
        return self._equivalence_cache[key]

    def _gain_tensor(self, obs: Any, op: int, can: int) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        payload = self.base.evaluate_action_logprob_tensor(obs, INTERVENE, int(op), int(can))
        device = next(self.parameters()).device
        global_x = torch.tensor(obs.global_features, dtype=torch.float32, device=device).unsqueeze(0)
        global_embedding = self.base.global_encoder(global_x).squeeze(0)
        op_feat = torch.tensor(obs.operator_features[op], dtype=torch.float32, device=device)
        can_feat = torch.tensor(obs.candidate_features_by_operator[op][can], dtype=torch.float32, device=device).unsqueeze(0)
        can_feat = self.base._align_candidate_features(can_feat).squeeze(0)
        gain_input = torch.cat([global_embedding, op_feat, can_feat,
                                payload["new_operator_logprob"].reshape(1),
                                payload["new_candidate_logprob"].reshape(1)], dim=0)
        predicted = self.gain_head(gain_input).squeeze(-1)
        return predicted, payload

    def score_candidates(self, obs: Any, env: Any = None, include_equivalent: bool = False) -> List[Dict[str, Any]]:
        ig = int(obs.greedy_flat_action_index); scored = []
        for row in self._candidate_rows(obs):
            equivalent = self._is_equivalent(env, ig, row["flat"])
            if equivalent and not include_equivalent: continue
            gain, payload = self._gain_tensor(obs, row["operator"], row["candidate"])
            if self.score_override is not None and row["flat"] in self.score_override:
                gain = gain * 0.0 + float(self.score_override[row["flat"]])
            move = env.get_candidate_actions()[row["flat"]] if env is not None else None
            scored.append({
                **row, "predicted_gain_tensor": gain, "predicted_gain": float(gain.detach().cpu()),
                "operator_score_tensor": payload["new_operator_logprob"],
                "candidate_score_tensor": payload["new_candidate_logprob"],
                "operator_score": float(payload["new_operator_logprob"].detach().cpu()),
                "candidate_score": float(payload["new_candidate_logprob"].detach().cpu()),
                "policy_score": float((payload["new_operator_logprob"] + payload["new_candidate_logprob"]).detach().cpu()),
                "equivalent_to_ig": bool(equivalent),
                "action_key": None if move is None else "|".join(map(str, (move.action_type, move.operation_id, int(move.target_machine), int(move.insertion_start), int(move.insertion_end)))),
                "action_type": None if move is None else str(move.action_type),
                "target_machine": None if move is None else int(move.target_machine),
            })
        return scored

    def select_action(self, env: Any, obs: Any) -> SelectionDecision:
        ig = int(obs.greedy_flat_action_index)
        if not any(obs.residual_flat_action_mask):
            return SelectionDecision(ig, True, "no_residual_space", 0.0, [])
        scored = self.score_candidates(obs, env=env, include_equivalent=False)
        eligible = [x for x in scored if x["predicted_gain"] > self.epsilon]
        if not eligible:
            return SelectionDecision(ig, True, "no_strict_positive_predicted_gain", 0.0, self.serializable_scores(scored))
        best = max(eligible, key=lambda x: (x["predicted_gain"], x["policy_score"], -x["flat"]))
        return SelectionDecision(int(best["flat"]), False, "max_positive_relative_ig_gain",
                                 float(best["predicted_gain"]), self.serializable_scores(scored))

    @staticmethod
    def serializable_scores(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [{k: v for k, v in row.items() if not k.endswith("_tensor")} for row in rows]


