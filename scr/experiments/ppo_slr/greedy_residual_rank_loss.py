"""Training-only cross-operator/candidate ranking objectives for P3-C35.

This module never changes masks or the deployment Gate.  It compares the
joint conditional Residual log-probability (operator + candidate) for two
already validated legal actions in the same observation.
"""
from typing import Any, Dict, Iterable, Sequence, Tuple

import torch
import torch.nn.functional as F

from greedy_residual_action_space import INTERVENE


def joint_residual_logprob_tensor(policy: Any, observation: Any, operator_id: int, candidate_id: int) -> torch.Tensor:
    """Return log pi(op,candidate | INTERVENE,s) with the real masks applied."""
    payload = policy.evaluate_action_logprob_tensor(
        observation=observation,
        gate_id=INTERVENE,
        operator_id=int(operator_id),
        candidate_id=int(candidate_id),
    )
    return payload["new_operator_logprob"] + payload["new_candidate_logprob"]


def cross_operator_pairwise_rank_loss(
    policy: Any,
    pairs: Sequence[Tuple[Any, int, int, int, int, float]],
) -> Dict[str, Any]:
    """Compute -log sigmoid(logp_beneficial-logp_harmful).

    Each tuple is (observation, beneficial_operator, beneficial_candidate,
    harmful_operator, harmful_candidate, margin_weight).  Labels must come
    from same-state, same-continuation physically feasible evaluations.
    """
    if not pairs:
        raise ValueError("rank pair list is empty")
    losses = []
    rows = []
    for idx, (obs, bop, bcan, hop, hcan, weight) in enumerate(pairs):
        benefit_logp = joint_residual_logprob_tensor(policy, obs, bop, bcan)
        harm_logp = joint_residual_logprob_tensor(policy, obs, hop, hcan)
        diff = benefit_logp - harm_logp
        w = torch.as_tensor(float(weight), dtype=diff.dtype, device=diff.device).clamp_min(0.0)
        loss = -F.logsigmoid(diff) * w
        losses.append(loss)
        rows.append({"pair_index": idx, "logp_beneficial": benefit_logp, "logp_harmful": harm_logp, "logp_diff": diff})
    total = torch.stack(losses).mean()
    return {"loss_tensor": total, "pair_rows": rows, "pair_count": len(rows)}

def _masked_operator_logprob(policy, observation, operator_id, candidate_id):
    payload = policy.evaluate_action_logprob_tensor(observation=observation, gate_id=INTERVENE, operator_id=int(operator_id), candidate_id=int(candidate_id))
    return payload["new_operator_logprob"]

def _masked_candidate_logprob(policy, observation, operator_id, candidate_id):
    payload = policy.evaluate_action_logprob_tensor(observation=observation, gate_id=INTERVENE, operator_id=int(operator_id), candidate_id=int(candidate_id))
    return payload["new_candidate_logprob"]

def compute_operator_value_rank_loss(policy: Any, pairs: Sequence[Tuple[Any, int, int, int, int, float]]) -> Dict[str, Any]:
    """Rank only the Operator probabilities; Candidate log-prob is excluded."""
    if not pairs: return {"loss_tensor": None, "pair_count": 0, "pair_rows": []}
    losses=[]; rows=[]
    for obs,bop,bcan,hop,hcan,weight in pairs:
        if int(bop) == int(hop):
            continue
        better=_masked_operator_logprob(policy,obs,bop,bcan); worse=_masked_operator_logprob(policy,obs,hop,hcan)
        diff=better-worse; losses.append(-F.logsigmoid(diff)*float(weight)); rows.append({"operator_logp_diff":diff})
    if not losses:
        return {"loss_tensor":None,"pair_count":0,"pair_rows":rows,"mean_margin":None}
    margins=torch.stack([r["operator_logp_diff"] for r in rows])
    return {"loss_tensor":torch.stack(losses).mean(),"pair_count":len(losses),"pair_rows":rows,"mean_margin":margins.mean()}

def compute_candidate_value_rank_loss(policy: Any, pairs: Sequence[Tuple[Any, int, int, int, int, float]]) -> Dict[str, Any]:
    """Rank Candidate probabilities only for pairs sharing the same Operator."""
    rows=[]; losses=[]
    for obs,bop,bcan,hop,hcan,weight in pairs:
        if int(bop)!=int(hop): continue
        if int(bcan)==int(hcan): continue
        better=_masked_candidate_logprob(policy,obs,bop,bcan); worse=_masked_candidate_logprob(policy,obs,hop,hcan)
        diff=better-worse; losses.append(-F.logsigmoid(diff)*float(weight)); rows.append({"candidate_logp_diff":diff})
    if not losses: return {"loss_tensor":None,"pair_count":0,"pair_rows":rows}
    return {"loss_tensor":torch.stack(losses).mean(),"pair_count":len(losses),"pair_rows":rows,"mean_margin":torch.stack([r["candidate_logp_diff"] for r in rows]).mean()}


def rank_pretrain_step(policy: Any, optimizer: torch.optim.Optimizer, pairs: Sequence[Tuple[Any, int, int, int, int, float]]) -> Dict[str, float]:
    """One supervised ranking update; useful for the P3-C35 ability test."""
    with torch.no_grad():
        before = [float((joint_residual_logprob_tensor(policy, p[0], p[1], p[2]) - joint_residual_logprob_tensor(policy, p[0], p[3], p[4])).item()) for p in pairs]
    payload = cross_operator_pairwise_rank_loss(policy, pairs)
    optimizer.zero_grad(set_to_none=True)
    payload["loss_tensor"].backward()
    operator_norm = _gradient_norm(policy, "operator_scorer")
    candidate_norm = _gradient_norm(policy, "candidate_scorer")
    optimizer.step()
    with torch.no_grad():
        after = [float((joint_residual_logprob_tensor(policy, p[0], p[1], p[2]) - joint_residual_logprob_tensor(policy, p[0], p[3], p[4])).item()) for p in pairs]
    return {"loss": float(payload["loss_tensor"].detach().item()), "operator_gradient_norm": operator_norm, "candidate_gradient_norm": candidate_norm, "mean_logp_diff_before": sum(before)/len(before), "mean_logp_diff_after": sum(after)/len(after)}


def _gradient_norm(model: Any, prefix: str) -> float:
    squared = 0.0
    for name, parameter in model.named_parameters():
        if name.startswith(prefix) and parameter.grad is not None:
            squared += float(torch.sum(parameter.grad.detach() ** 2).item())
    return squared ** 0.5

