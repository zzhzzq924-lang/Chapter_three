"""P3-C14: restore mature Stage-A/B/C composition and formal inference.

This is an isolated verification entry point.  It never reads formal test data,
never overwrites mature/P3-C9/P3-C11 assets, and performs only two PPO updates
per seed to verify the restored protocol.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scr"))
sys.path.insert(0, str(HERE))

from greedy_residual_action_space import INTERVENE
from greedy_residual_observation import build_greedy_residual_observation_from_env
from mature_gr_ppo_trainer import MatureGRPPOTrainer
from mature_gr_risk_gate_adapter import build_risk_gate_policy
from mature_gr_supervised_gate_adapter import build_replacement_policy
from run_gr_hm_ppo_untouched_confirmation_final import actor_proposal
from run_p3_c11_v1_preservation import ACTOR_DIR, DEV, TRAIN, env, rows, scenario


OUT = ROOT / "results" / "p3_c14_mature_restoration_complete"
CONFIG_PATH = ROOT / "configs" / "gr_hm_ppo_complete_training_matrix.json"
RISK_BUNDLE = ROOT / "registries" / "gr_hm_ppo_risk_gate_v2_bundle.json"
UPDATES = 12
ROLLOUT_STEPS = 6
PPO_EPOCHS = 4
FROZEN = (
    "global_encoder",
    "gate_scorer",
    "external_gate_model",
    "gate_reference_policy",
)
TRAINABLE = ("operator_scorer", "candidate_scorer", "value_head")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_hashes(policy: Any, prefixes: Iterable[str]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    named = list(policy.named_parameters())
    for prefix in prefixes:
        digest = hashlib.sha256()
        count = 0
        for name, parameter in named:
            if name.startswith(prefix):
                digest.update(name.encode("utf-8"))
                digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
                count += 1
        if not count:
            raise RuntimeError(f"missing parameter prefix: {prefix}")
        result[prefix] = digest.hexdigest()
    return result


def parameter_delta(policy: Any, before: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    grouped: Dict[str, Any] = {}
    current = dict(policy.named_parameters())
    for prefix in FROZEN + TRAINABLE:
        names = [name for name in before if name.startswith(prefix)]
        diffs = [(current[name].detach().cpu() - before[name]).float() for name in names]
        grouped[prefix] = {
            "tensor_count": len(names),
            "changed_tensor_count": sum(not torch.equal(current[name].detach().cpu(), before[name]) for name in names),
            "max_abs_difference": max((float(diff.abs().max()) for diff in diffs), default=0.0),
            "l2_difference": math.sqrt(sum(float(torch.sum(diff * diff)) for diff in diffs)),
        }
    return grouped


def action_payload(environment: Any, index: int) -> Dict[str, Any]:
    candidate = environment.get_candidate_actions()[int(index)]
    data = getattr(candidate, "__dict__", {})
    return {
        "index": int(index),
        "type": str(data.get("action_type", "")),
        "job": data.get("job_id"),
        "operation": data.get("op_id"),
        "machine": data.get("target_machine"),
        "start": data.get("insertion_start"),
        "end": data.get("insertion_end"),
    }


def load_complete_policy(seed: int, first_observation: Any, config: Dict[str, Any]):
    checkpoint = ACTOR_DIR / f"seed_{seed}" / "checkpoints" / "policy_update_600.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy, composition_audit, gate_payload = build_replacement_policy(
        first_observation, {**config, "seed": seed}
    )
    policy.load_state_dict(payload["policy_state_dict"], strict=True)
    state_prefixes = sorted({name.split(".", 1)[0] for name in payload["policy_state_dict"]})
    required = set(FROZEN + TRAINABLE)
    if not required.issubset(state_prefixes):
        raise RuntimeError(f"incomplete mature state: {state_prefixes}")
    for name, parameter in policy.named_parameters():
        if name.startswith(FROZEN):
            parameter.requires_grad = False
        elif name.startswith(TRAINABLE):
            parameter.requires_grad = True
        else:
            raise RuntimeError(f"unclassified parameter: {name}")
    policy.train()
    return policy, checkpoint, payload, composition_audit, gate_payload


def make_trainer(policy: Any, config: Dict[str, Any]) -> MatureGRPPOTrainer:
    ppo = config["ppo"]
    optimizer = torch.optim.Adam(
        [parameter for parameter in policy.parameters() if parameter.requires_grad],
        lr=float(ppo["learning_rate"]),
    )
    return MatureGRPPOTrainer(
        policy,
        optimizer,
        float(ppo["clip_epsilon"]),
        float(ppo["value_coefficient"]),
        float(ppo["entropy_coefficient"]),
        float(ppo["gamma"]),
        float(ppo["gae_lambda"]),
        str(ppo["value_loss_mode"]),
        float(ppo["max_grad_norm"]),
    )


def cyclic_coverage(train_rows: List[Dict[str, Any]], seed: int, update_id: int) -> Dict[str, Any]:
    """Deterministic composite smoke coverage over MB, PT, and MB+PT.

    Formal long training must use the mature cyclic-shuffled current-all
    scheduler.  This three-update smoke deliberately selects one residual-rich
    row per disturbance mode so every trainable action head receives a real
    gradient without pretending this is the natural training distribution.
    """
    mode = ("MB-only", "PT-only", "MB+PT")[(update_id - 1) % 3]
    eligible = [row for row in train_rows if row.get("scenario_mode") == mode]
    scored = []
    for row in eligible:
        observation = build_greedy_residual_observation_from_env(env(scenario(row)))
        scored.append((sum(int(x) for x in observation.residual_flat_action_mask), row["scenario_id"], row))
    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored:
        raise RuntimeError(f"missing smoke coverage mode: {mode}")
    cycle = (update_id - 1) // 3
    return scored[(seed + cycle) % len(scored)][2]


def short_train(seed: int, train_rows: List[Dict[str, Any]], first_obs: Any, config: Dict[str, Any]):
    torch.manual_seed(seed)
    random.seed(seed)
    policy, source, source_payload, composition_audit, gate_payload = load_complete_policy(
        seed, first_obs, config
    )
    before = {name: value.detach().cpu().clone() for name, value in policy.named_parameters()}
    hashes_before = tensor_hashes(policy, FROZEN + TRAINABLE)
    trainer = make_trainer(policy, config)
    update_log: List[Dict[str, Any]] = []
    coverage: List[Dict[str, Any]] = []
    for update_id in range(1, UPDATES + 1):
        row = cyclic_coverage(train_rows, seed, update_id)
        environment = env(scenario(row))
        buffer = trainer.collect_rollout(
            environment,
            max_steps=ROLLOUT_STEPS,
            forced_gate_id_when_legal=INTERVENE,
        )
        coverage.append({
            "update": update_id,
            "scenario_id": row["scenario_id"],
            "scenario_mode": row.get("scenario_mode"),
            "source_component": "composite_current_all",
        })
        for epoch in range(PPO_EPOCHS):
            stats = trainer.update_once(buffer)
            update_log.append({
                "update": update_id,
                "epoch": epoch,
                "scenario_id": row["scenario_id"],
                "rollout": copy.deepcopy(trainer.last_rollout_diagnostics),
                "loss": stats,
            })
        buffer.clear()
    hashes_after = tensor_hashes(policy, FROZEN + TRAINABLE)
    deltas = parameter_delta(policy, before)
    frozen_exact = all(hashes_before[p] == hashes_after[p] for p in FROZEN)
    trainable_updated = all(hashes_before[p] != hashes_after[p] for p in TRAINABLE)
    if not frozen_exact:
        raise RuntimeError(f"frozen parameters changed for seed {seed}: {deltas}")
    if not trainable_updated:
        raise RuntimeError(f"not all trainable groups updated for seed {seed}: {deltas}")
    seed_dir = OUT / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = seed_dir / "restored_short_update_12.pt"
    torch.save({
        "stage": "P3-C14_PROTOCOL_RESTORATION_SMOKE_ONLY",
        "policy_state_dict": policy.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "seed": seed,
        "source_checkpoint": str(source),
        "source_checkpoint_sha256": sha256_file(source),
        "updates": UPDATES,
        "rollout_steps": ROLLOUT_STEPS,
        "ppo_epochs": PPO_EPOCHS,
        "formal_test_accessed": False,
        "performance_claim_allowed": False,
        "common_initialization_registry": source_payload.get("common_initialization_registry"),
        "training_gate_runtime": source_payload.get("training_gate_runtime"),
        "config": config,
    }, checkpoint)
    (seed_dir / "training_log.json").write_text(
        json.dumps(update_log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return policy, {
        "seed": seed,
        "source_checkpoint": str(source),
        "source_sha256": sha256_file(source),
        "source_state_key_count": len(source_payload["policy_state_dict"]),
        "source_state_prefixes": sorted({k.split(".", 1)[0] for k in source_payload["policy_state_dict"]}),
        "strict_full_state_load": True,
        "composition_audit": composition_audit,
        "gate_runtime_rule": gate_payload.get("selected_rule"),
        "coverage": coverage,
        "frozen_hashes_before": {p: hashes_before[p] for p in FROZEN},
        "frozen_hashes_after": {p: hashes_after[p] for p in FROZEN},
        "frozen_exact": frozen_exact,
        "trainable_updated": trainable_updated,
        "parameter_deltas": deltas,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "loss_finite": all(not x["loss"]["nan_or_inf_found"] for x in update_log),
        "buffer_consistent": all(x["rollout"]["buffer_consistency_ok"] for x in update_log),
        "illegal_action_count": sum(int(x["rollout"]["illegal_action_count"]) for x in update_log),
    }


def run_episode(row: Dict[str, Any], policy: Any, protocol: str, max_repair_steps: int = 80) -> Dict[str, Any]:
    environment = env(scenario(row), max_repair_steps=max_repair_steps)
    trace: List[Dict[str, Any]] = []
    while not environment.done and environment.step_count < int(max_repair_steps):
        obs = build_greedy_residual_observation_from_env(environment)
        ig = int(obs.greedy_flat_action_index)
        available = bool(obs.gate_mask[INTERVENE]) and any(obs.residual_flat_action_mask)
        gate_diag: Dict[str, Any] = {}
        log_prob = None
        if protocol == "ig":
            proposal = ig
            executed = ig
            gate_id = 0
        elif protocol == "internal_gate":
            decision = policy.forward_observation(obs, deterministic=True)
            proposal = int(decision.flat_action_index)
            executed = proposal
            gate_id = int(decision.gate_id)
            log_prob = float(decision.total_logprob)
        elif protocol in ("actor_only", "formal_risk_gate"):
            proposed = actor_proposal(policy, obs) if available else {"flat_action_index": ig}
            proposal = int(proposed["flat_action_index"])
            if protocol == "actor_only":
                executed = proposal
                gate_id = INTERVENE if available else 0
            else:
                decision = policy.forward_observation(obs, deterministic=True)
                executed = int(decision.flat_action_index)
                gate_id = int(decision.gate_id)
                log_prob = float(decision.total_logprob)
                gate_diag = copy.deepcopy(policy.last_tree_gate_diagnostics)
        else:
            raise ValueError(protocol)
        ig_action = action_payload(environment, ig)
        proposal_action = action_payload(environment, proposal)
        executed_action = action_payload(environment, executed)
        before_j = float(environment.current_J)
        _, reward, done, info = environment.step(executed)
        trace.append({
            "step": len(trace),
            "ig": ig_action,
            "proposal": proposal_action,
            "gate_id": gate_id,
            "executed": executed_action,
            "proposal_differs_from_ig": proposal != ig,
            "executed_differs_from_ig": executed != ig,
            "log_prob": log_prob,
            "previous_J": before_j,
            "reward": float(reward),
            "current_J": float(info.get("current_J", environment.current_J)),
            "reward_matches_J_delta": abs(float(reward) - (before_j - float(info.get("current_J", environment.current_J)))) < 1e-8 or bool(done),
            "illegal": bool(info.get("illegal", False)),
            "done": bool(done),
            "gate_diagnostics": gate_diag,
        })
    final = environment.final_result()
    return {
        "scenario_id": row["scenario_id"],
        "scenario_mode": row.get("scenario_mode"),
        "protocol": protocol,
        "steps": len(trace),
        "proposal_count": sum(x["proposal_differs_from_ig"] for x in trace),
        "executed_residual_count": sum(x["executed_differs_from_ig"] for x in trace),
        "final_J": final.get("final_J"),
        "feasible": bool(final.get("feasible")),
        "truncated": bool(final.get("truncated", False)),
        "trace": trace,
    }


def build_formal_risk_policy(row: Dict[str, Any], seed: int = 0):
    bundle = json.loads(RISK_BUNDLE.read_text(encoding="utf-8"))
    member = next(item for item in bundle["members"] if int(item["seed"]) == seed)
    obs = build_greedy_residual_observation_from_env(env(scenario(row)))
    base = json.loads((ROOT / "configs" / "gr_hm_ppo_second_final_multiseed_eval.json").read_text(encoding="utf-8"))
    cfg = {
        **base,
        "seed": seed,
        "risk_gate_registry": member["risk_gate_registry"],
        "risk_gate_registry_sha256": member["risk_gate_registry_sha256"],
        "proposal_actor_checkpoint_sha256": member["proposal_actor_checkpoint_sha256"],
    }
    return build_risk_gate_policy(obs, cfg), member


def main() -> None:
    if OUT.exists():
        raise RuntimeError(f"refusing to overwrite existing P3-C14 output: {OUT}")
    OUT.mkdir(parents=True)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    train_rows = rows(TRAIN)
    dev_rows = rows(DEV)
    first_obs = build_greedy_residual_observation_from_env(env(scenario(train_rows[0])))
    seed_policies: Dict[int, Any] = {}
    seed_audits: List[Dict[str, Any]] = []
    for seed in (0, 1, 2):
        policy, audit = short_train(seed, train_rows, first_obs, config)
        policy.eval()
        seed_policies[seed] = policy
        seed_audits.append(audit)

    mb_rows = [row for row in dev_rows if row.get("scenario_mode") == "MB-only"][:2]
    mode_rows = []
    for mode in ("MB-only", "PT-only", "MB+PT"):
        match = next((row for row in dev_rows if row.get("scenario_mode") == mode), None)
        if match is not None:
            mode_rows.append(match)

    # Correctly matched mature MB Risk Gate; it is deliberately not used for PT/composite.
    (risk_policy, risk_audit, _), risk_member = build_formal_risk_policy(mb_rows[0], 0)
    source_policy, _, _, _, _ = load_complete_policy(0, first_obs, config)
    source_policy.eval()
    erroneous_path = ROOT / "results" / "p3_c11_v1_preservation_20261125" / "v1_actor_seed_0_update_200.pt"
    from run_p3_c13_training_inference_audit import core_actor
    erroneous_policy = core_actor(erroneous_path, 100)

    dev_results: List[Dict[str, Any]] = []
    for row in mb_rows:
        dev_results.extend([
            run_episode(row, source_policy, "internal_gate"),
            run_episode(row, source_policy, "actor_only"),
            run_episode(row, risk_policy, "formal_risk_gate"),
            run_episode(row, erroneous_policy, "internal_gate"),
            run_episode(row, erroneous_policy, "actor_only"),
            run_episode(row, seed_policies[0], "actor_only"),
            run_episode(row, source_policy, "ig"),
        ])
    mode_results: List[Dict[str, Any]] = []
    for row in mode_rows:
        mode_results.append(run_episode(row, seed_policies[0], "actor_only"))
        mode_results.append(run_episode(row, seed_policies[0], "ig"))

    payload = {
        "stage": "P3-C14",
        "formal_test_accessed": False,
        "formal_training_executed": False,
        "smoke_updates_per_seed": UPDATES,
        "protocol": {
            "rollout_steps": ROLLOUT_STEPS,
            "ppo_epochs": PPO_EPOCHS,
            "forced_gate_id_when_legal": INTERVENE,
            "frozen_prefixes": list(FROZEN),
            "trainable_prefixes": list(TRAINABLE),
            "coverage": "twelve-update deterministic residual-rich smoke: four rotating rows per MB-only/PT-only/MB+PT mode; formal continuation must restore mature current_all cyclic shuffle",
            "distribution_difference": "mature source used formal MB-only 200-event pool; this non-performance smoke deliberately balances three disturbance modes and is not a natural-frequency sample",
        },
        "seeds": seed_audits,
        "risk_gate_binding": {
            "bundle_member": risk_member,
            "composition_audit": risk_audit,
            "used_for": "MB-only regression only",
            "not_used_for": ["PT-only", "MB+PT"],
        },
        "mb_dev_results": dev_results,
        "mode_completion_results": mode_results,
    }
    result_path = OUT / "p3_c14_results.json"
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "P3_C14_RESTORATION_SMOKE_COMPLETED",
        "seeds": len(seed_audits),
        "all_frozen_exact": all(item["frozen_exact"] for item in seed_audits),
        "all_trainable_updated": all(item["trainable_updated"] for item in seed_audits),
        "all_losses_finite": all(item["loss_finite"] for item in seed_audits),
        "mode_episodes": len(mode_results),
        "all_mode_feasible": all(item["feasible"] for item in mode_results),
        "formal_test_accessed": False,
        "result": str(result_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

