"""P3-C26: paired reset-per-rollout vs continuous-episode PPO training.

This entry point deliberately keeps the mature V1 policy, six-step PPO rollout,
four PPO epochs, frozen Stage-C parameter groups and the 80-step environment
limit.  The only experimental difference between A and B is whether an
unfinished environment is carried into the next rollout.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "scr"), str(HERE)]

from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
from mature_gr_ppo_trainer import MatureGRPPOTrainer
from run_p3_c11_v1_preservation import env, scenario
from run_p3_c14_mature_restoration import (
    FROZEN,
    TRAINABLE,
    load_complete_policy,
    run_episode,
    sha256_file,
)


CONFIG_PATH = ROOT / "configs" / "gr_hm_ppo_complete_training_matrix.json"
TRAIN_MANIFEST = ROOT / "results" / "p3_c16_150_event_full_gr_hm_ppo" / "manifests_v2" / "p3_c16_train_150_manifest.json"
DEV_MANIFEST = ROOT / "results" / "p3_c15_formal_composite_actor_training" / "manifests" / "p3_c15_dev_manifest.json"
START = ROOT / "results" / "p3_c16_150_event_full_gr_hm_ppo" / "actor_training_600" / "seed_0" / "checkpoints" / "policy_update_0.pt"
OUT = ROOT / "results" / "p3_c26_long_horizon_training"
UPDATES = int(os.environ.get("P3_C26_UPDATES", "300"))
ROLLOUT_STEPS = 6
EPISODE_CAP = 80
PPO_EPOCHS = 4
SEED = 0


def load_rows(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("scenarios", payload)
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"empty manifest: {path}")
    return rows


def policy_from_start(first_observation: Any, config: Dict[str, Any]):
    # build_replacement_policy is intentionally obtained through the audited
    # mature loader; only the requested update-0 state_dict is substituted.
    policy, _, _, audit, gate_payload = load_complete_policy(SEED, first_observation, config)
    payload = torch.load(START, map_location="cpu", weights_only=False)
    policy.load_state_dict(payload["policy_state_dict"], strict=True)
    for name, parameter in policy.named_parameters():
        if name.startswith(FROZEN):
            parameter.requires_grad = False
        elif name.startswith(TRAINABLE):
            parameter.requires_grad = True
        else:
            raise RuntimeError(f"unclassified parameter: {name}")
    policy.train()
    return policy, audit, gate_payload


def make_trainer(policy: Any, config: Dict[str, Any]) -> MatureGRPPOTrainer:
    ppo = config["ppo"]
    optimizer = torch.optim.Adam(
        [p for p in policy.parameters() if p.requires_grad],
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
        operator_entropy_coef=0.0,
    )


def tensor_group_hashes(policy: Any, prefixes: Iterable[str]) -> Dict[str, str]:
    out = {}
    for prefix in prefixes:
        h = hashlib.sha256()
        count = 0
        for name, p in policy.named_parameters():
            if name.startswith(prefix):
                h.update(name.encode())
                h.update(p.detach().cpu().contiguous().numpy().tobytes())
                count += 1
        if not count:
            raise RuntimeError(f"missing parameter prefix {prefix}")
        out[prefix] = h.hexdigest()
    return out


def choose_row(rows: List[Dict[str, Any]], index: int) -> Dict[str, Any]:
    # A deterministic cyclic stream gives A and B identical source ordering;
    # B consumes a row only when it starts a new episode.
    return rows[index % len(rows)]


def episode_bin(step: int) -> str:
    if step <= 6:
        return "1-6"
    if step <= 20:
        return "7-20"
    if step <= 40:
        return "21-40"
    return "41-80"


def train_group(label: str, continuous: bool, rows: List[Dict[str, Any]], config: Dict[str, Any]):
    torch.manual_seed(SEED)
    random.seed(20261126 + SEED)
    first = build_greedy_residual_observation_from_env(env(scenario(rows[0]), max_repair_steps=EPISODE_CAP))
    policy, composition_audit, gate_payload = policy_from_start(first, config)
    trainer = make_trainer(policy, config)
    frozen_before = tensor_group_hashes(policy, FROZEN)
    checkpoints: Dict[str, str] = {}
    group_dir = OUT / label
    group_dir.mkdir(parents=True, exist_ok=True)
    initial = group_dir / "policy_update_0.pt"
    torch.save({"policy_state_dict": policy.state_dict(), "label": label, "update": 0,
                "start_checkpoint": str(START), "start_sha256": sha256_file(START),
                "continuous_episode_training": continuous, "episode_cap": EPISODE_CAP,
                "rollout_steps": ROLLOUT_STEPS, "ppo_epochs": PPO_EPOCHS}, initial)
    checkpoints["0"] = str(initial)

    logs: List[Dict[str, Any]] = []
    coverage = Counter()
    episode_records: List[Dict[str, Any]] = []
    active_env = None
    active_row = None
    episode_id = 0
    row_cursor = 0
    total_env_steps = 0
    started = time.perf_counter()
    for update in range(1, UPDATES + 1):
        if (not continuous) or active_env is None or bool(active_env.done):
            if active_env is not None and bool(active_env.done):
                active_env = None
            active_row = choose_row(rows, row_cursor)
            row_cursor += 1
            active_env = env(scenario(active_row), max_repair_steps=EPISODE_CAP)
            episode_id += 1
            episode_records.append({"episode_id": episode_id, "scenario_id": active_row["scenario_id"], "start_update": update})
        start_step = int(active_env.step_count)
        buffer = trainer.collect_rollout(active_env, ROLLOUT_STEPS,
                                          forced_gate_id_when_legal=INTERVENE,
                                          reset_env=False,
                                          collect_final_result=False)
        total_env_steps += len(buffer)
        # Each rollout is fixed data: old log-probs stay in the buffer while
        # new probabilities/ratios are recomputed for four PPO epochs.
        epoch_stats = trainer.update_epochs(buffer, PPO_EPOCHS)
        end_step = int(active_env.step_count)
        for step in range(start_step + 1, max(start_step + 1, end_step + 1)):
            coverage[episode_bin(step)] += 1
        diag = dict(trainer.last_rollout_diagnostics)
        final_probe = diag.get("final_result", {}) or {}
        logs.append({
            "update": update, "label": label, "continuous": continuous,
            "episode_id": episode_id, "scenario_id": active_row["scenario_id"],
            "scenario_mode": active_row.get("scenario_mode"),
            "rollout_steps": len(buffer), "episode_step_before": start_step,
            "episode_step_after": end_step, "episode_done": bool(active_env.done),
            "truncated": bool(getattr(active_env, "truncated", False)),
            "total_env_steps": total_env_steps,
            "final_J_snapshot": final_probe.get("J"),
            "final_feasible_snapshot": final_probe.get("feasible"),
            "epoch_stats": epoch_stats,
            "rollout_diagnostics": diag,
        })
        buffer.clear()
        if (not continuous) or bool(active_env.done):
            active_env = None
        if update in (100, 300):
            ck = group_dir / f"policy_update_{update}.pt"
            torch.save({"policy_state_dict": policy.state_dict(), "label": label, "update": update,
                        "start_checkpoint": str(START), "start_sha256": sha256_file(START),
                        "continuous_episode_training": continuous, "episode_cap": EPISODE_CAP,
                        "rollout_steps": ROLLOUT_STEPS, "ppo_epochs": PPO_EPOCHS,
                        "total_env_steps": total_env_steps}, ck)
            checkpoints[str(update)] = str(ck)
    elapsed = time.perf_counter() - started
    frozen_after = tensor_group_hashes(policy, FROZEN)
    if frozen_before != frozen_after:
        raise RuntimeError(f"frozen parameters changed in {label}")
    summary = {
        "label": label, "continuous": continuous, "updates": UPDATES,
        "total_env_steps": total_env_steps, "episode_count": len(episode_records),
        "elapsed_seconds": elapsed, "coverage_bins": dict(coverage),
        "checkpoints": checkpoints, "frozen_hashes_before": frozen_before,
        "frozen_hashes_after": frozen_after, "formal_test_accessed": False,
    }
    (group_dir / "training_log.json").write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")
    (group_dir / "episode_records.json").write_text(json.dumps(episode_records, ensure_ascii=False, indent=2), encoding="utf-8")
    (group_dir / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return policy, summary


def evaluate_dev(models: Dict[str, Any], dev_rows: List[Dict[str, Any]]):
    results = []
    for label, policy in models.items():
        for row in dev_rows:
            # All 26 fixed development rows are evaluated; formal test is not read.
            out = run_episode(row, policy, "actor_only", max_repair_steps=EPISODE_CAP)
            results.append({
                "model": label, "scenario_id": row["scenario_id"],
                "scenario_mode": row.get("scenario_mode"),
                "coupling_label": row.get("coupling_label"),
                "J": out.get("J", out.get("final_J")),
                "feasible": out.get("feasible"), "truncated": out.get("truncated"),
                "steps": out.get("steps", len(out.get("trace", []))),
                "trace": out.get("trace", []),
            })
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    train_rows, dev_rows = load_rows(TRAIN_MANIFEST), load_rows(DEV_MANIFEST)
    meta = {"formal_test_accessed": False, "train_manifest": str(TRAIN_MANIFEST),
            "train_manifest_sha256": sha256_file(TRAIN_MANIFEST), "dev_manifest": str(DEV_MANIFEST),
            "dev_manifest_sha256": sha256_file(DEV_MANIFEST), "start_checkpoint": str(START),
            "start_checkpoint_sha256": sha256_file(START), "updates": UPDATES,
            "rollout_steps": ROLLOUT_STEPS, "episode_cap": EPISODE_CAP, "ppo_epochs": PPO_EPOCHS,
            "seed": SEED, "train_events": len(train_rows), "dev_events": len(dev_rows)}
    models: Dict[str, Any] = {}
    summaries = {}
    for label, continuous in (("A_reset_per_rollout", False), ("B_continuous_episode", True)):
        model, summary = train_group(label, continuous, train_rows, config)
        models[label + "_update_300"] = model
        summaries[label] = summary
    # Original P3-C16 update-0 policy is included as a frozen reference; this
    # keeps evaluation comparable without touching mature checkpoints.
    first = build_greedy_residual_observation_from_env(env(scenario(train_rows[0]), max_repair_steps=EPISODE_CAP))
    ref, _, _, _, _ = load_complete_policy(SEED, first, config)
    ref.load_state_dict(torch.load(START, map_location="cpu", weights_only=False)["policy_state_dict"], strict=True)
    ref.eval()
    models["P3-C16_update_0"] = ref
    eval_rows = [] if os.environ.get("P3_C26_SKIP_EVAL") == "1" else evaluate_dev(models, dev_rows)
    (OUT / "dev_results.json").write_text(json.dumps(eval_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "training_and_evaluation_summary.json").write_text(json.dumps({**meta, "groups": summaries,
        "dev_result_count": len(eval_rows)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({**meta, "groups": summaries, "dev_result_count": len(eval_rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

