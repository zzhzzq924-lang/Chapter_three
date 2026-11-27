"""Shared deterministic helpers for GR-HM-PPO P2 smoke scripts."""

import csv
import hashlib
import io
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
SCR_ROOT = SCRIPT_DIR
while SCR_ROOT != SCR_ROOT.parent and not (SCR_ROOT / "fjsp_parser.py").exists():
    SCR_ROOT = SCR_ROOT.parent
PROJECT_ROOT = SCR_ROOT.parent
for path in (SCR_ROOT, SCR_ROOT / "experiments", SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

P1_RESULT_DIR = PROJECT_ROOT / "results" / "diagnostics" / "gr_hm_ppo_p1_20260717_032124"
P1_SELECTED_TRAIN_MANIFEST = P1_RESULT_DIR / "selected_train_diagnostic_manifest.csv"
P1_INPUT_MANIFEST = P1_RESULT_DIR / "gr_p1_input_manifest.json"
P1_PROTOCOL = PROJECT_ROOT / "docs" / "GR_HM_PPO_P1_PROTOCOL.md"
P1_REPORT = P1_RESULT_DIR / "GR_HM_PPO_P1_REPORT.md"
DESIGN_AUDIT = PROJECT_ROOT / "docs" / "GR_HM_PPO_DESIGN_AUDIT.md"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "results" / "diagnostics"


def resolve_output_dir(output_dir: Any = None, create_timestamp: bool = False) -> Path:
    if output_dir is not None:
        path = Path(output_dir)
    elif os.environ.get("GR_P2_OUTPUT_DIR"):
        path = Path(os.environ["GR_P2_OUTPUT_DIR"])
    elif create_timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = DEFAULT_OUTPUT_ROOT / f"gr_hm_ppo_p2_{timestamp}"
    else:
        path = DEFAULT_OUTPUT_ROOT / "gr_hm_ppo_p2_manual_smoke"
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or ["empty"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key, "")) for key in fieldnames})


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, default=str)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parameter_hash(model: Any) -> str:
    import torch

    payload = io.BytesIO()
    torch.save(model.state_dict(), payload)
    return hashlib.sha256(payload.getvalue()).hexdigest()


def gradients_summary(model: Any, prefixes: Iterable[str]) -> Dict[str, Any]:
    rows: Dict[str, Any] = {}
    for prefix in prefixes:
        values = []
        for name, parameter in model.named_parameters():
            if name.startswith(prefix) and parameter.grad is not None:
                values.extend(parameter.grad.detach().abs().reshape(-1).tolist())
        rows[prefix] = {
            "gradient_element_count": len(values),
            "gradient_abs_sum": float(sum(values)),
            "gradient_finite": all(math.isfinite(float(value)) for value in values),
            "gradient_nonzero": any(float(value) > 0.0 for value in values),
        }
    return rows


def load_p2_scenario_rows() -> Tuple[List[Dict[str, str]], List[Dict[str, str]], Path]:
    if not P1_SELECTED_TRAIN_MANIFEST.exists():
        raise FileNotFoundError(P1_SELECTED_TRAIN_MANIFEST)
    with P1_INPUT_MANIFEST.open("r", encoding="utf-8") as handle:
        p1_inputs = json.load(handle)
    dev_paths = [
        Path(item["path"])
        for item in p1_inputs["inputs"]
        if str(item.get("split")) == "dev"
    ]
    if len(dev_paths) != 1:
        raise RuntimeError(f"expected one P1 dev manifest, got {dev_paths}")
    dev_manifest = dev_paths[0]
    train_pool = read_csv_rows(P1_SELECTED_TRAIN_MANIFEST)
    train_rows = _first_distinct_instances(train_pool, 5)
    dev_rows = read_csv_rows(dev_manifest)[:5]
    if len(train_rows) != 5 or len(dev_rows) != 5:
        raise RuntimeError("P2 dry-run requires exactly 5 train and 5 dev scenarios")
    return train_rows, dev_rows, dev_manifest


def load_p2_scenarios() -> Tuple[List[Any], List[Any], Dict[str, Any]]:
    from gr_p1_scenario_loader import scenario_specs_from_manifest

    train_rows, dev_rows, dev_manifest = load_p2_scenario_rows()
    train_scenarios = scenario_specs_from_manifest(train_rows)
    dev_scenarios = scenario_specs_from_manifest(dev_rows)
    manifest = {
        "train_manifest": str(P1_SELECTED_TRAIN_MANIFEST),
        "dev_manifest": str(dev_manifest),
        "train_scenario_ids": [scenario.scenario_id for scenario in train_scenarios],
        "dev_scenario_ids": [scenario.scenario_id for scenario in dev_scenarios],
        "train_scenario_count": len(train_scenarios),
        "dev_scenario_count": len(dev_scenarios),
    }
    return train_scenarios, dev_scenarios, manifest


def make_immediate_env(scenario: Any, max_steps: Any = None, reward_mode: str = "legacy", counterfactual_reward_scale: float = 0.25) -> Any:
    from local_rescheduling_env import LocalReschedulingEnv

    metadata = scenario.metadata
    env = LocalReschedulingEnv(
        instance=metadata["instance"],
        original_schedule=metadata["original_schedule"],
        disturbance_event=metadata["disturbance_event"],
        affected_operations=metadata.get("affected_operations"),
        frozen_operations=metadata.get("frozen_operations"),
        adjustable_operations=metadata.get("adjustable_operations"),
        objective_weights=metadata.get("objective_weights"),
        top_k=int(metadata.get("top_k", 32)),
        max_steps=int(metadata.get("max_steps", 10) if max_steps is None else max_steps),
        scenario_id=scenario.scenario_id,
        candidate_evaluation_mode="immediate_only",
        candidate_feature_mode="lightweight_v1",
        reward_mode=str(reward_mode),
        counterfactual_reward_scale=float(counterfactual_reward_scale),
    )
    env.reset()
    return env


def create_policy(observation: Any, seed: int = 2718) -> Any:
    from greedy_residual_hierarchical_policy_network import (
        GreedyResidualHierarchicalPolicyNetwork,
    )

    return GreedyResidualHierarchicalPolicyNetwork(
        global_feature_dim=len(observation.global_features),
        operator_feature_dim=len(observation.operator_features[0]),
        candidate_feature_dim=len(observation.candidate_feature_names),
        gate_feature_dim=len(observation.gate_features),
        hidden_dim=64,
        seed=seed,
    )


def find_residual_state(scenarios: Sequence[Any]) -> Tuple[Any, Any, Any]:
    from greedy_residual_observation import build_greedy_residual_observation_from_env

    for scenario in scenarios:
        env = make_immediate_env(scenario)
        for _ in range(env.max_steps + 1):
            observation = build_greedy_residual_observation_from_env(env)
            if int(observation.gate_mask[1]) > 0:
                return scenario, env, observation
            if env.done:
                break
            env.step(observation.greedy_flat_action_index)
    raise RuntimeError("no P2 development state has a non-empty residual action space")


def finite(value: Any) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return True
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(item) for item in value)
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def source_hashes(paths: Sequence[Path]) -> Dict[str, str]:
    return {str(path): sha256_file(path) for path in paths}


def _first_distinct_instances(rows: Sequence[Dict[str, str]], count: int) -> List[Dict[str, str]]:
    selected: List[Dict[str, str]] = []
    seen = set()
    for row in rows:
        instance = str(row.get("instance_name", ""))
        if instance in seen:
            continue
        selected.append(row)
        seen.add(instance)
        if len(selected) == count:
            return selected
    return list(rows[:count])


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value

