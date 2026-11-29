"""Two-stage, parent-held-out Relative-IG supervision for C42-RP2."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "scr/experiments/ppo_slr"
sys.path[:0] = [str(ROOT / "scr"), str(HERE)]

import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from run_p3_c41_relative_gate_evaluation import load_v2
from p3_c42_rp2_dataset import OUT, EPS, parent_composite_id, base_instance, read_jsonl, write_json, write_jsonl
from p3_c42_rp2_selector import RelativeIGSelector

SOURCE_HASH = "9c7d52d7f603e6d0e25b2a87a4e07569810330c63cbcb3a4a0ea88b9d38424fd"
SEED = 735
CONFIG = {
    "seed": SEED, "batch_size": 32, "learning_rate": 1.0e-4,
    "stage1_epochs": 8, "stage2_epochs": 12, "patience": 3, "tau": 1.0,
    "loss_weights": {"list": 1.0, "gain": 0.5, "sign": 0.25, "operator": 0.5, "candidate": 0.5},
    "label_weights": {"gold": 1.0, "proxy": 0.25}, "epsilon": EPS,
    "best_metric": "gold_selection_regret_then_beneficial_recall",
}


def tensor_hash(values: Dict[str, torch.Tensor]) -> str:
    return RelativeIGSelector.state_dict_hash(values)


def module_hash(model: torch.nn.Module, prefixes: tuple[str, ...]) -> str:
    return tensor_hash({k: v for k, v in model.state_dict().items() if k.startswith(prefixes)})


def load_runtime_states() -> List[Dict[str, Any]]:
    manifests = {x["state_id"]: x for x in read_jsonl(OUT / "state_manifest.jsonl")}
    labels_by_state: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(OUT / "candidate_labels.jsonl"):
        labels_by_state[row["state_id"]].append(row)
    scenarios = {s.scenario_id: s for s in pipe.load_scenarios(pipe.TRAIN_MANIFEST)
                 if s.metadata.get("row", {}).get("scenario_mode") == "MB+PT" and base_instance(s.scenario_id) in {f"mk{i:02d}" for i in range(1, 7)}}
    by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in manifests.values(): by_sid[row["scenario_id"]].append(row)
    runtime = []
    for sid in sorted(by_sid):
        env = pipe.make_env(scenarios[sid], max_steps=100)
        for row in sorted(by_sid[sid], key=lambda x: int(x["state_step"])):
            while env.step_count < int(row["state_step"]) and not env.done:
                prior = build_greedy_residual_observation_from_env(env); env.step(int(prior.greedy_flat_action_index))
            if env.done or row.get("status") == "unreachable": continue
            obs = copy.deepcopy(build_greedy_residual_observation_from_env(env))
            known = []
            for label in labels_by_state.get(row["state_id"], []):
                if label.get("equivalent_to_ig") or label.get("label_source") not in {"gold", "proxy"}: continue
                gain = label.get("gold_gain") if label.get("label_source") == "gold" else label.get("proxy_gain")
                if gain is None: continue
                known.append({**label, "target_gain": float(gain), "target_weight": CONFIG["label_weights"][label["label_source"]]})
            runtime.append({"state_id": row["state_id"], "scenario_id": sid, "state_step": row["state_step"],
                            "parent_composite_id": row["parent_composite_id"], "base_instance": row["base_instance"],
                            "obs": obs, "labels": known, "known_complete": len(known) == int(row.get("accepted_candidate_count", -1))})
            env.step(int(obs.greedy_flat_action_index))
    return runtime


def _score_map(model: RelativeIGSelector, state: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return {x["flat"]: x for x in model.score_candidates(state["obs"], env=None)}


def build_losses(model: RelativeIGSelector, states: List[Dict[str, Any]], stage: int = 2) -> Dict[str, Any]:
    components: Dict[str, List[torch.Tensor]] = defaultdict(list)
    denominators = Counter(); pair_counts = Counter(); selections = []
    for state in states:
        scored = _score_map(model, state)
        labels = [x for x in state["labels"] if int(x["flat"]) in scored]
        if not labels: continue
        # Gold replaces proxy for an identical action; unknown actions never enter a loss.
        by_flat = {}
        for row in sorted(labels, key=lambda x: 0 if x["label_source"] == "proxy" else 1): by_flat[int(row["flat"])] = row
        labels = list(by_flat.values())
        predictions = torch.stack([scored[int(x["flat"])]["predicted_gain_tensor"] for x in labels])
        targets = torch.tensor([x["target_gain"] for x in labels], dtype=predictions.dtype, device=predictions.device)
        weights = torch.tensor([x["target_weight"] for x in labels], dtype=predictions.dtype, device=predictions.device)
        # IG is index zero and wins ties/non-positive complete sets.
        logits = torch.cat([predictions.new_zeros(1), predictions / CONFIG["tau"]])
        best_gain = float(targets.max().detach())
        teacher = 0 if best_gain <= EPS else 1 + int(torch.argmax(targets).item())
        components["list"].append(F.cross_entropy(logits.unsqueeze(0), torch.tensor([teacher], device=logits.device)))
        denominators["list"] += 1
        components["gain"].append((F.smooth_l1_loss(predictions, targets, reduction="none") * weights).sum() / weights.sum().clamp_min(1e-12))
        denominators["gain"] += len(labels)
        sign_targets = (targets > EPS).to(predictions.dtype)
        components["sign"].append((F.binary_cross_entropy_with_logits(predictions, sign_targets, reduction="none") * weights).sum() / weights.sum().clamp_min(1e-12))
        denominators["sign"] += len(labels)
        # Cross-operator supervision uses each operator's best labeled candidate.
        best_by_op = {}
        for row in labels:
            op = int(row["operator"])
            if op not in best_by_op or row["target_gain"] > best_by_op[op]["target_gain"]: best_by_op[op] = row
        if stage >= 2 and len(best_by_op) >= 2:
            better = max(best_by_op.values(), key=lambda x: x["target_gain"])
            worse = min(best_by_op.values(), key=lambda x: x["target_gain"])
            if better["target_gain"] > worse["target_gain"] + EPS:
                a = scored[int(better["flat"])]["operator_score_tensor"]; b = scored[int(worse["flat"])]["operator_score_tensor"]
                components["operator"].append(-F.logsigmoid(a - b)); denominators["operator"] += 1; pair_counts["cross_operator"] += 1
        # Candidate supervision only within the same operator.
        grouped = defaultdict(list)
        for row in labels: grouped[int(row["operator"])].append(row)
        for rows in grouped.values():
            if len(rows) < 2: continue
            better, worse = max(rows, key=lambda x: x["target_gain"]), min(rows, key=lambda x: x["target_gain"])
            if better["target_gain"] <= worse["target_gain"] + EPS: continue
            a = scored[int(better["flat"])]["candidate_score_tensor"]; b = scored[int(worse["flat"])]["candidate_score_tensor"]
            components["candidate"].append(-F.logsigmoid(a - b)); denominators["candidate"] += 1; pair_counts["within_operator"] += 1
        selections.append({"state_id": state["state_id"], "teacher": teacher, "known": len(labels)})
    zero = next(model.parameters()).sum() * 0.0
    means = {name: (torch.stack(components[name]).mean() if components[name] else zero) for name in ("list", "gain", "sign", "operator", "candidate")}
    total = sum(CONFIG["loss_weights"][name] * means[name] for name in means if not (stage == 1 and name == "operator"))
    return {"loss": total, "components": means, "denominators": dict(denominators), "pair_counts": dict(pair_counts), "selections": selections}


def configure_stage(model: RelativeIGSelector, stage: int) -> List[str]:
    for p in model.parameters(): p.requires_grad = False
    allowed = ["base.candidate_scorer", "gain_head"] if stage == 1 else [
        "base.operator_scorer", "base.operator_candidate_encoder", "base.operator_residual_head",
        "base.candidate_scorer", "gain_head"]
    names = []
    for name, param in model.named_parameters():
        if name.startswith(tuple(allowed)): param.requires_grad = True; names.append(name)
    return names


def _metric_block(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows: return {"count": 0}
    mae = sum(abs(x["pred"] - x["target"]) for x in rows) / len(rows)
    tp = sum(x["pred"] > EPS and x["target"] > EPS for x in rows)
    fp = sum(x["pred"] > EPS and x["target"] <= EPS for x in rows)
    fn = sum(x["pred"] <= EPS and x["target"] > EPS for x in rows)
    return {"count": len(rows), "gain_mae": mae, "positive_precision": tp / max(1, tp + fp),
            "positive_recall": tp / max(1, tp + fn)}


def validate(model: RelativeIGSelector, states: List[Dict[str, Any]]) -> Dict[str, Any]:
    model.eval(); candidate_rows, state_rows = [], []
    with torch.no_grad():
        for state in states:
            scored = _score_map(model, state); labels = {int(x["flat"]): x for x in state["labels"] if int(x["flat"]) in scored}
            for flat, label in labels.items(): candidate_rows.append({"state_id": state["state_id"], "mk": state["base_instance"], "family": state["parent_composite_id"], "source": label["label_source"], "pred": scored[flat]["predicted_gain"], "target": label["target_gain"], "op": label["operator"]})
            if not labels: continue
            true_best = max(labels.values(), key=lambda x: x["target_gain"])
            predicted_positive = [scored[f] for f in labels if scored[f]["predicted_gain"] > EPS]
            selected_flat = None if not predicted_positive else max(predicted_positive, key=lambda x:(x["predicted_gain"],x["policy_score"],-x["flat"]))["flat"]
            true_gain = max(0.0, float(true_best["target_gain"])); selected_gain = 0.0 if selected_flat is None else float(labels[selected_flat]["target_gain"])
            state_rows.append({"state_id": state["state_id"], "mk": state["base_instance"], "family": state["parent_composite_id"], "true_best_flat": int(true_best["flat"]), "selected_flat": selected_flat,
                               "true_gain": true_gain, "selected_gain": selected_gain, "regret": true_gain-selected_gain,
                               "best_hit": selected_flat == int(true_best["flat"]) if true_gain > EPS else selected_flat is None,
                               "ig_correct": true_gain <= EPS and selected_flat is None,
                               "missed_positive": true_gain > EPS and selected_flat is None,
                               "operator_hit": selected_flat is not None and int(labels[selected_flat]["operator"]) == int(true_best["operator"]),
                               "candidate_hit": selected_flat == int(true_best["flat"])})
    gold = [x for x in candidate_rows if x["source"] == "gold"]; proxy = [x for x in candidate_rows if x["source"] == "proxy"]
    def state_metrics(rows):
        if not rows: return {"count": 0}
        return {"count": len(rows), "mean_regret": sum(x["regret"] for x in rows)/len(rows),
                "best_action_accuracy": sum(x["best_hit"] for x in rows)/len(rows),
                "ig_correct_retention": sum(x["ig_correct"] for x in rows)/max(1,sum(x["true_gain"]<=EPS for x in rows)),
                "known_positive_missed_as_ig": sum(x["missed_positive"] for x in rows),
                "operator_accuracy": sum(x["operator_hit"] and x["true_gain"]>EPS for x in rows)/max(1,sum(x["true_gain"]>EPS for x in rows)),
                "candidate_accuracy": sum(x["candidate_hit"] and x["true_gain"]>EPS for x in rows)/max(1,sum(x["true_gain"]>EPS for x in rows))}
    by_mk = {mk: state_metrics([x for x in state_rows if x["mk"] == mk]) for mk in sorted({x["mk"] for x in state_rows})}
    by_parent = {p: state_metrics([x for x in state_rows if x["family"] == p]) for p in sorted({x["family"] for x in state_rows})}
    return {"candidate_micro": _metric_block(candidate_rows), "gold": _metric_block(gold), "proxy": _metric_block(proxy),
            "state_micro": state_metrics(state_rows), "macro_by_mk": by_mk, "macro_by_parent": by_parent}


def _selection_score(metrics: Dict[str, Any]) -> tuple:
    gold = metrics["gold"]; state = metrics["state_micro"]
    if gold.get("count", 0): return (-state.get("mean_regret", 1e9), gold.get("positive_recall", 0.0))
    return (-state.get("mean_regret", 1e9), metrics["proxy"].get("positive_recall", 0.0))


def train() -> Dict[str, Any]:
    random.seed(SEED); torch.manual_seed(SEED); OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "training_config.json", CONFIG)
    split = json.loads((OUT / "family_split.json").read_text(encoding="utf-8")); weights = json.loads((OUT / "sampling_weights.json").read_text(encoding="utf-8"))
    runtime = load_runtime_states(); train_f = set(split["train_families"]); val_f = set(split["validation_families"])
    train_states = [x for x in runtime if x["parent_composite_id"] in train_f]; val_states = [x for x in runtime if x["parent_composite_id"] in val_f]
    base, source_hash = load_v2()
    if source_hash != SOURCE_HASH: raise RuntimeError(f"source V2 hash mismatch: {source_hash}")
    model = RelativeIGSelector(base, epsilon=EPS); initial = {k:v.detach().clone() for k,v in model.state_dict().items()}
    weight_map = {x["state_id"]: float(x["weight"]) for x in weights["rows"]}; population = [x for x in train_states if x["state_id"] in weight_map]
    probs = [weight_map[x["state_id"]] for x in population]; logs=[]; best=None; best_state=None; best_epoch=None; stale=0; global_epoch=0
    frozen_prefixes = ("base.global_encoder", "base.gate_scorer", "base.value_head")
    frozen_before = module_hash(model, frozen_prefixes)
    stage_audits=[]
    for stage, epochs in ((1, CONFIG["stage1_epochs"]), (2, CONFIG["stage2_epochs"])):
        trainable = configure_stage(model, stage); optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=CONFIG["learning_rate"])
        stage_start = {k:v.detach().clone() for k,v in model.state_dict().items()}; stage_steps=0
        for local_epoch in range(1, epochs+1):
            global_epoch += 1; model.train(); sampled = random.Random(SEED + 1000*stage + local_epoch).choices(population, weights=probs, k=len(population))
            epoch_loss=[]; sample_ids=[]; grads=Counter()
            for start in range(0, len(sampled), CONFIG["batch_size"]):
                batch=sampled[start:start+CONFIG["batch_size"]]; sample_ids.extend(x["state_id"] for x in batch)
                payload=build_losses(model,batch,stage)
                if payload["denominators"].get("list",0)==0:
                    continue
                optimizer.zero_grad(set_to_none=True); payload["loss"].backward()
                for n,p in model.named_parameters():
                    if p.requires_grad and p.grad is not None: grads[n.split(".")[1] if n.startswith("base.") else n.split(".")[0]] += float(p.grad.norm().detach())
                optimizer.step(); stage_steps += 1; epoch_loss.append(float(payload["loss"].detach()))
            metrics=validate(model,val_states); score=_selection_score(metrics)
            row={"stage":stage,"epoch":local_epoch,"global_epoch":global_epoch,"optimizer_steps":math.ceil(len(sampled)/CONFIG["batch_size"]),"mean_loss":sum(epoch_loss)/max(1,len(epoch_loss)),"sample_ids":sample_ids,"gradient_norm_sums":dict(grads),"validation":metrics,"selection_score":score}
            logs.append(row)
            if best is None or score>best:
                best=score;best_state=copy.deepcopy(model.state_dict());best_epoch=global_epoch;stale=0
            else: stale+=1
            if stage==2 and stale>=CONFIG["patience"]: break
        delta={k:float((model.state_dict()[k]-stage_start[k]).abs().max()) for k in model.state_dict() if torch.is_floating_point(model.state_dict()[k])}
        stage_audits.append({"stage":stage,"trainable_parameters":trainable,"optimizer_steps":stage_steps,"parameter_delta_max":delta})
        if stage==1: torch.save({"selector_state_dict":model.state_dict(),"source_actor_hash":source_hash,"stage":1},OUT/"checkpoint_stage1.pt")
    if best_state is None: raise RuntimeError("no best checkpoint selected")
    model.load_state_dict(best_state,strict=True)
    frozen_after=module_hash(model,frozen_prefixes)
    split_hash=hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest()
    checkpoint={"selector_state_dict":model.state_dict(),"source_actor_hash":source_hash,"selector_state_dict_hash":tensor_hash(model.state_dict()),"config":CONFIG,"split_hash":split_hash,"selected_epoch":best_epoch}
    torch.save(checkpoint,OUT/"checkpoint_best.pt")
    reloaded=RelativeIGSelector(load_v2()[0],epsilon=EPS); reloaded.load_state_dict(torch.load(OUT/"checkpoint_best.pt",map_location="cpu",weights_only=False)["selector_state_dict"],strict=True)
    summary={"source_actor_hash":source_hash,"selector_state_dict_hash":checkpoint["selector_state_dict_hash"],"selected_epoch":best_epoch,"selection_score":best,
             "runtime_states":len(runtime),"train_states":len(train_states),"validation_states":len(val_states),"frozen_before_hash":frozen_before,"frozen_after_hash":frozen_after,"frozen_unchanged":frozen_before==frozen_after,
             "trainable_final":[n for n,p in model.named_parameters() if p.requires_grad],"stage_audits":stage_audits,"final_validation":validate(model,val_states),"formal_test_accessed":False}
    write_jsonl(OUT/"training_log.jsonl",logs);write_json(OUT/"training_summary.json",summary)
    return summary


def main() -> None:
    print(json.dumps(train(),ensure_ascii=False))


if __name__=="__main__": main()

