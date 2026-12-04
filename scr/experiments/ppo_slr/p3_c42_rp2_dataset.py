"""C42-RP2 data reconstruction and bounded 100-step gold audit.

This module never reads MK09/MK10.  Historical value tables are treated as
proxy labels; the environment observation is the sole action-index authority.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "scr/experiments/ppo_slr"
sys.path[:0] = [str(ROOT / "scr"), str(HERE)]

import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from relative_ig_acceptance_gate import RelativeIGAcceptanceGate

OUT = ROOT / "results/p3_c42_rp2_mbpt"
TABLES = ROOT / "results/p3_c41_effective_learning/same_state_value_tables.json"
SEED = 735
EPS = 1.0e-6


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def base_instance(scenario_id: str) -> str:
    return scenario_id.split("_")[0].lower()


def parent_composite_id(scenario_or_id: Any) -> str:
    """Recover the physical parent before duration/rho/seed variants."""
    if hasattr(scenario_or_id, "metadata"):
        row = scenario_or_id.metadata.get("row", {})
        explicit = row.get("parent_composite_id")
        sid = scenario_or_id.scenario_id
        # Several legacy manifests populated parent_composite_id with the full
        # scenario id.  That is not a family identifier and would leak d/rho
        # variants across a nominal holdout, so only trust a genuinely coarser id.
        if (explicit and str(explicit).lower() != str(sid).lower()
                and not re.search(r"_(?:d\d+|rho|s\d+)", str(explicit).lower())):
            return str(explicit)
    else:
        sid = str(scenario_or_id)
    match = re.match(r"^(mk\d+_td[^_]+_m\d+)", sid.lower())
    return match.group(1) if match else re.sub(r"_s\d+(?:_mb_pt)?$", "", sid.lower())


def is_train_composite(sc: Any) -> bool:
    row = sc.metadata.get("row", {})
    return row.get("scenario_mode") == "MB+PT" and base_instance(sc.scenario_id) in {
        "mk01", "mk02", "mk03", "mk04", "mk05", "mk06"
    }


def action_key(move: Any) -> str:
    return "|".join(map(str, (
        move.action_type, move.operation_id, int(move.target_machine),
        int(move.insertion_start), int(move.insertion_end)
    )))


def enumerate_legal_rows(env: Any, obs: Any, check_equivalence: bool = True) -> List[Dict[str, Any]]:
    moves = env.get_candidate_actions()
    ig = int(obs.greedy_flat_action_index)
    gate = RelativeIGAcceptanceGate(max_steps=100, mode="G0", cache_size=0)
    rows: List[Dict[str, Any]] = []
    seen = set()
    for op, allowed in enumerate(obs.residual_operator_mask):
        if not allowed:
            continue
        masks = obs.residual_candidate_masks_by_operator.get(op, [])
        features = obs.candidate_features_by_operator.get(op, [])
        for can, legal in enumerate(masks):
            if not legal:
                continue
            if can >= len(features):
                raise RuntimeError(f"candidate feature row missing: op={op} can={can}")
            flat = int(round(float(features[can][0])))
            if flat < 0 or flat >= len(moves):
                raise RuntimeError(f"flat action out of range: {flat}")
            roundtrip = tuple(map(int, obs.action_view.original_view.from_flat_index(flat)))
            if roundtrip != (int(op), int(can)):
                raise RuntimeError(f"original flat roundtrip mismatch: {flat}: {roundtrip}!={(op,can)}")
            if not obs.original_flat_action_mask[flat] or flat == ig:
                raise RuntimeError(f"residual row maps to illegal/IG flat: {flat}")
            move = moves[flat]
            key = action_key(move)
            if (op, can, flat, key) in seen:
                raise RuntimeError(f"duplicate residual mapping: {(op,can,flat,key)}")
            seen.add((op, can, flat, key))
            equivalent = bool(check_equivalence and gate._equivalent_next_state(env, ig, flat))
            rows.append({
                "operator": int(op), "candidate": int(can), "flat": flat,
                "action_key": key, "action_type": str(move.action_type),
                "operation_id": str(move.operation_id), "target_machine": int(move.target_machine),
                "insertion_start": int(move.insertion_start), "insertion_end": int(move.insertion_end),
                "legal": True, "equivalent_to_ig": equivalent,
            })
    return rows


def _proxy_map(table: Dict[str, Any]) -> Dict[Tuple[int, int, int], Dict[str, Any]]:
    return {
        (int(x["operator"]), int(x["candidate"]), int(x["idx"])): x
        for x in table.get("candidates", [])
    }


def replay_states() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    scenarios = {s.scenario_id: s for s in pipe.load_scenarios(pipe.TRAIN_MANIFEST) if is_train_composite(s)}
    table_rows = json.loads(TABLES.read_text(encoding="utf-8"))
    tables = [x for x in table_rows if x.get("scenario_id") in scenarios]
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in tables:
        grouped[row["scenario_id"]].append(row)
    state_rows, candidate_rows = [], []
    reasons = Counter()
    for sid in sorted(grouped):
        sc = scenarios[sid]
        env = pipe.make_env(sc, max_steps=100)
        for table in sorted(grouped[sid], key=lambda x: int(x["state_step"])):
            step = int(table["state_step"])
            while env.step_count < step and not env.done:
                prior = build_greedy_residual_observation_from_env(env)
                env.step(int(prior.greedy_flat_action_index))
            state_id = f"{sid}::s{step}"
            family = parent_composite_id(sc)
            mk = base_instance(sid)
            if env.done or env.step_count != step:
                reasons["unreachable"] += 1
                state_rows.append({"state_id": state_id, "scenario_id": sid, "state_step": step,
                                   "parent_composite_id": family, "base_instance": mk,
                                   "status": "unreachable", "candidate_count": 0})
                continue
            obs = build_greedy_residual_observation_from_env(env)
            fingerprint = RelativeIGAcceptanceGate._state_fingerprint(env)
            ig = int(obs.greedy_flat_action_index)
            if ig != int(table["ig_index"]):
                reasons["ig_mismatch"] += 1
                status = "ig_mismatch"
            else:
                status = "accepted"
            legal_rows = enumerate_legal_rows(env, obs, check_equivalence=True)
            pmap = _proxy_map(table)
            accepted = 0
            for row in legal_rows:
                proxy = pmap.get((row["operator"], row["candidate"], row["flat"]))
                if row["equivalent_to_ig"]:
                    label_status = "filtered_equivalent"
                    reasons[label_status] += 1
                elif proxy is None or not proxy.get("feasible") or proxy.get("J") is None:
                    label_status = "unlabeled"
                    reasons[label_status] += 1
                else:
                    label_status = "proxy"
                    accepted += 1
                proxy_j = None if proxy is None else proxy.get("J")
                proxy_gain = None
                if proxy_j is not None:
                    proxy_gain = (float(table["ig_J"]) - float(proxy_j)) / (1.0 + abs(float(table["ig_J"])))
                candidate_rows.append({
                    **row, "state_id": state_id, "scenario_id": sid, "state_step": step,
                    "parent_composite_id": family, "base_instance": mk,
                    "fingerprint": fingerprint, "ig_flat": ig, "ig_proxy_J": table.get("ig_J"),
                    "proxy_J": proxy_j, "proxy_gain": proxy_gain, "gold_J": None,
                    "gold_gain": None, "label_source": label_status,
                })
            positive = sum(1 for x in candidate_rows if x["state_id"] == state_id and x.get("proxy_gain") is not None and x["proxy_gain"] > EPS and x["label_source"] == "proxy")
            state_rows.append({
                "state_id": state_id, "scenario_id": sid, "state_step": step,
                "parent_composite_id": family, "base_instance": mk,
                "fingerprint": fingerprint, "status": status, "ig_flat": ig,
                "table_ig_flat": int(table["ig_index"]), "ig_proxy_J": table.get("ig_J"),
                "candidate_count": len(legal_rows), "accepted_candidate_count": accepted,
                "equivalent_count": sum(int(x["equivalent_to_ig"]) for x in legal_rows),
                "proxy_positive_count": positive,
                "historical_proxy_class": "proxy_positive" if positive else "proxy_no_positive",
            })
            if not env.done:
                env.step(ig)
    audit = {
        "raw_table_states": len(tables), "state_manifest_count": len(state_rows),
        "candidate_count": len(candidate_rows), "reason_counts": dict(reasons),
        "proxy_positive_states": sum(x.get("proxy_positive_count", 0) > 0 for x in state_rows),
        "proxy_no_positive_states": sum(x.get("proxy_positive_count", 0) == 0 and x.get("status") != "unreachable" for x in state_rows),
        "states_by_mk": dict(Counter(x["base_instance"] for x in state_rows)),
        "formal_test_accessed": False,
    }
    return state_rows, candidate_rows, audit


def split_parent_families(states: List[Dict[str, Any]], seed: int = SEED) -> Dict[str, Any]:
    fam_mk = {}
    for row in states:
        fam_mk[row["parent_composite_id"]] = row["base_instance"]
    by_mk: Dict[str, List[str]] = defaultdict(list)
    for family, mk in fam_mk.items():
        by_mk[mk].append(family)
    rng = random.Random(seed)
    for values in by_mk.values():
        values.sort(); rng.shuffle(values)
    # Ten physical parents exist.  Hold out one MK01 parent and the sole MK06
    # parent; MK02--MK05 have one family each and therefore cannot cover both sides.
    val = set()
    if by_mk.get("mk01"):
        val.add(by_mk["mk01"][0])
    if by_mk.get("mk06"):
        val.add(by_mk["mk06"][0])
    all_families = set(fam_mk)
    train = all_families - val
    split = {
        "seed": seed, "train_families": sorted(train), "validation_families": sorted(val),
        "intersection": sorted(train & val),
        "unavoidable_single_family_instances": [mk for mk, fs in sorted(by_mk.items()) if len(fs) == 1],
        "counts": {},
    }
    for name, pool in (("train", train), ("validation", val)):
        subset = [x for x in states if x["parent_composite_id"] in pool]
        split["counts"][name] = {
            "states": len(subset), "families": len(pool),
            "by_mk": dict(Counter(x["base_instance"] for x in subset)),
        }
    if split["intersection"]:
        raise RuntimeError("parent-family leakage")
    return split


def sampling_weights(states: List[Dict[str, Any]], split: Dict[str, Any]) -> Dict[str, Any]:
    train = set(split["train_families"])
    usable = [x for x in states if x["parent_composite_id"] in train and x.get("status") != "unreachable"]
    mk_count = Counter(x["base_instance"] for x in usable)
    fam_count = Counter(x["parent_composite_id"] for x in usable)
    mk_family_count = Counter()
    for family in train:
        mk = next((x["base_instance"] for x in usable if x["parent_composite_id"] == family), None)
        if mk: mk_family_count[mk] += 1
    rows = []
    for x in usable:
        mk, family = x["base_instance"], x["parent_composite_id"]
        weight = 1.0 / max(1, len(mk_count)) / max(1, mk_family_count[mk]) / max(1, fam_count[family])
        rows.append({"state_id": x["state_id"], "weight": weight, "base_instance": mk, "parent_composite_id": family})
    total = sum(x["weight"] for x in rows) or 1.0
    for row in rows:
        row["weight"] /= total
    return {"seed": SEED, "scheme": "equal-MK/equal-family/equal-state", "rows": rows}


def build_gold_plan(states: List[Dict[str, Any]], candidates: List[Dict[str, Any]], split: Dict[str, Any]) -> List[Dict[str, Any]]:
    valid = [x for x in candidates if x["label_source"] == "proxy" and not x["equivalent_to_ig"]]
    by_mk_sign: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in valid:
        gain = float(row["proxy_gain"])
        sign = "positive" if gain > EPS else ("negative" if gain < -EPS else "equal")
        by_mk_sign[(row["base_instance"], sign)].append(row)
    rng = random.Random(SEED)
    for rows in by_mk_sign.values():
        rows.sort(key=lambda x: (x["parent_composite_id"], x["state_id"], x["operator"], x["candidate"], x["flat"])); rng.shuffle(rows)
    chosen, used_states = [], set()
    train = set(split["train_families"])
    for mk in [f"mk{i:02d}" for i in range(1, 7)]:
        order = ["positive", "negative", "equal"] * 4
        for sign in order:
            if sum(x["base_instance"] == mk for x in chosen) >= 10:
                break
            pool = by_mk_sign.get((mk, sign), [])
            pick = next((x for x in pool if (x["state_id"], x["action_key"]) not in used_states), None)
            if pick is None:
                pool = [x for s in ("positive", "negative", "equal") for x in by_mk_sign.get((mk, s), [])]
                pick = next((x for x in pool if (x["state_id"], x["action_key"]) not in used_states), None)
            if pick is None:
                break
            used_states.add((pick["state_id"], pick["action_key"]))
            chosen.append({
                "gold_id": f"g{len(chosen):03d}", "state_id": pick["state_id"],
                "scenario_id": pick["scenario_id"], "state_step": pick["state_step"],
                "fingerprint": pick["fingerprint"], "parent_composite_id": pick["parent_composite_id"],
                "base_instance": mk, "split": "train" if pick["parent_composite_id"] in train else "validation",
                "operator": pick["operator"], "candidate": pick["candidate"], "flat": pick["flat"],
                "action_key": pick["action_key"], "action_type": pick["action_type"],
                "target_machine": pick["target_machine"], "proxy_gain": pick["proxy_gain"],
            })
    # Some small MK instances have fewer than ten non-equivalent, proxy-labeled
    # pairs.  Freeze a deterministic cross-MK top-up before any gold outcome is
    # observed; the final plan records the resulting per-MK distribution.
    if len(chosen) < 60:
        fallback = sorted(valid, key=lambda x:(x["base_instance"],x["parent_composite_id"],x["state_id"],x["operator"],x["candidate"],x["flat"]))
        for pick in fallback:
            key=(pick["state_id"],pick["action_key"])
            if key in used_states:continue
            used_states.add(key)
            chosen.append({"gold_id":f"g{len(chosen):03d}","state_id":pick["state_id"],"scenario_id":pick["scenario_id"],"state_step":pick["state_step"],"fingerprint":pick["fingerprint"],"parent_composite_id":pick["parent_composite_id"],"base_instance":pick["base_instance"],"split":"train" if pick["parent_composite_id"] in train else "validation","operator":pick["operator"],"candidate":pick["candidate"],"flat":pick["flat"],"action_key":pick["action_key"],"action_type":pick["action_type"],"target_machine":pick["target_machine"],"proxy_gain":pick["proxy_gain"],"quota_adjustment":"cross_mk_top_up_due_to_small_instance_shortage"})
            if len(chosen)>=60:break
    if len(chosen) != 60:
        raise RuntimeError(f"gold plan requires 60 pairs, got {len(chosen)}")
    return chosen


def execute_gold_plan(plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    scenarios = {s.scenario_id: s for s in pipe.load_scenarios(pipe.TRAIN_MANIFEST) if is_train_composite(s)}
    by_sid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in plan: by_sid[row["scenario_id"]].append(row)
    gate = RelativeIGAcceptanceGate(max_steps=100, mode="G0", cache_size=512)
    results = []
    for sid in sorted(by_sid):
        env = pipe.make_env(scenarios[sid], max_steps=100)
        for item in sorted(by_sid[sid], key=lambda x: int(x["state_step"])):
            while env.step_count < int(item["state_step"]) and not env.done:
                obs0 = build_greedy_residual_observation_from_env(env); env.step(int(obs0.greedy_flat_action_index))
            row = dict(item)
            if env.done or RelativeIGAcceptanceGate._state_fingerprint(env) != item["fingerprint"]:
                row.update({"comparable": False, "error": "gold_state_unreachable_or_fingerprint_mismatch"}); results.append(row); continue
            obs = build_greedy_residual_observation_from_env(env)
            candidates = {(x["flat"], x["action_key"]): x for x in enumerate_legal_rows(env, obs, check_equivalence=True)}
            if (int(item["flat"]), item["action_key"]) not in candidates:
                row.update({"comparable": False, "error": "candidate_mapping_changed"}); results.append(row); continue
            ib = gate._run_branch(env, int(obs.greedy_flat_action_index))
            rb = gate._run_branch(env, int(item["flat"]))
            comparable = bool(ib.get("explicit_valid") and rb.get("explicit_valid") and not ib.get("truncated") and not rb.get("truncated") and ib.get("J") is not None and rb.get("J") is not None)
            gain = None if not comparable else (float(ib["J"]) - float(rb["J"])) / (1.0 + abs(float(ib["J"])))
            row.update({"ig_flat": int(obs.greedy_flat_action_index), "ig_branch": ib, "candidate_branch": rb,
                        "gold_gain": gain, "gold_J": rb.get("J"), "ig_gold_J": ib.get("J"),
                        "comparable": comparable, "error": None})
            results.append(row)
    return results


def gold_audit(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    comparable = [x for x in results if x.get("comparable")]
    signs = lambda v: "positive" if v > EPS else ("negative" if v < -EPS else "equal")
    confusion = Counter((signs(float(x["proxy_gain"])), signs(float(x["gold_gain"]))) for x in comparable)
    return {
        "planned": len(results), "comparable": len(comparable),
        "incomplete_or_truncated": len(results) - len(comparable),
        "proxy_gold_sign_confusion": {f"{a}->{b}": n for (a,b),n in confusion.items()},
        "mae": (sum(abs(float(x["proxy_gain"]) - float(x["gold_gain"])) for x in comparable) / len(comparable)) if comparable else None,
        "by_mk": dict(Counter(x["base_instance"] for x in results)),
        "by_split": dict(Counter(x["split"] for x in results)),
    }


def apply_gold(candidates: List[Dict[str, Any]], gold: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    lookup = {(x["state_id"], x["action_key"]): x for x in gold if x.get("comparable")}
    out = []
    for row in candidates:
        row = dict(row); g = lookup.get((row["state_id"], row["action_key"]))
        if g:
            row.update({"gold_J": g.get("gold_J"), "gold_gain": g.get("gold_gain"), "label_source": "gold"})
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--skip-gold", action="store_true")
    args = parser.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    states, candidates, audit = replay_states()
    split = split_parent_families(states); weights = sampling_weights(states, split)
    plan = build_gold_plan(states, candidates, split)
    write_jsonl(OUT / "state_manifest.jsonl", states)
    write_json(OUT / "family_split.json", split)
    write_json(OUT / "sampling_weights.json", weights)
    write_json(OUT / "gold_plan.json", plan)
    gold = [] if args.skip_gold else execute_gold_plan(plan)
    if gold:
        candidates = apply_gold(candidates, gold)
        write_jsonl(OUT / "gold_branches.jsonl", gold)
        write_json(OUT / "proxy_gold_audit.json", gold_audit(gold))
    write_jsonl(OUT / "candidate_labels.jsonl", candidates)
    write_json(OUT / "dataset_audit.json", audit)
    print(json.dumps({**audit, "gold_plan": len(plan), "gold_executed": len(gold)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

