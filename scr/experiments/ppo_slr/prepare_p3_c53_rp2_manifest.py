"""Build a fresh, auditable C53-RP2 Hurink MB+PT manifest.

RP2 is intentionally independent of the historical C53 snapshot.  It creates
explicit successor/failed-machine interactions for the coupled bucket and
records the relation evidence used for the frozen label.
"""
from __future__ import annotations

import copy, hashlib, json, math, random, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "scr"), str(HERE)]
from hurink_rdata_adapter import INSTANCE_NAMES, build_checked_initial_schedule, load_and_validate, source_sha256
from composite_disturbance import classify_composite_event, create_composite_mb_pt_event

OUT = ROOT / "results" / "p3_c53_rp2_hurink12_mbpt"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 202653
UPSTREAM = "ac4c3402312bfbeafcf4472d78be567d4e6b46ab"


def make_event(op, detect: int, mb_machine: int, rho: float, mb_duration: int):
    p = int(op["proc_time"])
    actual = max(int(math.ceil(p * rho)), p + 1)
    pt = {
        "type": "processing_time_extension",
        "source_operation_key": [int(op["job_id"]), int(op["op_id"])],
        "machine_id": int(op["machine_id"]), "detect_time": float(detect),
        "planned_start_time": int(op["start_time"]), "planned_proc_time": p,
        "planned_end_time": int(op["end_time"]), "rho": float(rho),
        "actual_proc_time": actual, "actual_end_time": int(op["start_time"]) + actual,
        "overrun_duration": actual - p, "start_time": int(op["start_time"]),
        "end_time": int(op["start_time"]) + actual,
    }
    mb = {"type": "machine_breakdown", "machine_id": int(mb_machine),
          "start_time": int(detect), "end_time": int(detect + mb_duration)}
    return create_composite_mb_pt_event(mb, pt, float(detect))


def evidence(original, event, cls):
    mbc = cls.get("mb_classification", {})
    ptc = cls.get("pt_classification", {})
    mb_keys = set(map(tuple, mbc.get("affected_keys", []))) | set(map(tuple, mbc.get("interrupted_keys", [])))
    pt_affected = set((int(o["job_id"]), int(o["op_id"])) for o in ptc.get("affected_operations", []))
    pt_propagated = set(map(tuple, cls.get("propagated_keys", [])))
    cross = sorted(mb_keys & (pt_affected | pt_propagated))
    scope_extra = sorted(set(map(tuple, cls.get("scope_keys", []))) - (set(map(tuple, cls.get("direct_keys", []))) | set(map(tuple, cls.get("interrupted_keys", [])))))
    source = tuple(int(x) for x in event["pt_event"]["source_operation_key"])
    coupled = bool(cross or scope_extra)
    paths = [{"from_pt_source": list(source), "to_operation": list(k), "via": "shared_failed_machine_or_precedence"} for k in cross]
    return {"coupled": coupled, "cross_keys": [list(k) for k in cross], "scope_expansion_keys": [list(k) for k in scope_extra], "propagated_keys": [list(k) for k in sorted(pt_propagated)], "paths": paths}


def build_candidate(original, name, op, successor, severity, label, ordinal):
    p = max(1, int(op["end_time"]) - int(op["start_time"]))
    # The source is executing at detection; the successor starts at/near its
    # planned end.  Failing the successor's machine makes the interaction
    # physically testable without changing machine eligibility.
    if label == "coupled":
        if successor is None or int(successor["machine_id"]) == int(op["machine_id"]):
            return None, "no_distinct_successor_machine"
        detect = int(op["end_time"]) - max(1, min(p - 1, max(1, p // 2)))
        mb_machine = int(successor["machine_id"])
        mb_duration = max(2, int(math.ceil(p * (0.50 if severity == "light" else 1.00))))
    else:
        detect = int(op["start_time"]) + max(1, min(p - 1, int(round(p * 0.50))))
        machines = sorted({int(x["machine_id"]) for x in original if int(x["machine_id"]) != int(op["machine_id"])})
        if successor is not None:
            machines = [m for m in machines if m != int(successor["machine_id"])] or machines
        if not machines:
            return None, "no_alternate_failure_machine"
        mb_machine = machines[(ordinal + (1 if severity == "light" else 2)) % len(machines)]
        mb_duration = max(2, int(math.ceil(p * (0.25 if severity == "light" else 0.50))))
    rho = 1.25 if severity == "light" else 1.50
    try:
        event = make_event(op, detect, mb_machine, rho, mb_duration)
        cls = classify_composite_event(original, event)
        ev = evidence(original, event, cls)
        if (label == "coupled") != ev["coupled"]:
            return None, "evidence_label_mismatch"
        return {"event": event, "classification": cls, "evidence": ev, "op": op, "anchor": [list((int(op["job_id"]), int(op["op_id"]))), detect, mb_machine, rho, mb_duration]}, ""
    except Exception as exc:
        return None, type(exc).__name__ + ": " + str(exc)


def main():
    rng = random.Random(SEED)
    scenarios, attempts, reports = [], [], []
    for name in INSTANCE_NAMES:
        inst, rep = load_and_validate(name)
        original = build_checked_initial_schedule(inst)
        reports.append({**rep, "source_sha256": source_sha256(name)})
        by_job = defaultdict(list)
        for op in original:
            by_job[int(op["job_id"])].append(op)
        pairs = []
        for job_ops in by_job.values():
            ops = sorted(job_ops, key=lambda x: int(x["op_id"]))
            pairs.extend((a, b) for a, b in zip(ops, ops[1:]))
        pools = {(severity, label): [] for severity in ("light", "heavy") for label in ("coupled", "independent")}
        seen = set()
        # A bounded deterministic prefix is sufficient because each Hurink
        # instance has many job-successor pairs.  This keeps preparation
        # reproducible and avoids an unbounded all-pairs classification pass.
        for idx, (op, successor) in enumerate(pairs[:40]):
            for severity in ("light", "heavy"):
                for label in ("coupled", "independent"):
                    candidate, reason = build_candidate(original, name, op, successor, severity, label, idx)
                    anchor = (name, int(op["job_id"]), int(op["op_id"]), severity, label, idx)
                    if candidate is not None:
                        key = json.dumps(candidate["anchor"], sort_keys=True)
                        if key in seen:
                            continue
                        seen.add(key); pools[(severity, label)].append(candidate)
                    attempts.append({"instance": name, "severity": severity, "requested_label": label, "anchor": list(anchor[1:]), "valid": candidate is not None, "reason": reason})
        # Five of each class per severity when available; fill only from the
        # same severity and record any unavoidable coverage gap.
        for severity in ("light", "heavy"):
            selected = []
            for label in ("coupled", "independent"):
                pool = list(pools[(severity, label)]); rng.shuffle(pool); selected.extend((label, x) for x in pool[:5])
            if len(selected) < 10:
                rest = [(lab, x) for lab in ("coupled", "independent") for x in pools[(severity, lab)] if x not in [z[1] for z in selected]]
                rng.shuffle(rest); selected.extend(rest[:10 - len(selected)])
            for label, item in selected[:10]:
                idx = len([x for x in scenarios if x["base_instance"] == name]) + 1
                anchor = item["anchor"]
                sid = f"p3c53rp2_{name.lower()}_{severity}_{idx:02d}_{hashlib.sha1(json.dumps([name, severity, anchor], sort_keys=True).encode()).hexdigest()[:10]}"
                scenarios.append({"scenario_id": sid, "base_instance": name, "severity": severity, "seed": SEED + len(scenarios), "source_commit": UPSTREAM, "scenario_mode": "MB+PT", "coupling_label": "composite-coupled" if label == "coupled" else "composite-independent", "original_schedule": copy.deepcopy(original), "event": dict(item["event"]), "classification_summary": item["classification"].get("classification_summary", {}), "coupling_evidence": item["evidence"], "source_operation_key": item["event"]["pt_event"]["source_operation_key"], "physical_valid": True, "algorithm_validity_status": "frozen_pre_evaluation_rp2", "generation_anchor": [name, *anchor]})
    counts = {n: sum(x["base_instance"] == n for x in scenarios) for n in INSTANCE_NAMES}
    payload = {"schema": "p3_c53_rp2_hurink12_mbpt_manifest_v1", "seed": SEED, "source_repository": "SchedulingLab/fjsp-instances", "source_path": "hurink/rdata", "source_commit": UPSTREAM, "license": "MIT (SchedulingLab, 2022)", "scenario_count": len(scenarios), "target_per_instance": 20, "severity_target": {"light": 10, "heavy": 10}, "instances": list(INSTANCE_NAMES), "instance_reports": reports, "generation_attempts": attempts, "scenarios": scenarios, "counts_per_instance": counts, "coupling_counts": {"composite-coupled": sum(x["coupling_label"] == "composite-coupled" for x in scenarios), "composite-independent": sum(x["coupling_label"] == "composite-independent" for x in scenarios)}, "formal_test_accessed": False, "algorithm_results_used_for_generation": False}
    path = OUT / "frozen_manifest.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest(); (OUT / "frozen_manifest.sha256").write_text(digest, encoding="utf-8")
    (OUT / "source_manifest.json").write_text(json.dumps({"repository": "SchedulingLab/fjsp-instances", "commit": UPSTREAM, "path": "hurink/rdata", "license": "MIT", "files": reports}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"scenario_count": len(scenarios), "counts_per_instance": counts, "coupling_counts": payload["coupling_counts"], "attempts": len(attempts), "sha256": digest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
