"""Adapter for the pinned SchedulingLab Hurink R-data JSON instances.

The upstream JSON uses zero-based machine identifiers.  The existing scheduler
and LocalReschedulingEnv use one-based identifiers, so conversion is explicit
and recorded in the returned metadata; the source JSON is never modified.
"""
from __future__ import annotations
import copy, hashlib, json
from pathlib import Path
from typing import Any, Dict, Iterable

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "hurink_rdata_12"
INSTANCE_NAMES = ("LA01","LA03","LA06","LA08","LA16","LA18","LA21","LA23","LA26","LA28","LA36","LA38")
EXPECTED = {"LA01":(10,5,50),"LA03":(10,5,50),"LA06":(15,5,75),"LA08":(15,5,75),
            "LA16":(10,10,100),"LA18":(10,10,100),"LA21":(15,10,150),"LA23":(15,10,150),
            "LA26":(20,10,200),"LA28":(20,10,200),"LA36":(15,15,225),"LA38":(15,15,225)}

def load_hurink_json(name: str, data_dir: Path = DATA_DIR) -> Dict[str, Any]:
    key = name.upper()
    path = data_dir / f"{key.lower()}.json"
    if not path.exists():
        raise FileNotFoundError(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "machines" not in raw or "jobs" not in raw:
        raise ValueError(f"{path}: expected machines/jobs fields")
    return raw

def to_scheduler_instance(raw: Dict[str, Any], name: str = "Hurink") -> Dict[str, Any]:
    m = int(raw["machines"])
    jobs = []
    for j, raw_job in enumerate(raw["jobs"], 1):
        ops = []
        for o, raw_op in enumerate(raw_job, 1):
            opts = []
            for choice in raw_op:
                if "machine" not in choice or "processing" not in choice:
                    raise ValueError(f"{name} J{j}-O{o}: missing machine/processing")
                machine = int(choice["machine"])
                proc = int(choice["processing"])
                if not 0 <= machine < m or proc <= 0:
                    raise ValueError(f"{name} J{j}-O{o}: invalid machine/time {choice}")
                opts.append((machine + 1, proc))
            if not opts:
                raise ValueError(f"{name} J{j}-O{o}: empty machine eligibility")
            ops.append(opts)
        jobs.append(ops)
    return {"num_jobs": len(jobs), "num_machines": m, "avg_flexibility": None,
            "jobs": jobs, "dataset": "hurink-rdata", "external_instance_name": name.upper(),
            "machine_id_source": "upstream_zero_based_converted_to_one_based"}

def validate_instance(instance: Dict[str, Any], name: str | None = None) -> Dict[str, Any]:
    key = (name or instance.get("external_instance_name", "")).upper()
    jobs, machines = instance["jobs"], int(instance["num_machines"])
    operations = sum(len(x) for x in jobs)
    errors = []
    if key in EXPECTED and (len(jobs), machines, operations) != EXPECTED[key]:
        errors.append(f"size {(len(jobs),machines,operations)} != expected {EXPECTED[key]}")
    for j, job in enumerate(jobs, 1):
        for o, opts in enumerate(job, 1):
            if not opts: errors.append(f"J{j}-O{o}: no machines")
            for machine, proc in opts:
                if not 1 <= int(machine) <= machines: errors.append(f"J{j}-O{o}: machine {machine}")
                if int(proc) <= 0: errors.append(f"J{j}-O{o}: processing {proc}")
    return {"valid": not errors, "name": key, "num_jobs": len(jobs), "num_machines": machines,
            "operations": operations, "errors": errors,
            "eligible_machine_counts": [len(opts) for job in jobs for opts in job]}

def load_and_validate(name: str, data_dir: Path = DATA_DIR) -> tuple[Dict[str, Any], Dict[str, Any]]:
    inst = to_scheduler_instance(load_hurink_json(name, data_dir), name)
    return inst, validate_instance(inst, name)

def build_checked_initial_schedule(instance: Dict[str, Any]) -> list[Dict[str, Any]]:
    from scheduler import build_initial_schedule
    report = validate_instance(instance)
    if not report["valid"]: raise ValueError(report)
    schedule = build_initial_schedule(instance)
    expected = report["operations"]
    if len(schedule) != expected: raise ValueError(f"schedule length {len(schedule)} != {expected}")
    # precedence, positive durations and machine eligibility checks
    by_key = {(int(x["job_id"]),int(x["op_id"])):x for x in schedule}
    for j, job in enumerate(instance["jobs"],1):
        prev_end = 0
        for o, opts in enumerate(job,1):
            row = by_key[(j,o)]
            if int(row["machine_id"]) not in {int(x[0]) for x in opts}: raise ValueError(f"illegal machine J{j}-O{o}")
            if int(row["start_time"]) < prev_end or int(row["end_time"]) <= int(row["start_time"]): raise ValueError(f"precedence/time J{j}-O{o}")
            prev_end = int(row["end_time"])
    return schedule

def source_sha256(name: str, data_dir: Path = DATA_DIR) -> Dict[str, str]:
    return {ext: hashlib.sha256((data_dir / f"{name.lower()}.{ext}").read_bytes()).hexdigest() for ext in ("json","txt")}

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--name", default=None)
    args = ap.parse_args(); names = [args.name.upper()] if args.name else list(INSTANCE_NAMES)
    out = []
    for name in names:
        inst, report = load_and_validate(name); schedule = build_checked_initial_schedule(inst)
        report["initial_schedule_operations"] = len(schedule); report["sha256"] = source_sha256(name); out.append(report)
    print(json.dumps(out, ensure_ascii=False, indent=2))
