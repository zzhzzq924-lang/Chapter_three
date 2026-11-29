import copy
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from local_reinsert_expansion_config import DEFAULT_LOCAL_REINSERT_EXPANSION_CONFIG
from composite_disturbance import build_disturbance_view, event_detect_time, get_mb_event, is_composite_event
from scheduler import overlaps


KEEP_RIGHT_SHIFT = "KEEP_RIGHT_SHIFT"
ALT_MACHINE_INSERT = "ALT_MACHINE_INSERT"
LOCAL_REINSERT = "LOCAL_REINSERT"
STOP = "STOP"

# Disabled by default; diagnostics can enable it without changing semantics.
COPY_PROFILE_ENABLED = False
COPY_PROFILE = {
    "copy_count": 0,
    "copy_elapsed_seconds": 0.0,
    "scope_log_length_total": 0,
    "scope_log_copy_seconds": 0.0,
}

def reset_copy_profile() -> None:
    for key in COPY_PROFILE:
        COPY_PROFILE[key] = 0 if key == "copy_count" or key == "scope_log_length_total" else 0.0

def get_copy_profile() -> Dict:
    return dict(COPY_PROFILE)


@dataclass
class RepairMove:
    operation_id: str
    job_id: int
    original_machine: int
    target_machine: int
    insertion_start: int
    insertion_end: int
    action_type: str
    estimated_completion: int
    estimated_start_shift: int
    estimated_machine_change: int
    estimated_downstream_delay: int
    feasibility_reason: str = "feasible"
    debug_info: Dict = field(default_factory=dict)


@dataclass
class RepairContext:
    instance: Dict
    original_schedule: List[Dict]
    event: Dict
    repaired_map: Dict[Tuple[int, int], Dict]
    machine_schedules: Dict[int, List[Tuple[int, int, Tuple[int, int]]]]
    frozen_keys: Set[Tuple[int, int]]
    direct_affected_keys: Set[Tuple[int, int]]
    remaining_keys: List[Tuple[int, int]]
    all_repair_keys: List[Tuple[int, int]]
    completed_keys: Set[Tuple[int, int]]
    warnings: List[str] = field(default_factory=list)
    generation_failure_reasons: Dict[str, int] = field(default_factory=dict)
    locked_keys: Set[Tuple[int, int]] = field(default_factory=set)
    scope_keys: Set[Tuple[int, int]] = field(default_factory=set)
    dynamic_scope_enabled: bool = False
    scope_expansion_log: List[Dict] = field(default_factory=list)
    disturbance_view: object = None


def op_key(op: Dict) -> Tuple[int, int]:
    return (op["job_id"], op["op_id"])


def operation_id(job_id: int, op_id: int) -> str:
    return f"J{job_id}-O{op_id}"


def build_initial_repair_context(
    instance: Dict,
    original_schedule: List[Dict],
    frozen_ops: List[Dict],
    reschedulable_ops: List[Dict],
    event: Dict,
    locked_keys: Optional[Set[Tuple[int, int]]] = None,
    dynamic_scope_enabled: bool = False,
) -> RepairContext:
    repaired_map = {}
    machine_schedules: Dict[int, List[Tuple[int, int, Tuple[int, int]]]] = {}
    frozen_keys = {op_key(op) for op in frozen_ops}
    direct_affected_keys = {op_key(op) for op in reschedulable_ops}

    for op in frozen_ops:
        new_op = copy.deepcopy(op)
        key = op_key(new_op)
        repaired_map[key] = new_op
        machine_schedules.setdefault(new_op["machine_id"], []).append(
            (new_op["start_time"], new_op["end_time"], key)
        )

    for machine_id in machine_schedules:
        machine_schedules[machine_id].sort()

    all_repair_keys = [
        op_key(op)
        for op in sorted(original_schedule, key=lambda item: (item["start_time"], item["job_id"], item["op_id"]))
        if op_key(op) not in frozen_keys
    ]
    mb_event = get_mb_event(event)
    failed_machine = mb_event.get("machine_id") if mb_event else None
    detect_time = event_detect_time(event)
    decision_keys = set(direct_affected_keys)
    for op in original_schedule:
        key = op_key(op)
        if key in frozen_keys:
            continue
        if mb_event and op["machine_id"] == failed_machine and op["end_time"] > detect_time:
            decision_keys.add(key)
    remaining_keys = [key for key in all_repair_keys if key in decision_keys]

    return RepairContext(
        instance=instance,
        original_schedule=copy.deepcopy(original_schedule),
        event=copy.deepcopy(event),
        repaired_map=repaired_map,
        machine_schedules=machine_schedules,
        frozen_keys=frozen_keys,
        direct_affected_keys=direct_affected_keys,
        remaining_keys=remaining_keys,
        all_repair_keys=all_repair_keys,
        completed_keys=set(frozen_keys),
        locked_keys=set(locked_keys or set()) | set(frozen_keys),
        scope_keys=set(decision_keys),
        dynamic_scope_enabled=bool(dynamic_scope_enabled),
        disturbance_view=build_disturbance_view(event),
    )


def copy_repair_context(context: RepairContext) -> RepairContext:
    started = time.perf_counter() if COPY_PROFILE_ENABLED else 0.0
    scope_started = time.perf_counter() if COPY_PROFILE_ENABLED else 0.0
    # Entries are append-only snapshots (trigger_key/added_keys/reasons); copy
    # the container while retaining the existing deep-copy semantics elsewhere.
    scope_log = list(context.scope_expansion_log)
    if COPY_PROFILE_ENABLED:
        COPY_PROFILE["scope_log_copy_seconds"] += time.perf_counter() - scope_started
        COPY_PROFILE["scope_log_length_total"] += len(scope_log)
    result = RepairContext(
        instance=context.instance,
        original_schedule=context.original_schedule,
        event=context.event,
        repaired_map=copy.deepcopy(context.repaired_map),
        machine_schedules=copy.deepcopy(context.machine_schedules),
        frozen_keys=set(context.frozen_keys),
        direct_affected_keys=set(context.direct_affected_keys),
        remaining_keys=list(context.remaining_keys),
        all_repair_keys=list(context.all_repair_keys),
        completed_keys=set(context.completed_keys),
        warnings=list(context.warnings),
        generation_failure_reasons=dict(context.generation_failure_reasons),
        locked_keys=set(context.locked_keys),
        scope_keys=set(context.scope_keys),
        dynamic_scope_enabled=bool(context.dynamic_scope_enabled),
        scope_expansion_log=scope_log,
        disturbance_view=copy.deepcopy(context.disturbance_view),
    )
    if COPY_PROFILE_ENABLED:
        COPY_PROFILE["copy_count"] += 1
        COPY_PROFILE["copy_elapsed_seconds"] += time.perf_counter() - started
    return result


def original_op_map(schedule: List[Dict]) -> Dict[Tuple[int, int], Dict]:
    return {op_key(op): op for op in schedule}


def next_repair_key(context: RepairContext) -> Optional[Tuple[int, int]]:
    for key in context.remaining_keys:
        if key not in context.completed_keys:
            return key
    return None


def next_completion_key(context: RepairContext) -> Optional[Tuple[int, int]]:
    for key in context.all_repair_keys:
        if key not in context.completed_keys:
            return key
    return None


def count_remaining_decision_ops(context: RepairContext) -> int:
    return sum(1 for key in context.remaining_keys if key not in context.completed_keys)


def count_remaining_completion_ops(context: RepairContext) -> int:
    return sum(1 for key in context.all_repair_keys if key not in context.completed_keys)


def context_key_consistency_errors(context: RepairContext) -> List[str]:
    """Return invariant violations for the decision/completion key sets."""
    errors: List[str] = []
    remaining = list(context.remaining_keys)
    if len(remaining) != len(set(remaining)):
        errors.append("duplicate_remaining_keys")
    overlap = sorted(set(remaining) & set(context.completed_keys))
    if overlap:
        errors.append("remaining_completed_overlap:" + ",".join(operation_id(*key) for key in overlap))
    locked_overlap = sorted(set(remaining) & set(context.locked_keys))
    if locked_overlap:
        errors.append("locked_remaining_overlap:" + ",".join(operation_id(*key) for key in locked_overlap))
    if not set(context.remaining_keys).issubset(set(context.scope_keys) | set(context.all_repair_keys)):
        errors.append("remaining_outside_scope_and_completion_universe")
    return errors


def record_generation_failure(context: RepairContext, reason: str) -> None:
    context.generation_failure_reasons[reason] = context.generation_failure_reasons.get(reason, 0) + 1


def get_prev_end(context: RepairContext, job_id: int, op_id: int) -> Optional[int]:
    if op_id == 1:
        return 0
    prev_key = (job_id, op_id - 1)
    prev_op = context.repaired_map.get(prev_key)
    if prev_op is None:
        context.warnings.append(
            f"missing predecessor for Job {job_id}-Op {op_id}; candidate generation blocked"
        )
        return None
    return int(prev_op["end_time"])


def find_earliest_start(
    context: RepairContext,
    machine_id: int,
    proc_time: int,
    earliest_start: int,
) -> int:
    mb_event = get_mb_event(context.event)
    failed_machine = mb_event.get("machine_id") if mb_event else None
    breakdown_start = mb_event.get("start_time", 0) if mb_event else 0
    breakdown_end = mb_event.get("end_time", 0) if mb_event else 0
    t = int(earliest_start)

    while True:
        if mb_event and machine_id == failed_machine and overlaps(t, t + proc_time, breakdown_start, breakdown_end):
            t = breakdown_end
            continue

        conflict = False
        for start_time, end_time, _ in context.machine_schedules.get(machine_id, []):
            if overlaps(t, t + proc_time, start_time, end_time):
                t = end_time
                conflict = True
                break

        if not conflict:
            return t


def build_move(
    context: RepairContext,
    old_op: Dict,
    target_machine: int,
    proc_time: int,
    earliest_start: int,
    action_type: str,
) -> RepairMove:
    start_time = find_earliest_start(context, target_machine, proc_time, earliest_start)
    end_time = start_time + proc_time
    machine_change = 0 if target_machine == old_op["machine_id"] else 1
    start_shift = abs(start_time - old_op["start_time"])
    downstream_delay = max(end_time - old_op["end_time"], 0)
    insert_position, predecessor_id, successor_id = local_insert_context(
        context,
        int(target_machine),
        int(start_time),
        int(end_time),
    )
    return RepairMove(
        operation_id=operation_id(old_op["job_id"], old_op["op_id"]),
        job_id=old_op["job_id"],
        original_machine=old_op["machine_id"],
        target_machine=target_machine,
        insertion_start=start_time,
        insertion_end=end_time,
        action_type=action_type,
        estimated_completion=end_time,
        estimated_start_shift=start_shift,
        estimated_machine_change=machine_change,
        estimated_downstream_delay=downstream_delay,
        feasibility_reason="feasible",
        debug_info={
            "op_id": old_op["op_id"],
            "proc_time": proc_time,
            "old_start": old_op["start_time"],
            "old_end": old_op["end_time"],
            "earliest_start": earliest_start,
            "insert_position": insert_position,
            "predecessor_operation_id": predecessor_id,
            "successor_operation_id": successor_id,
        },
    )


def build_move_at_start(
    context: RepairContext,
    old_op: Dict,
    target_machine: int,
    proc_time: int,
    start_time: int,
    earliest_start: int,
    action_type: str,
) -> RepairMove:
    end_time = int(start_time) + int(proc_time)
    machine_change = 0 if target_machine == old_op["machine_id"] else 1
    start_shift = abs(int(start_time) - int(old_op["start_time"]))
    downstream_delay = max(end_time - int(old_op["end_time"]), 0)
    insert_position, predecessor_id, successor_id = local_insert_context(
        context,
        int(target_machine),
        int(start_time),
        end_time,
    )
    return RepairMove(
        operation_id=operation_id(old_op["job_id"], old_op["op_id"]),
        job_id=old_op["job_id"],
        original_machine=old_op["machine_id"],
        target_machine=int(target_machine),
        insertion_start=int(start_time),
        insertion_end=end_time,
        action_type=action_type,
        estimated_completion=end_time,
        estimated_start_shift=start_shift,
        estimated_machine_change=machine_change,
        estimated_downstream_delay=downstream_delay,
        feasibility_reason="feasible",
        debug_info={
            "op_id": old_op["op_id"],
            "proc_time": int(proc_time),
            "old_start": old_op["start_time"],
            "old_end": old_op["end_time"],
            "earliest_start": int(earliest_start),
            "insert_position": insert_position,
            "predecessor_operation_id": predecessor_id,
            "successor_operation_id": successor_id,
        },
    )


def local_insert_context(
    context: RepairContext,
    machine_id: int,
    start_time: int,
    end_time: int,
) -> Tuple[int, str, str]:
    intervals = sorted(context.machine_schedules.get(machine_id, []))
    insert_position = sum(1 for start, _, _ in intervals if int(start) < int(start_time))
    predecessor_id = ""
    successor_id = ""
    for start, end, key in intervals:
        if int(end) <= int(start_time):
            predecessor_id = operation_id(key[0], key[1])
        elif int(start) >= int(end_time) and not successor_id:
            successor_id = operation_id(key[0], key[1])
            break
    return insert_position, predecessor_id, successor_id


def enumerate_local_reinsert_moves(
    context: RepairContext,
    old_op: Dict,
    target_machine: int,
    proc_time: int,
    release_time: int,
    top_k_per_operation: int,
    candidate_cap_per_operator: int,
) -> List[RepairMove]:
    earliest_start = find_earliest_start(context, target_machine, proc_time, release_time)
    candidate_starts = {int(earliest_start)}
    for seed in local_reinsert_seed_points(context, target_machine, proc_time, release_time, old_op):
        start_time = find_earliest_start(context, target_machine, proc_time, seed)
        if start_time >= int(release_time) and is_machine_slot_feasible(context, target_machine, proc_time, start_time):
            candidate_starts.add(int(start_time))

    moves = [
        build_move_at_start(
            context=context,
            old_op=old_op,
            target_machine=target_machine,
            proc_time=proc_time,
            start_time=start_time,
            earliest_start=release_time,
            action_type=LOCAL_REINSERT,
        )
        for start_time in sorted(candidate_starts)
    ]
    for move in moves:
        move.debug_info["local_reinsert_expansion_enabled"] = True
        move.debug_info["local_reinsert_expansion_mode"] = "topk_feasible_insertion_slots"
        move.debug_info["is_earliest_feasible_local_reinsert"] = (
            int(move.insertion_start) == int(earliest_start)
        )

    ordered = sorted(moves, key=_expanded_local_sort_key)
    earliest = [move for move in ordered if move.debug_info.get("is_earliest_feasible_local_reinsert")]
    others = [move for move in ordered if not move.debug_info.get("is_earliest_feasible_local_reinsert")]
    limit = max(1, min(int(top_k_per_operation), int(candidate_cap_per_operator)))
    return (earliest[:1] + others)[:limit]


def local_reinsert_seed_points(
    context: RepairContext,
    machine_id: int,
    proc_time: int,
    release_time: int,
    old_op: Dict,
) -> List[int]:
    event = context.event
    intervals = sorted(context.machine_schedules.get(machine_id, []))
    points = {
        int(release_time),
        int(old_op["start_time"]),
        int(old_op["end_time"]),
        int(event.get("start_time", event.get("detect_time", 0))),
        int(event.get("end_time", event.get("detect_time", 0))),
    }
    previous_end = 0
    for start_time, end_time, _ in intervals:
        points.add(max(int(release_time), int(previous_end)))
        points.add(max(int(release_time), int(end_time)))
        if int(start_time) - int(proc_time) >= int(release_time):
            points.add(int(start_time) - int(proc_time))
        previous_end = max(previous_end, int(end_time))
    points.add(max(int(release_time), int(previous_end)))
    return [point for point in sorted(points) if point >= int(release_time)]


def is_machine_slot_feasible(
    context: RepairContext,
    machine_id: int,
    proc_time: int,
    start_time: int,
) -> bool:
    end_time = int(start_time) + int(proc_time)
    mb_event = get_mb_event(context.event)
    failed_machine = int(mb_event.get("machine_id", -1)) if mb_event else -1
    breakdown_start = int(mb_event.get("start_time", 0)) if mb_event else 0
    breakdown_end = int(mb_event.get("end_time", 0)) if mb_event else 0
    if mb_event and int(machine_id) == failed_machine and overlaps(start_time, end_time, breakdown_start, breakdown_end):
        return False
    for scheduled_start, scheduled_end, _ in context.machine_schedules.get(machine_id, []):
        if overlaps(start_time, end_time, int(scheduled_start), int(scheduled_end)):
            return False
    return True


def _expanded_local_sort_key(move: RepairMove) -> Tuple:
    return (
        0 if move.debug_info.get("is_earliest_feasible_local_reinsert") else 1,
        move.estimated_completion,
        move.estimated_start_shift,
        move.estimated_downstream_delay,
        int(move.debug_info.get("insert_position", 0) or 0),
        move.insertion_start,
    )


def move_sort_key(move: RepairMove) -> Tuple:
    debug = move.debug_info or {}
    return (
        move.estimated_completion,
        move.estimated_start_shift,
        move.estimated_machine_change,
        move.estimated_downstream_delay,
        move.action_type,
        move.operation_id,
        move.target_machine,
        move.insertion_start,
        move.insertion_end,
        int(debug.get("insert_position", 0) or 0),
        str(debug.get("predecessor_operation_id", "")),
        str(debug.get("successor_operation_id", "")),
    )


def generate_candidate_moves(
    schedule: List[Dict],
    disturbance_event: Dict,
    repair_context: RepairContext,
    top_k: int = 32,
    include_stop: bool = True,
    rng_seed: Optional[int] = None,
    enable_local_reinsert_expansion: bool = DEFAULT_LOCAL_REINSERT_EXPANSION_CONFIG.enable_local_reinsert_expansion,
    local_reinsert_expansion_mode: str = DEFAULT_LOCAL_REINSERT_EXPANSION_CONFIG.expansion_mode,
    local_reinsert_top_k_per_operation: int = DEFAULT_LOCAL_REINSERT_EXPANSION_CONFIG.top_k_per_operation,
    local_reinsert_candidate_cap_per_step: int = DEFAULT_LOCAL_REINSERT_EXPANSION_CONFIG.candidate_cap_per_step,
    local_reinsert_candidate_cap_per_operator: int = DEFAULT_LOCAL_REINSERT_EXPANSION_CONFIG.candidate_cap_per_operator,
    operation_keys: Optional[List[Tuple[int, int]]] = None,
) -> List[RepairMove]:
    _ = schedule, disturbance_event
    # Opt-in multi-operation mode.  The mature path remains byte-for-byte
    # equivalent when operation_keys is None.  Each key is regenerated from
    # the same context, so all primitive moves still use the original
    # machine/gap feasibility code and masks.
    if operation_keys is not None and len(operation_keys) > 1:
        merged: List[RepairMove] = []
        for key in operation_keys:
            merged.extend(generate_candidate_moves(
                schedule=schedule, disturbance_event=disturbance_event,
                repair_context=repair_context, top_k=top_k, include_stop=False,
                rng_seed=None, enable_local_reinsert_expansion=enable_local_reinsert_expansion,
                local_reinsert_expansion_mode=local_reinsert_expansion_mode,
                local_reinsert_top_k_per_operation=local_reinsert_top_k_per_operation,
                local_reinsert_candidate_cap_per_step=local_reinsert_candidate_cap_per_step,
                local_reinsert_candidate_cap_per_operator=local_reinsert_candidate_cap_per_operator,
                operation_keys=[tuple(key)],
            ))
        dedup = {expanded_dedup_key(m) if enable_local_reinsert_expansion else legacy_dedup_key(m): m for m in merged}
        result = sorted(dedup.values(), key=move_sort_key)[:top_k]
        if include_stop and not result:
            return generate_candidate_moves(schedule, disturbance_event, repair_context, top_k,
                                            include_stop=True, operation_keys=None)
        return result
    candidates: List[RepairMove] = []
    current_key = tuple(operation_keys[0]) if operation_keys else next_repair_key(repair_context)

    if current_key is None:
        if include_stop:
            return [
                RepairMove(
                    operation_id="STOP",
                    job_id=-1,
                    original_machine=-1,
                    target_machine=-1,
                    insertion_start=0,
                    insertion_end=0,
                    action_type=STOP,
                    estimated_completion=0,
                    estimated_start_shift=0,
                    estimated_machine_change=0,
                    estimated_downstream_delay=0,
                    feasibility_reason="repair_complete",
                    debug_info={},
                )
            ]
        return []

    if current_key in repair_context.frozen_keys or current_key in repair_context.locked_keys:
        record_generation_failure(repair_context, "frozen_operation")
        repair_context.warnings.append(f"frozen operation unexpectedly requested: {current_key}")
        return []

    old_ops = original_op_map(repair_context.original_schedule)
    old_op = old_ops[current_key]
    job_id = old_op["job_id"]
    op_id = old_op["op_id"]
    prev_end = get_prev_end(repair_context, job_id, op_id)
    if prev_end is None:
        record_generation_failure(repair_context, "precedence_violation")
        return []

    is_direct_affected = current_key in repair_context.direct_affected_keys
    original_release = max(prev_end, old_op["start_time"])
    alternative_release = max(prev_end, repair_context.event["start_time"]) if is_direct_affected else original_release
    options = repair_context.instance["jobs"][job_id - 1][op_id - 1]
    if not options:
        record_generation_failure(repair_context, "no_capable_machine")
        return []

    for machine_id, proc_time in options:
        if machine_id == old_op["machine_id"]:
            candidates.append(
                build_move(
                    repair_context,
                    old_op,
                    machine_id,
                    proc_time,
                    original_release,
                    KEEP_RIGHT_SHIFT,
                )
            )
            if (
                enable_local_reinsert_expansion
                and local_reinsert_expansion_mode == "topk_feasible_insertion_slots"
            ):
                candidates.extend(
                    enumerate_local_reinsert_moves(
                        context=repair_context,
                        old_op=old_op,
                        target_machine=machine_id,
                        proc_time=proc_time,
                        release_time=alternative_release,
                        top_k_per_operation=local_reinsert_top_k_per_operation,
                        candidate_cap_per_operator=local_reinsert_candidate_cap_per_operator,
                    )
                )
            else:
                candidates.append(
                    build_move(
                        repair_context,
                        old_op,
                        machine_id,
                        proc_time,
                        alternative_release,
                        LOCAL_REINSERT,
                    )
                )
        else:
            candidates.append(
                build_move(
                    repair_context,
                    old_op,
                    machine_id,
                    proc_time,
                    alternative_release,
                    ALT_MACHINE_INSERT,
                )
            )

    dedup = {}
    for candidate in candidates:
        key = expanded_dedup_key(candidate) if enable_local_reinsert_expansion else legacy_dedup_key(candidate)
        dedup[key] = candidate
    candidates = list(dedup.values())
    if not candidates:
        record_generation_failure(repair_context, "no_feasible_window")
        return []
    if rng_seed is not None:
        random.Random(rng_seed).shuffle(candidates)
    candidates.sort(key=move_sort_key)
    if enable_local_reinsert_expansion:
        candidates = apply_expanded_candidate_caps(
            candidates,
            candidate_cap_per_step=local_reinsert_candidate_cap_per_step,
            candidate_cap_per_operator=local_reinsert_candidate_cap_per_operator,
        )
    return candidates[:top_k]


def legacy_dedup_key(candidate: RepairMove) -> Tuple:
    return (
        candidate.operation_id,
        candidate.target_machine,
        candidate.insertion_start,
        candidate.insertion_end,
        candidate.action_type,
    )


def expanded_dedup_key(candidate: RepairMove) -> Tuple:
    debug = candidate.debug_info or {}
    return (
        candidate.action_type,
        candidate.operation_id,
        candidate.target_machine,
        debug.get("insert_position", ""),
        debug.get("predecessor_operation_id", ""),
        debug.get("successor_operation_id", ""),
        candidate.insertion_start,
        candidate.insertion_end,
    )


def apply_expanded_candidate_caps(
    candidates: List[RepairMove],
    candidate_cap_per_step: int,
    candidate_cap_per_operator: int,
) -> List[RepairMove]:
    per_operator_counts: Dict[str, int] = {}
    kept: List[RepairMove] = []
    for candidate in sorted(candidates, key=move_sort_key):
        operator_count = per_operator_counts.get(candidate.action_type, 0)
        if operator_count >= int(candidate_cap_per_operator):
            continue
        kept.append(candidate)
        per_operator_counts[candidate.action_type] = operator_count + 1
        if len(kept) >= int(candidate_cap_per_step):
            break
    return kept


def apply_repair_move(context: RepairContext, move: RepairMove) -> Tuple[RepairContext, Optional[str]]:
    new_context = copy_repair_context(context)
    if move.action_type == STOP:
        return new_context, None
    proposed_op_id = int((move.debug_info or {}).get("op_id", 0) or 0)
    if proposed_op_id <= 0 and isinstance(move.operation_id, str) and "-O" in move.operation_id:
        try:
            proposed_op_id = int(move.operation_id.rsplit("-O", 1)[1])
        except ValueError:
            proposed_op_id = 0
    proposed_key = (int(move.job_id), proposed_op_id)
    if proposed_key in new_context.locked_keys:
        return new_context, "locked operation cannot be repaired"

    # C45-RP1 may submit a legal ready operation that is not the queue head.
    # The default path retains queue-head semantics.
    current_key = proposed_key if proposed_key in set(new_context.remaining_keys) else next_repair_key(new_context)
    if current_key is None:
        current_key = next_completion_key(new_context)
    if current_key is None:
        return new_context, "no remaining operation"
    if current_key in new_context.locked_keys:
        return new_context, "locked operation cannot be repaired"

    old_ops = original_op_map(new_context.original_schedule)
    old_op = old_ops[current_key]
    op_id = old_op["op_id"]
    proc_time = int(move.insertion_end - move.insertion_start)
    if proc_time <= 0:
        return new_context, "non-positive processing time"

    new_op = {
        "job_id": old_op["job_id"],
        "op_id": op_id,
        "machine_id": move.target_machine,
        "proc_time": proc_time,
        "start_time": move.insertion_start,
        "end_time": move.insertion_end,
    }
    new_context.repaired_map[current_key] = new_op
    new_context.completed_keys.add(current_key)
    # A completed decision must never remain in the pending decision queue.
    new_context.remaining_keys = [
        key for key in new_context.remaining_keys
        if key != current_key and key not in new_context.completed_keys
    ]
    new_context.machine_schedules.setdefault(move.target_machine, []).append(
        (move.insertion_start, move.insertion_end, current_key)
    )
    new_context.machine_schedules[move.target_machine].sort()
    expand_dynamic_scope_after_move(new_context, current_key)
    return new_context, None


def context_schedule(context: RepairContext) -> List[Dict]:
    schedule = list(context.repaired_map.values())
    schedule.sort(key=lambda op: (op["start_time"], op["job_id"], op["op_id"]))
    return schedule


def expand_dynamic_scope_after_move(context: RepairContext, moved_key: Tuple[int, int]) -> List[Tuple[int, int]]:
    """Optionally add newly exposed, unfrozen conflict keys to the cumulative scope."""
    if not context.dynamic_scope_enabled:
        return []
    moved = context.repaired_map.get(tuple(moved_key))
    if moved is None:
        return []
    additions: Set[Tuple[int, int]] = set()
    for op in context.original_schedule:
        key = op_key(op)
        if key in context.locked_keys or key in context.completed_keys or key in context.scope_keys:
            continue
        machine_conflict = (
            int(op["machine_id"]) == int(moved["machine_id"])
            and overlaps(int(op["start_time"]), int(op["end_time"]), int(moved["start_time"]), int(moved["end_time"]))
        )
        pred_conflict = (
            int(op["job_id"]) == int(moved["job_id"])
            and int(op["op_id"]) == int(moved["op_id"]) + 1
            and int(moved["end_time"]) > int(op["start_time"])
        )
        if machine_conflict or pred_conflict:
            additions.add(key)
    if additions:
        context.scope_keys.update(additions)
        existing = set(context.remaining_keys)
        context.remaining_keys.extend(
            key for key in sorted(additions)
            if key not in existing and key not in context.completed_keys and key not in context.locked_keys
        )
        context.scope_expansion_log.append({
            "trigger_key": list(moved_key),
            "added_keys": [list(key) for key in sorted(additions)],
            "reasons": "machine_or_precedence_conflict",
        })
    return sorted(additions)

