"""C37 context-copy isolation and semantic-equivalence checks."""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scr'), str(ROOT/'scr/experiments/ppo_slr')]
from candidate_move_generator import RepairContext, copy_repair_context

def _ctx():
    return RepairContext(
        instance={}, original_schedule=[], event={}, repaired_map={},
        machine_schedules={}, frozen_keys=set(), direct_affected_keys=set(),
        remaining_keys=[(1, 1)], all_repair_keys=[(1, 1)], completed_keys=set(),
        scope_expansion_log=[{'trigger_key':[1,1], 'added_keys':[[2,1]], 'reasons':'test'}],
    )

def test_scope_log_container_isolated():
    old = _ctx(); new = copy_repair_context(old)
    assert new.scope_expansion_log is not old.scope_expansion_log
    old_len = len(old.scope_expansion_log)
    new.scope_expansion_log.append({'trigger_key':[3,1], 'added_keys':[], 'reasons':'new'})
    assert len(old.scope_expansion_log) == old_len

def test_copy_semantics_match_deepcopy_for_schedule_state():
    old = _ctx(); new = copy_repair_context(old); baseline = copy.deepcopy(old)
    assert new.remaining_keys == baseline.remaining_keys
    assert new.completed_keys == baseline.completed_keys
    assert new.scope_expansion_log == baseline.scope_expansion_log

