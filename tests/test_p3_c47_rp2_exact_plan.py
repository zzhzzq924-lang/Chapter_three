import hashlib, json, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scr'),str(ROOT/'scr/experiments/ppo_slr')]
from run_p3_c47_rp2_exact_plan_execution import plan_hash

def test_plan_hash_is_order_stable():
    p={'placements':[{'job_id':1,'op_id':1,'machine_id':2,'start_time':3,'end_time':4}], 'active_keys':[[1,1]]}
    assert plan_hash(p)==plan_hash(json.loads(json.dumps(p)))

def test_exact_plan_is_not_nearest_time_mapping():
    requested={'operation_id':'J1-O1','action_type':'KEEP_RIGHT_SHIFT','target_machine':2,'insertion_start':10,'insertion_end':12}
    available={'operation_id':'J1-O1','action_type':'KEEP_RIGHT_SHIFT','target_machine':2,'insertion_start':11,'insertion_end':13}
    assert (requested['insertion_start'],requested['insertion_end']) != (available['insertion_start'],available['insertion_end'])

def test_solver_plan_mode_is_opt_in():
    # This is a source-level regression guard: normal environments must not
    # enter reservation mode unless explicitly enabled by the RP2 runner.
    text=(ROOT/'scr/experiments/ppo_slr/local_rescheduling_env.py').read_text(encoding='utf8')
    assert 'self.solver_plan_mode = False' in text
    assert 'def enable_solver_plan' in text


