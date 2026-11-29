import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scr'),str(ROOT/'scr/experiments/ppo_slr')]
import run_p3_c48_rp1_leak_free_masked_ppo as m

def test_proposal_observation_has_no_execution_fields():
    class S:
        scenario_id='mk01_demo'
        metadata={'row':{'coupling_label':'composite-coupled'},'disturbance_event':{'type':'composite_mb_pt','mb_event':{'machine_id':1},'pt_event':{'machine_id':2,'rho':1.25}}}
    p={'ig':{'J':1.0,'schedule':[]},'solver':{'J':0.5,'feasible':True,'schedule':[]},'solver_positive':True,'free_keys':[],'actual_execution':{'specs':[1],'J':9999,'positive':True}}
    o=m.proposal_observation(p,S())
    assert 'J' not in o and 'label' not in o and 'actual_execution' not in o

def test_masked_plan_probability_zero_without_proposal():
    class S:
        scenario_id='mk01_demo'; metadata={'row':{},'disturbance_event':{}}
    p={'ig':{'J':0.0,'schedule':[]},'solver':{},'solver_positive':False,'free_keys':[]}
    assert m.proposal_observation(p,S())['plan_mask']==0.0

def test_training_data_has_parent_holdout_and_both_labels():
    rows=m.load_rows(); assert len(rows)>=20
    fams=sorted({r['family_id'] for r in rows}); assert len(fams)>=5
    assert {int(r['label']) for r in rows}=={0,1}


