"""Rerun only the six fixed C41 G1 scenarios after semantic gate optimization."""
import json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from run_p3_c41_minimal_gate_100 import load_v2
from run_p3_c41_relative_gate_evaluation import run_one

OUT=ROOT/'results/p3_c41_effective_learning'; OUT.mkdir(parents=True,exist_ok=True)
RESULT=OUT/'minimal_gate_100_optimized.jsonl'
IDS=[
 'mk07_td467_m2_d2_rho1.25_s20261149_MB_PT',
 'mk08_td47_m1_d2_rho1.25_s20261153_MB_PT',
 'mk07_td21_m1_d2_rho1.25_s20269510',
 'mk07_td467_m2_d2_rho1.25_s20261149_MB_only',
 'mk07_td467_m2_d2_rho1.25_s20261149_PT_only',
 'mk08_td47_m1_d2_rho1.25_s20261153_PT_only',
]

def main():
    actor, ah=load_v2()
    scenarios=pipe.load_scenarios(pipe.DEV_MANIFEST)
    chosen=[s for sid in IDS for s in scenarios if s.scenario_id==sid]
    if len(chosen)!=6: raise RuntimeError(f'expected six fixed scenarios, got {len(chosen)}')
    existing={}
    if RESULT.exists():
        for line in RESULT.read_text(encoding='utf-8').splitlines():
            try:
                row=json.loads(line); existing[row['scenario_id']]=row
            except Exception: pass
    for i,sc in enumerate(chosen,1):
        if sc.scenario_id in existing: continue
        t=time.perf_counter()
        row=run_one(sc,'gated',actor,ah,100,1e-6,'G1',None)
        row['optimization_version']='semantic_state_equivalence_v1'
        row['scenario_index']=i; row['scenario_count']=6
        row['optimization_wall_seconds']=time.perf_counter()-t
        with RESULT.open('a',encoding='utf-8') as f:
            f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
        print(json.dumps({'scenario':sc.scenario_id,'index':i,'runtime':row['runtime_seconds'],'shortcuts':sum(1 for a in row.get('actions',[]) if a.get('reason')=='reject_equivalent_next_state')},ensure_ascii=False),flush=True)
    print(json.dumps({'records':sum(1 for _ in RESULT.open(encoding='utf-8')),'actor_hash':ah,'max_steps':100,'gate_mode':'G1','formal_test_accessed':False},ensure_ascii=False))
if __name__=='__main__': main()

