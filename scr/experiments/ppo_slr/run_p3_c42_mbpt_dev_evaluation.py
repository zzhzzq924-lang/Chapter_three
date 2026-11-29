"""Evaluate frozen P3-C42 actor on the ten fixed MB+PT scenes."""
import json,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from run_p3_c41_minimal_gate_100 import load_v2
from run_p3_c41_relative_gate_evaluation import run_one
from run_p3_c42_mbpt_supervised_training import DEV_IDS,OUT
RESULT=OUT/'mbpt_dev_comparison_100.jsonl'
def main():
    actor,ah=load_v2(); ck=torch.load(OUT/'mbpt_operator_candidate_supervised.pt',map_location='cpu'); actor.load_state_dict(ck['policy_state_dict']); actor.eval()
    ss=pipe.load_scenarios(pipe.DEV_MANIFEST); chosen=[s for sid in DEV_IDS for s in ss if s.scenario_id==sid]
    rows=[]
    for s in chosen:
        for mode,pol in [('IG',None),('V2_original',None),('C42_supervised',actor)]:
            if mode=='IG':
                from run_p3_c41_relative_gate_evaluation import run_one as ro
                row=ro(s,'IG',actor,ah,100,1e-6,'G0',None)
            elif mode=='V2_original':
                row=run_one(s,'actor_only',load_v2()[0],ah,100,1e-6,'G0',None)
            else:
                row=run_one(s,'actor_only',pol,ah,100,1e-6,'G0',None)
                row['model']='C42_supervised'
            row['evaluation_group']='MB+PT_only'; row['formal_test_accessed']=False; rows.append(row)
            with RESULT.open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
    print(json.dumps({'records':len(rows),'actor_hash_source':ck.get('actor_hash_source'),'formal_test_accessed':False},ensure_ascii=False))
if __name__=='__main__': main()

