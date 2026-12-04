from __future__ import annotations
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'scr'),str(ROOT/'scr/experiments/ppo_slr')]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from gr_c46_global_repair_reference import solve_full_schedule
from run_p3_c42_mbpt_supervised_training import DEV_IDS
OUT=ROOT/'results/p3_c46_full_schedule_headroom'; OUT.mkdir(parents=True,exist_ok=True); MAX=100

def run_ig(sc):
    e=pipe.make_env(sc,max_steps=MAX); t=time.perf_counter(); acts=[]
    while not e.done and e.step_count<MAX:
        o=build_greedy_residual_observation_from_env(e); f=int(o.greedy_flat_action_index); m=e.get_candidate_actions()[f]
        acts.append({'step':e.step_count,'operation_id':str(m.operation_id),'action_type':str(m.action_type),'target_machine':int(m.target_machine)}); e.step(f)
    f=e.final_result()
    return {'scenario_id':sc.scenario_id,'J':f.get('final_J',f.get('J')),'final_schedule':f.get('final_schedule'),'original_schedule':e.original_schedule,'event':e.disturbance_event,'context_keys':{'all_repair_keys':[list(x) for x in e.context.all_repair_keys],'remaining_keys':[list(x) for x in e.context.remaining_keys],'frozen_keys':[list(x) for x in e.context.frozen_keys],'locked_keys':[list(x) for x in e.context.locked_keys],'completed_keys':[list(x) for x in e.context.completed_keys]},'metrics':{k:f.get(k) for k in ('makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count','final_J')},'feasible':bool(f.get('final_feasible_by_constraints',f.get('feasible'))),'truncated':bool(f.get('truncated')),'steps':e.step_count,'actions':acts,'runtime_seconds':time.perf_counter()-t}

def main():
    scs=pipe.load_scenarios(pipe.DEV_MANIFEST); chosen=[s for sid in DEV_IDS for s in scs if s.scenario_id==sid]; rows=[]
    (OUT/'records.jsonl').write_text('',encoding='utf8')
    for sc in chosen:
        ig=run_ig(sc); env=pipe.make_env(sc,max_steps=MAX); t=time.perf_counter()
        witness=solve_full_schedule(env,time_limit=10,witness=ig['final_schedule'],optimize=False)
        sol=solve_full_schedule(env,time_limit=30,optimize=True) if witness.get('status') in ('FEASIBLE','OPTIMAL') else {'status':'SKIPPED_WITNESS_INFEASIBLE'}
        sol['scenario_id']=sc.scenario_id; sol['runtime_total_seconds']=time.perf_counter()-t
        row={'scenario_id':sc.scenario_id,'coupling_label':sc.metadata.get('row',{}).get('coupling_label'),'ig':ig,'fixed_ig_witness':witness,'solver':sol}; rows.append(row)
        with (OUT/'records.jsonl').open('a',encoding='utf8') as fh: fh.write(json.dumps(row,ensure_ascii=False,default=str)+'\n')
        (OUT/'heartbeat.json').write_text(json.dumps({'scenario_id':sc.scenario_id,'count':len(rows)}),encoding='utf8')
    summ={'count':len(rows),'formal_test_accessed':False,'rows':[{'scenario_id':r['scenario_id'],'coupling_label':r['coupling_label'],'ig_J':r['ig']['J'],'ig_witness_status':r['fixed_ig_witness'].get('status'),'ig_witness_feasible':r['fixed_ig_witness'].get('feasible'),'ig_witness_J':r['fixed_ig_witness'].get('J'),'solver_status':r['solver'].get('status'),'solver_J':r['solver'].get('J'),'solver_feasible':r['solver'].get('feasible'),'solver_bound':r['solver'].get('best_bound'),'solver_elapsed':r['solver'].get('elapsed_seconds')} for r in rows]}
    (OUT/'summary.json').write_text(json.dumps(summ,ensure_ascii=False,indent=2),encoding='utf8'); print(json.dumps(summ,ensure_ascii=False))

if __name__=='__main__': main()

