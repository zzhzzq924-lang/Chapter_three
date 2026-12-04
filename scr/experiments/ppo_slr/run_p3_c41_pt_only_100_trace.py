"""Trace the four MK08 PT-only IG episodes at steps 75-100."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
OUT=ROOT/'results/p3_c41_effective_learning'; OUT.mkdir(parents=True,exist_ok=True)
rows=[]
for sc in pipe.load_scenarios(pipe.DEV_MANIFEST):
    if sc.metadata.get('scenario_mode',sc.metadata.get('row',{}).get('scenario_mode'))!='PT-only' or not sc.scenario_id.startswith('mk08_'): continue
    e=pipe.make_env(sc,max_steps=100); trace=[]
    while not e.done and e.step_count<100:
        before=len(e.context.remaining_keys) if e.context is not None else None
        o=build_greedy_residual_observation_from_env(e); idx=int(o.greedy_flat_action_index); move=e.get_candidate_actions()[idx]
        before_keys=list(e.context.remaining_keys) if e.context is not None else []
        e.step(idx)
        after=len(e.context.remaining_keys) if e.context is not None else None
        trace.append({'step':e.step_count-1,'action_type':move.action_type,'operation_id':move.operation_id,'target_machine':move.target_machine,'insertion_start':move.insertion_start,'insertion_end':move.insertion_end,'remaining_before':before,'remaining_after':after,'remaining_delta':None if before is None or after is None else after-before,'remaining_keys_after':list(e.context.remaining_keys) if e.context is not None else []})
    f=e.final_result(); rows.append({'scenario_id':sc.scenario_id,'model':'IG','max_steps':100,'steps':e.step_count,'stop_reason':f.get('stop_reason'),'truncated':bool(f.get('truncated')),'repair_complete':bool(f.get('repair_complete')),'remaining_decision_ops':f.get('remaining_ops'),'remaining_completion_ops':f.get('remaining_completion_ops'),'finalization_mode':f.get('finalization_mode'),'truncated_but_repair_complete':bool(f.get('truncated_but_repair_complete')),'final_feasible_by_constraints':bool(f.get('final_feasible_by_constraints')),'J':f.get('final_J',f.get('J')),'makespan_increase':f.get('makespan_increase'),'completion_delay_sum':f.get('completion_delay_sum'),'start_shift_sum':f.get('start_shift_sum'),'machine_change_count':f.get('machine_change_count'),'trace_75_100':[x for x in trace if x['step']>=75],'trace':trace})
(OUT/'pt_only_ig_100_trace.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'formal_test_accessed':False,'scenario_count':len(rows),'rows':rows},ensure_ascii=False))

