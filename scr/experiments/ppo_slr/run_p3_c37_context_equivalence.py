"""Compare old deep-log-copy and C37 append-only-log copy on one fixed action trace."""
import copy, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import candidate_move_generator as cmg
from run_p3_c35_operator_candidate_reward_joint_fix import load_scenarios, DEV_MANIFEST, make_env

def deep_copy(context):
    return cmg.RepairContext(instance=context.instance,original_schedule=context.original_schedule,event=context.event,repaired_map=copy.deepcopy(context.repaired_map),machine_schedules=copy.deepcopy(context.machine_schedules),frozen_keys=set(context.frozen_keys),direct_affected_keys=set(context.direct_affected_keys),remaining_keys=list(context.remaining_keys),all_repair_keys=list(context.all_repair_keys),completed_keys=set(context.completed_keys),warnings=list(context.warnings),generation_failure_reasons=dict(context.generation_failure_reasons),locked_keys=set(context.locked_keys),scope_keys=set(context.scope_keys),dynamic_scope_enabled=bool(context.dynamic_scope_enabled),scope_expansion_log=copy.deepcopy(context.scope_expansion_log),disturbance_view=copy.deepcopy(context.disturbance_view))

def run(actions):
    e=make_env(load_scenarios(DEV_MANIFEST)[0],max_steps=80); rows=[]
    for a in actions:
        if e.done: break
        _,r,d,info=e.step(a); rows.append({'remaining':sorted(map(list,e.context.remaining_keys)),'completed':sorted(map(list,e.context.completed_keys)),'locked':sorted(map(list,e.context.locked_keys)),'schedule':sorted((list(k),v.get('machine_id'),v.get('start_time'),v.get('end_time')) for k,v in e.context.repaired_map.items()),'actions':list(e.action_mask),'reward':r,'done':d,'scope_log':copy.deepcopy(e.scope_expansion_log)})
    f=e.final_result(); return {'rows':rows,'J':f.get('final_J',f.get('J')),'feasible':f.get('feasible'),'truncated':f.get('truncated')}

def main():
    actions=[2,1,2,1]; cmg.copy_repair_context=deep_copy; old=run(actions); from candidate_move_generator import copy_repair_context as optimized; cmg.copy_repair_context=optimized; new=run(actions)
    equal=(old==new); out=ROOT/'results/p3_c37_context_copy_and_reward_safety'; (out/'context_equivalence.json').write_text(json.dumps({'actions':actions,'equal':equal,'old':old,'new':new,'formal_test_accessed':False},ensure_ascii=False,indent=2,default=str),encoding='utf-8'); print(json.dumps({'equal':equal,'old_J':old['J'],'new_J':new['J'],'old_feasible':old['feasible'],'new_feasible':new['feasible']}))
    if not equal: raise AssertionError('context semantics changed')
if __name__=='__main__': main()

