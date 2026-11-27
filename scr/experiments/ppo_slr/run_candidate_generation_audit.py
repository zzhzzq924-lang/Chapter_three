"""Read-only candidate-generation audit for MB-only/PT-only/MB+PT dev scenarios."""
from __future__ import annotations
import copy, csv, hashlib, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from run_p3_c11_v1_preservation import env,scenario
from composite_disturbance import classify_composite_event, is_composite_event
from processing_time_disturbance import classify_processing_time_extension, build_execution_overlay, validate_pt_source_invariants
from candidate_move_generator import KEEP_RIGHT_SHIFT, ALT_MACHINE_INSERT, LOCAL_REINSERT, STOP
from greedy_residual_observation import build_greedy_residual_observation_from_env

DEV=ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json'; OUT=ROOT/'results/candidate_generation_audit'; MAX_REPAIR_STEPS=80
TYPES=(KEEP_RIGHT_SHIFT,ALT_MACHINE_INSERT,LOCAL_REINSERT,STOP)
def key(op): return (int(op['job_id']),int(op['op_id']))
def opid(k): return f'J{k[0]}-O{k[1]}'
def sh(x): return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,default=str).encode()).hexdigest()
def classify(r): return r.get('scenario_mode') or r.get('event_type')
def audit_row(r):
    e=env(scenario(r), max_repair_steps=MAX_REPAIR_STEPS); original_hash=sh(e.original_schedule); ev=e.disturbance_event; mode=classify(r); source_key=None; source_invariants=[]; propagation={}; operation_classification_keys={}
    if ev.get('type')=='processing_time_extension':
        source_key=tuple(int(x) for x in ev['source_operation_key']); ptc=classify_processing_time_extension(e.original_schedule,ev); propagation={'direct_keys':[list(key(x)) for x in ptc['affected_operations']],'propagated_keys':[list(key(x)) for x in ptc['propagated_operations']],'frozen_keys':[list(key(x)) for x in ptc['frozen_operations']],'adjustable_keys':[list(key(x)) for x in ptc['adjustable_operations']]}
    elif is_composite_event(ev):
        cc=classify_composite_event(e.original_schedule,ev); propagation={'direct_keys':[list(x) for x in cc['direct_keys']],'interrupted_keys':[list(x) for x in cc['interrupted_keys']],'propagated_keys':[list(x) for x in cc['propagated_keys']],'frozen_keys':[list(x) for x in cc['frozen_keys']],'locked_keys':[list(x) for x in cc['locked_keys']],'adjustable_keys':[list(x) for x in cc['classification_summary'].get('adjustable_count',[]) ] if False else [list(x) for x in cc['adjustable_operations'] and [key(o) for o in cc['adjustable_operations']] ]}
        source_key=tuple(int(x) for x in ev['pt_event']['source_operation_key'])
    if source_key is not None:
        src=next((x for x in e.context.repaired_map.values() if key(x)==source_key),None); pt=ev if ev.get('type')=='processing_time_extension' else ev['pt_event']; source_invariants=[{'field':'machine_id','actual':src.get('machine_id') if src else None,'expected':pt.get('machine_id')},{'field':'start_time','actual':src.get('start_time') if src else None,'expected':pt.get('planned_start_time')},{'field':'proc_time','actual':src.get('proc_time') if src else None,'expected':pt.get('actual_proc_time')},{'field':'end_time','actual':src.get('end_time') if src else None,'expected':pt.get('actual_end_time')}]
    records=[]; executed=Counter(); generated=Counter(); legal=Counter(); missing=[]; step=0
    while not e.done and step<MAX_REPAIR_STEPS:
        actions=e.get_candidate_actions(); mask=e.get_action_mask(); types=[getattr(a,'action_type','') for a in actions]
        for t in types: generated[t]+=1
        for i,a in enumerate(actions):
            if i<len(mask) and int(mask[i]): legal[getattr(a,'action_type','')]+=1
        o=build_greedy_residual_observation_from_env(e); act=int(o.greedy_flat_action_index); selected=actions[act] if 0<=act<len(actions) else None
        if selected is not None and int(mask[act]): executed[selected.action_type]+=1
        current=e.context.remaining_keys[0] if e.context.remaining_keys else None
        if current is not None and not any(key(a)==current for a in e.context.original_schedule): missing.append({'step':step,'remaining_key':list(current),'reason':'not_in_original_schedule'})
        records.append({'step':step,'remaining_key':list(current) if current else None,'scope_size':len(e.context.scope_keys),'locked_keys':[list(x) for x in sorted(e.context.locked_keys)],'generated':Counter(types),'legal':Counter(getattr(a,'action_type','') for i,a in enumerate(actions) if i<len(mask) and int(mask[i])),'selected':getattr(selected,'action_type',None),'selected_index':act,'candidate_count':len(actions),'legal_count':sum(int(x) for x in mask)})
        e.step(act); step+=1
        if source_key is not None:
            src=next((x for x in e.context.repaired_map.values() if key(x)==source_key),None); pt=ev if ev.get('type')=='processing_time_extension' else ev['pt_event']; source_invariants.extend([{'step':step,'field':'machine_id','actual':src.get('machine_id') if src else None,'expected':pt.get('machine_id')},{'step':step,'field':'start_time','actual':src.get('start_time') if src else None,'expected':pt.get('planned_start_time')},{'step':step,'field':'proc_time','actual':src.get('proc_time') if src else None,'expected':pt.get('actual_proc_time')},{'step':step,'field':'end_time','actual':src.get('end_time') if src else None,'expected':pt.get('actual_end_time')}])
    final=e.final_result(); return {'scenario_id':r['scenario_id'],'mode':mode,'event_type':ev.get('type'),'coupling_label':r.get('coupling_label'),'steps':step,'final_feasible':bool(final.get('feasible')),'final_J':final.get('final_J'),'truncated':bool(final.get('truncated',False)),'original_schedule_unchanged':sh(e.original_schedule)==original_hash,'source_key':list(source_key) if source_key else None,'source_invariants':source_invariants,'propagation':propagation,'generated_counts':dict(generated),'legal_counts':dict(legal),'executed_counts':dict(executed),'records':records,'missing_remaining_keys':missing,'env_operation_classification_type':type(e.operation_classification).__name__,'env_operation_classification_keys':sorted(e.operation_classification.keys()) if isinstance(e.operation_classification,dict) else []}
def main():
    rows=json.loads(DEV.read_text(encoding='utf-8'))['scenarios']; OUT.mkdir(parents=True,exist_ok=True); results=[]
    for r in rows: results.append(audit_row(r))
    (OUT/'candidate_generation_audit.json').write_text(json.dumps({'schema':'candidate_generation_audit_v2','max_repair_steps':MAX_REPAIR_STEPS,'formal_test_accessed':False,'scenario_count':len(results),'results':results},ensure_ascii=False,indent=2),encoding='utf-8')
    summary={}
    for mode in sorted(set(x['mode'] for x in results)):
        rs=[x for x in results if x['mode']==mode]; g=Counter(); l=Counter(); ex=Counter();
        for x in rs: g.update(x['generated_counts']); l.update(x['legal_counts']); ex.update(x['executed_counts'])
        summary[mode]={'scenarios':len(rs),'steps':sum(x['steps'] for x in rs),'generated':dict(g),'legal':dict(l),'executed':dict(ex),'feasible_rate':sum(x['final_feasible'] for x in rs)/len(rs),'truncated':sum(x['truncated'] for x in rs),'original_schedule_unchanged':all(x['original_schedule_unchanged'] for x in rs),'pt_invariant_failures':sum(1 for x in rs for z in x['source_invariants'] if z.get('actual')!=z.get('expected')),'missing_remaining_keys':sum(len(x['missing_remaining_keys']) for x in rs)}
    (OUT/'candidate_generation_summary.json').write_text(json.dumps({'schema':'candidate_generation_summary_v2','max_repair_steps':MAX_REPAIR_STEPS,'formal_test_accessed':False,'by_mode':summary},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()

