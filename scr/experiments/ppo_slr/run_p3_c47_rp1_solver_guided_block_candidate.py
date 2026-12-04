"""C47-RP1: solver-guided local block candidates.

The C46 CP-SAT model is used as a candidate generator only.  It receives the
complete IG schedule as a witness, fixes the causal block complement to that
witness, and optimizes only a conflict-graph neighbourhood.  No development
solution is read as an online action and no PPO/Risk Gate is involved.
"""
from __future__ import annotations
import copy, json, sys, time, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'
sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from gr_c46_global_repair_reference import solve_full_schedule
from greedy_candidate_oracle import schedule_feasibility_errors
from p3_c45_joint_plan_executor import state_fingerprint

TRAIN=pipe.TRAIN_MANIFEST
OUT=ROOT/'results/p3_c47_rp1_solver_guided_candidates'; OUT.mkdir(parents=True,exist_ok=True)
MAX_STEPS=100

def _key(x): return (int(x['job_id']),int(x['op_id']))
def _map(s): return {_key(x):x for x in s}

def execute_solver_plan_then_ig(env, specs, placements, max_steps=100):
    """Execute exact plan actions through env.step with reservation-aware support."""
    env.enable_solver_plan({'placements': placements, 'active_specs': specs})
    actions=[]
    for spec in specs:
        # A placement that is already completed by the reservation-aware
        # support phase is not an active decision.  Record it explicitly and
        # never try to substitute a queue-head/nearest action.
        try:
            op_text = str(spec['operation_id'])
            sj, so = op_text.split('-O', 1)
            spec_key = (int(str(sj).lstrip('J')), int(so))
        except Exception:
            spec_key = None
        if spec_key is not None and spec_key in set(env.context.completed_keys):
            actions.append({'support_preapplied': True, 'requested': spec,
                            'key': list(spec_key), 'step': int(env.step_count)})
            continue
        moves=env.get_candidate_actions(); flat=None
        for i,m in enumerate(moves):
            if str(m.operation_id)==spec['operation_id'] and str(m.action_type)==spec['action_type'] and int(m.target_machine)==int(spec['target_machine']):
                if int(m.insertion_start)==int(spec['insertion_start']) and int(m.insertion_end)==int(spec['insertion_end']):
                    flat=i; break
        if flat is None or not env.get_action_mask()[int(flat)]:
            return {'explicit_valid':False,'truncated':False,'error':'exact_semantic_move_unavailable','actions':actions,'solver_plan_placements':list(env.solver_plan_placement_log)}
        m=moves[flat]; _,_,done,info=env.step(int(flat)); actions.append({'flat':int(flat),'requested':spec,'executed':{'operation_id':m.operation_id,'action_type':m.action_type,'target_machine':int(m.target_machine),'insertion_start':int(m.insertion_start),'insertion_end':int(m.insertion_end)},'step':int(env.step_count-1),'done':bool(done)})
        if done and spec is not specs[-1]: return {'explicit_valid':False,'truncated':bool(env.truncated),'error':'plan_terminated_early','actions':actions}
    while not env.done and env.step_count<max_steps:
        o=build_greedy_residual_observation_from_env(env); env.step(int(o.greedy_flat_action_index))
    f=env.final_result(); remaining=sum(k not in env.context.completed_keys for k in env.context.remaining_keys)
    feasible=bool(f.get('final_feasible_by_constraints',f.get('feasible')))
    explicit=bool(env.done and not f.get('truncated') and remaining==0 and feasible)
    return {'explicit_valid':explicit,'feasible':bool(f.get('final_feasible_by_constraints',f.get('feasible'))),'truncated':bool(f.get('truncated')),'repair_complete':bool(f.get('repair_complete')),'remaining':remaining,'J':f.get('final_J',f.get('J')),'steps':env.step_count,'actions':actions,'solver_plan_placements':list(env.solver_plan_placement_log),'finalization_mode':f.get('finalization_mode'),'final_schedule':f.get('final_schedule'),'metrics':{k:f.get(k) for k in ('makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count')},'feasibility_errors':f.get('feasibility_errors'),'guard':f.get('guard_diagnostics')}

def run_ig(sc):
    env=pipe.make_env(sc,max_steps=MAX_STEPS); actions=[]; t=time.perf_counter()
    while not env.done and env.step_count<MAX_STEPS:
        obs=build_greedy_residual_observation_from_env(env); flat=int(obs.greedy_flat_action_index)
        move=env.get_candidate_actions()[flat]
        actions.append({'step':env.step_count,'operation_id':list(move.operation_id),'action_type':move.action_type,'target_machine':int(move.target_machine)})
        env.step(flat)
    f=env.final_result(); sched=f.get('final_schedule')
    return env, {'J':f.get('final_J',f.get('J')),'schedule':sched,'feasible':bool(f.get('final_feasible_by_constraints',f.get('feasible'))),'truncated':bool(f.get('truncated')),'steps':env.step_count,'actions':actions,'metrics':{k:f.get(k) for k in ('makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count')},'runtime_seconds':time.perf_counter()-t}

def conflict_block(env, ig_schedule, expansion=0):
    original=_map(env.original_schedule); ig=_map(ig_schedule); c=env.context
    frozen=set(c.frozen_keys)|set(c.locked_keys); allowed=set(tuple(k) for k in c.all_repair_keys)-frozen
    changed_all={k for k in original if k in ig and (int(ig[k]['machine_id']),int(ig[k]['start_time']),int(ig[k]['end_time'])) != (int(original[k]['machine_id']),int(original[k]['start_time']),int(original[k]['end_time']))}
    changed=changed_all & allowed
    seeds=set(changed) | (set(tuple(k) for k in c.direct_affected_keys)&allowed)
    # PT source and frozen MB operations can be outside the adjustable set;
    # project their actual IG displacement to adjustable reservation neighbors.
    for sk in changed_all:
        so=ig.get(sk,original.get(sk));
        if not so: continue
        sm=int(so['machine_id']); ss,se=int(so['start_time']),int(so['end_time'])
        for k,o in original.items():
            if k not in allowed: continue
            if int(o['machine_id'])==sm and int(o['start_time']) < se and ss < int(o['end_time']): seeds.add(k)
            if k[0]==sk[0] and k[1] > sk[1] and k in allowed and k[1] <= sk[1]+1: seeds.add(k)
    block=set(seeds)
    # Causal machine-competition edges visible from the original and IG plans.
    for sk in list(seeds):
        so=ig.get(sk,original.get(sk));
        if not so: continue
        sm=int(so['machine_id']); ss,se=int(so['start_time']),int(so['end_time'])
        for k,o in original.items():
            if k not in allowed or int(o['machine_id'])!=sm: continue
            if int(o['start_time']) < se and ss < int(o['end_time']): block.add(k)
        for k in original:
            if k[0]==sk[0] and abs(k[1]-sk[1])<=1 and k in allowed: block.add(k)
    # One/two graph expansions are deterministic and capped; outside stays IG.
    for _ in range(int(expansion)):
        prior=list(block)
        for sk in prior:
            so=ig.get(sk,original.get(sk));
            if not so: continue
            sm=int(so['machine_id']); ss,se=int(so['start_time']),int(so['end_time'])
            for k,o in original.items():
                if k not in allowed: continue
                if k[0]==sk[0] and abs(k[1]-sk[1])<=1: block.add(k)
                if int(o['machine_id'])==sm and int(o['start_time']) < se and ss < int(o['end_time']): block.add(k)
    return sorted(block)

def candidate_for(sc, expansion=0, time_limit=8.0, execute=True):
    # Keep an untouched initial context for causal-block extraction; the IG
    # rollout is deliberately executed on a separate environment.
    base_env=pipe.make_env(sc,max_steps=MAX_STEPS)
    ig_env,ig=run_ig(sc)
    if not ig['feasible'] or ig['truncated'] or not ig['schedule']:
        return {'scenario_id':sc.scenario_id,'status':'IG_NOT_COMPARABLE','ig':ig}
    block=conflict_block(base_env,ig['schedule'],expansion)
    if not block: return {'scenario_id':sc.scenario_id,'status':'NO_CAUSAL_BLOCK','ig':ig,'free_keys':[]}
    bound=int(round(float(ig['J'])*1000.0))
    t=time.perf_counter()
    sol=solve_full_schedule(base_env,time_limit=time_limit,fixed_schedule=ig['schedule'],hint_schedule=ig['schedule'],free_keys=block,objective_upper_bound=bound,optimize=True)
    elapsed=time.perf_counter()-t
    solver_positive=bool(sol.get('feasible') and sol.get('J') is not None and float(sol['J']) < float(ig['J'])-1e-9 and sol.get('schedule') != ig['schedule'])
    actual={'explicit_valid':False,'error':'solver_not_positive'}
    if solver_positive:
        original=_map(base_env.original_schedule); smap=_map(sol['schedule'])
        ready=set(tuple(k) for k in base_env.context.remaining_keys if tuple(k) in block)
        # Only actions available in the actual initial context are submitted;
        # later causal additions are intentionally left to normal IG rollout.
        specs=[]
        remaining_order=[tuple(k) for k in base_env.context.remaining_keys]
        for key in [k for k in remaining_order if k in ready]:
            op=smap.get(key); old=original.get(key)
            if not op or not old: continue
            typ='ALT_MACHINE_INSERT' if int(op['machine_id'])!=int(old['machine_id']) else ('KEEP_RIGHT_SHIFT' if int(op['start_time'])>=int(old['start_time']) else 'LOCAL_REINSERT')
            specs.append({'operation_id':f'J{key[0]}-O{key[1]}','action_type':typ,'target_machine':int(op['machine_id']),'insertion_start':int(op['start_time']),'insertion_end':int(op['end_time'])})
        if execute:
            actual_env=pipe.make_env(sc,max_steps=MAX_STEPS)
            actual=execute_solver_plan_then_ig(actual_env,specs,sol.get('schedule',[]),max_steps=MAX_STEPS) if specs else {'explicit_valid':False,'error':'no_initial_plan_actions'}
        else:
            actual={'explicit_valid':None,'deferred_execution':True,'specs':specs}
        if actual.get('J') is not None:
            actual['strictly_better_than_ig']=float(actual['J']) < float(ig['J'])-1e-9
    positive=bool(actual.get('explicit_valid') and actual.get('strictly_better_than_ig'))
    return {'scenario_id':sc.scenario_id,'status':'POSITIVE' if positive else ('INTERFACE_BLOCKED' if solver_positive else 'NO_STRICT_IMPROVEMENT'),'ig':ig,'free_keys':[list(k) for k in block],'expansion':expansion,'solver':sol,'solver_positive':solver_positive,'actual_execution':actual,'positive':positive,'elapsed_seconds':elapsed,'base_instance':sc.metadata.get('row',{}).get('base_instance')}

def load_train():
    return pipe.load_scenarios(TRAIN)

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--family-limit',type=int,default=24); args=ap.parse_args()
    scenarios=[s for s in load_train() if str(s.scenario_id).lower().startswith(tuple(f'mk{i:02d}' for i in range(1,7))) and str(s.metadata.get('row',{}).get('event_type','')).upper()=='MB+PT']
    # One scenario per parent family in the first pass; no developer/test data.
    fam=lambda s:str(s.metadata.get('row',{}).get('parent_composite_id') or s.scenario_id)
    picked=[]; seen=set()
    for s in scenarios:
        if fam(s) not in seen: picked.append(s); seen.add(fam(s))
        if len(picked)>=int(args.family_limit): break
    rows=[]
    for i,s in enumerate(picked):
        best=None
        for exp in (0,1,2):
            r=candidate_for(s,expansion=exp,time_limit=8.0); best=r
            if r.get('positive'): break
        rows.append(best)
        with (OUT/'candidates.jsonl').open('a',encoding='utf8') as fh: fh.write(json.dumps(best,ensure_ascii=False,default=str)+'\n'); fh.flush()
        (OUT/'heartbeat.json').write_text(json.dumps({'families_seen':i+1,'positive':sum(bool(x.get('positive')) for x in rows)}),encoding='utf8')
    summary={'train_only':True,'formal_test_accessed':False,'scenario_count':len(rows),'positive_count':sum(bool(x.get('positive')) for x in rows),'status_counts':{},'rows':[]}
    for r in rows:
        summary['status_counts'][r.get('status')]=summary['status_counts'].get(r.get('status'),0)+1
        summary['rows'].append({'scenario_id':r['scenario_id'],'base_instance':r.get('base_instance'),'status':r.get('status'),'positive':r.get('positive',False),'J_IG':r.get('ig',{}).get('J'),'J_candidate':r.get('solver',{}).get('J'),'free_count':len(r.get('free_keys',[])),'solver_status':r.get('solver',{}).get('status'),'solver_elapsed':r.get('solver',{}).get('elapsed_seconds')})
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__': main()

