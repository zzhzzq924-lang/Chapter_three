"""Reservation-aware MB/PT block repair (opt-in, not used by mature IG).

The builder preserves unconflicted original reservations and moves only the
current repair block through the repository's real precedence/machine rules.
"""
from __future__ import annotations
import copy
from candidate_move_generator import context_schedule, original_op_map, op_key
from greedy_candidate_oracle import schedule_feasibility_errors, evaluate_repair_metrics, objective_value

def build_reservation_block(env):
    c=env.context; original=original_op_map(c.original_schedule); planned=copy.deepcopy(original); planned.update(copy.deepcopy(c.repaired_map)); machine={}
    # Future original operations are reservations, not completed decisions.
    # They remain in the tentative schedule until a real conflict requires a
    # local block move.
    for k,o in planned.items():
        if k in c.completed_keys or k in c.frozen_keys or k not in c.remaining_keys:
            machine.setdefault(int(o['machine_id']),[]).append((int(o['start_time']),int(o['end_time']),k))
    for v in machine.values(): v.sort()
    initial_remaining=[tuple(k) for k in c.remaining_keys if tuple(k) not in c.completed_keys and tuple(k) not in c.locked_keys]
    # A moved operation cannot leave its own downstream reservations at their
    # old times.  The repair block therefore closes over same-job successors;
    # this is still a local block, not a whole-schedule rescheduling call.
    forced=set(initial_remaining)
    for key in list(initial_remaining):
        for k in original:
            if k[0] == key[0] and k[1] >= key[1]:
                forced.add(k)
    remaining=sorted(forced)
    moved=[]; preserved=[]
    for key in sorted(remaining):
        old=original.get(key)
        if old is None: continue
        prev=planned.get((key[0],key[1]-1)); pred_end=int(prev['end_time']) if prev else 0
        # Preserve the original reservation whenever it is physically free.
        start=int(old['start_time']); end=start+int(old['proc_time']); mach=int(old['machine_id'])
        conflict=False
        if pred_end>start: conflict=True
        if any(a<end and start<b for a,b,_ in machine.get(mach,[])): conflict=True
        mb=env.disturbance_event.get('mb_event') if isinstance(env.disturbance_event.get('mb_event'),dict) else None
        if mb and mach==int(mb['machine_id']) and start<int(mb['end_time']) and int(mb['start_time'])<end: conflict=True
        if conflict or key not in initial_remaining:
            options=env.instance['jobs'][key[0]-1][key[1]-1]; choices=[]
            # Use the block-local reservation table, rather than the mutable
            # environment schedule, so future reservations are respected.
            def earliest(intervals, release, duration):
                t=int(release)
                for a,b,_ in sorted(intervals):
                    if t+duration <= a: break
                    if t < b and t+duration > a: t=int(b)
                return t
            for mi,p in options:
                mi=int(mi); p=int(p); t=earliest(machine.get(mi,[]),max(pred_end,start),p)
                if mb and mi==int(mb['machine_id']):
                    fs,fe=int(mb['start_time']),int(mb['end_time'])
                    if t < fe and t+p > fs: t=fe
                choices.append((t,mi,p))
            if not choices: return {'ok':False,'reason':'no_legal_block_slot','schedule':context_schedule(c)}
            t,mi,p=min(choices,key=lambda x:(x[0],x[1]));start,end,mach=t,t+p,mi;moved.append(list(key))
        else: preserved.append(list(key))
        op={'job_id':key[0],'op_id':key[1],'machine_id':mach,'proc_time':end-start,'start_time':start,'end_time':end};planned[key]=op;machine.setdefault(mach,[]).append((start,end,key));machine[mach].sort()
    schedule=sorted(planned.values(),key=lambda x:(x['start_time'],x['job_id'],x['op_id']))
    errors=schedule_feasibility_errors(schedule,c.event,c.instance)
    return {'ok':not errors,'schedule':schedule,'moved_keys':moved,'preserved_keys':preserved,'errors':errors,'J':objective_value(evaluate_repair_metrics(c.original_schedule,schedule),env.objective_weights)}

def commit_reservation_block(env, block):
    if not block.get('ok'): return False,'invalid_block'
    c=env.context; c.repaired_map={(int(x['job_id']),int(x['op_id'])):copy.deepcopy(x) for x in block['schedule']}; c.completed_keys=set(c.repaired_map)-set(c.locked_keys); c.remaining_keys=[k for k in c.remaining_keys if k in c.locked_keys]; c.machine_schedules={}
    for k,o in c.repaired_map.items(): c.machine_schedules.setdefault(int(o['machine_id']),[]).append((int(o['start_time']),int(o['end_time']),k))
    for v in c.machine_schedules.values():v.sort()
    env.step_count+=1; env.done=True; env.stop_reason='reservation_aware_block_repair'; env._refresh_candidates(); env._build_twin_state(); return True,'committed'

