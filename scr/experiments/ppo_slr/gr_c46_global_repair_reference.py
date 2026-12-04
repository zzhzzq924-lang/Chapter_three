from __future__ import annotations
import copy, time
from ortools.sat.python import cp_model
from greedy_candidate_oracle import evaluate_repair_metrics, objective_value, schedule_feasibility_errors

def solve_full_schedule(env, time_limit=30.0, witness=None, optimize=True,
                        free_keys=None, fixed_schedule=None, hint_schedule=None,
                        objective_upper_bound=None):
    ctx=env.context; inst=env.instance; original=copy.deepcopy(env.original_schedule); om={(int(o['job_id']),int(o['op_id'])):o for o in original}
    model=cp_model.CpModel(); horizon=max(1000,sum(int(o.get('proc_time',0)) for o in original)*3+100); starts={};ends={};lits_by={};ints_by={};opts_by={}
    frozen=set(ctx.frozen_keys)|set(ctx.locked_keys); ev=env.disturbance_event; pte=ev.get('pt_event',{}) if isinstance(ev.get('pt_event'),dict) else {}; pt_source=tuple(pte.get('source_operation_key',[])); actual_pt=pte.get('actual_proc_time')
    free_set=None if free_keys is None else {tuple(map(int,k)) for k in free_keys}
    fixed_map={} if fixed_schedule is None else {(int(x['job_id']),int(x['op_id'])):x for x in fixed_schedule}
    hint_map={} if hint_schedule is None else {(int(x['job_id']),int(x['op_id'])):x for x in hint_schedule}
    for key,op in om.items():
        j,o=key; options=[(int(x[0]),int(x[1])) for x in inst['jobs'][j-1][o-1]]
        if key==pt_source and actual_pt is not None: options=[(int(op['machine_id']),int(actual_pt))]
        s=model.NewIntVar(0,horizon,f's_{j}_{o}'); e=model.NewIntVar(0,horizon,f'e_{j}_{o}'); starts[key]=s;ends[key]=e; lits={}; ints={}
        for mi,p in options:
            lit=model.NewBoolVar(f'x_{j}_{o}_{mi}');lits[mi]=lit;ints[mi]=model.NewOptionalIntervalVar(s,p,e,lit,f'i_{j}_{o}_{mi}')
        model.Add(sum(lits.values())==1);lits_by[key]=lits;ints_by[key]=ints;opts_by[key]=options
        # A witness is a full fixed schedule used for validation.  In local
        # mode, fixed_schedule fixes block-outside operations while free keys
        # remain genuine CP-SAT variables.
        local_fixed = free_set is not None and key not in free_set
        if witness is not None or local_fixed:
            source = witness if witness is not None else fixed_schedule
            w=next((x for x in source if (int(x['job_id']),int(x['op_id']))==key),None)
            if w is None: raise ValueError(f'missing witness operation {key}')
            wm=int(w['machine_id']); ws=int(w['start_time']); we=int(w['end_time'])
            if wm not in lits: raise ValueError(f'witness machine not eligible for {key}: {wm}')
            model.Add(s==ws); model.Add(e==we); model.Add(lits[wm]==1)
        if key not in frozen and key!=pt_source:
            release=int(op.get('start_time',0))
            if key in set(ctx.direct_affected_keys):
                mb=ev.get('mb_event') if isinstance(ev.get('mb_event'),dict) else (ev if ev.get('type')=='machine_breakdown' else None)
                if mb: release=max(release,int(mb.get('start_time',release)))
            model.Add(s>=release)
        if key in frozen or key==pt_source:
            fixed=ctx.repaired_map.get(key,op);model.Add(s==int(fixed['start_time']));fixed_m=int(fixed['machine_id']);fixed_p=int(fixed.get('proc_time',options[0][1]));model.Add(e==int(fixed['start_time'])+fixed_p)
            if fixed_m in lits:model.Add(lits[fixed_m]==1)
        if key in hint_map:
            h=hint_map[key]; hm=int(h['machine_id']); hs=int(h['start_time']); he=int(h['end_time'])
            if hm in lits: model.AddHint(lits[hm],1)
            model.AddHint(starts[key],hs); model.AddHint(ends[key],he)
    byjob={}
    for key in om:byjob.setdefault(key[0],[]).append(key)
    for keys in byjob.values():
        keys=sorted(keys,key=lambda x:x[1])
        for a,b in zip(keys,keys[1:]):model.Add(starts[b]>=ends[a])
    for mi in sorted({m for oo in opts_by.values() for m,_ in oo}):model.AddNoOverlap([ints_by[k][mi] for k in ints_by if mi in ints_by[k]])
    mb=ev.get('mb_event') if isinstance(ev.get('mb_event'),dict) else (ev if ev.get('type')=='machine_breakdown' else None)
    if mb:
        fm,a,b=int(mb['machine_id']),int(mb['start_time']),int(mb['end_time'])
        for key in ints_by:
            if fm not in lits_by[key]:continue
            lit=lits_by[key][fm];before=model.NewBoolVar(f'b_{key}_{fm}');after=model.NewBoolVar(f'a_{key}_{fm}');model.Add(ends[key]<=a).OnlyEnforceIf([lit,before]);model.Add(starts[key]>=b).OnlyEnforceIf([lit,after]);model.AddBoolOr([lit.Not(),before,after])
    makespan=model.NewIntVar(0,horizon,'makespan');model.AddMaxEquality(makespan,list(ends.values()));old_ms=max(int(o['end_time']) for o in original);delays=[];shifts=[];mchanges=[];changed=[]
    for key,op in om.items():
        j,o=key;d=model.NewIntVar(0,horizon,f'd_{j}_{o}');model.AddMaxEquality(d,[ends[key]-int(op['end_time']),0]);delays.append(d);sp=model.NewIntVar(0,horizon,f'sp_{j}_{o}');sn=model.NewIntVar(0,horizon,f'sn_{j}_{o}');model.Add(starts[key]-int(op['start_time'])==sp-sn);shifts.append(sp+sn);shifted=model.NewBoolVar(f'shifted_{j}_{o}');model.Add(sp+sn>=1).OnlyEnforceIf(shifted);model.Add(sp+sn==0).OnlyEnforceIf(shifted.Not());mc=model.NewBoolVar(f'mc_{j}_{o}');mchanges.append(mc);mc_lit=lits_by[key].get(int(op['machine_id']));model.Add(mc==1-mc_lit if mc_lit is not None else mc==1);ch=model.NewBoolVar(f'ch_{j}_{o}');changed.append(ch);model.AddMaxEquality(ch,[mc,shifted])
    w=env.objective_weights; scale=1000
    # The paper objective uses decimal weights with three decimal places.
    # Convert them once to integer coefficients so the same expression can be
    # used both as the CP-SAT objective and as an exact IG upper bound.
    ca=int(round(scale*float(w.get('alpha',1.0)))); cb=int(round(scale*float(w.get('beta',.001))))
    cg=int(round(scale*float(w.get('gamma',.001)))); ce=int(round(scale*float(w.get('eta',.1))))
    cm=int(round(scale*float(w.get('mu',.01))))
    objective=ca*(makespan-old_ms)+cb*sum(delays)+cg*sum(shifts)+ce*sum(mchanges)+cm*sum(changed)
    if objective_upper_bound is not None:
        model.Add(objective <= int(objective_upper_bound))
    if optimize: model.Minimize(objective)
    solver=cp_model.CpSolver();solver.parameters.max_time_in_seconds=float(time_limit);solver.parameters.num_search_workers=8;t=time.perf_counter();status=solver.Solve(model);elapsed=time.perf_counter()-t
    out={'status':solver.StatusName(status),'elapsed_seconds':elapsed,'objective_raw':solver.ObjectiveValue(),'best_bound':solver.BestObjectiveBound()}
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):return out
    sched=[]
    for key,op in om.items():
        mi=next(mi for mi,l in lits_by[key].items() if solver.Value(l));st=solver.Value(starts[key]);en=solver.Value(ends[key]);sched.append({'job_id':key[0],'op_id':key[1],'machine_id':mi,'proc_time':en-st,'start_time':st,'end_time':en})
    met=evaluate_repair_metrics(original,sched);met['J']=objective_value(met,env.objective_weights);errs=schedule_feasibility_errors(sched,ev,inst);out.update({'schedule':sched,'metrics':met,'J':met['J'],'feasible':not errs,'feasibility_errors':errs});return out

