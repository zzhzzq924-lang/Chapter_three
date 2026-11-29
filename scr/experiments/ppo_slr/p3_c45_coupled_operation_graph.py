"""C45-RP1 causal graph and truthful repair-scope audit."""
from __future__ import annotations
from collections import defaultdict

def _key_name(k): return f"J{int(k[0])}-O{int(k[1])}"

def collect_repair_scope(env):
    c=env.context
    if c is None: return {"all_remaining":[],"ready":[],"not_ready":[],"frozen":[],"locked":[],"completed":[],"entered_candidates":[],"rejection_reasons":{}}
    remaining=[tuple(k) for k in c.remaining_keys if tuple(k) not in c.completed_keys]; ready=[]; not_ready=[]
    for k in remaining:
        if tuple(k) in c.locked_keys or tuple(k) in c.frozen_keys: continue
        try: ok=bool(env._predecessor_ready(tuple(k)))
        except Exception: ok=False
        (ready if ok else not_ready).append(tuple(k))
    entered=sorted({_key_name(tuple(map(int,str(getattr(m,'operation_id','J0-O0')).replace('J','').split('-O')))) for m in env.get_candidate_actions() if getattr(m,'operation_id','')!='STOP'})
    return {'all_remaining':[_key_name(k) for k in remaining],'ready':[_key_name(k) for k in ready],'not_ready':[_key_name(k) for k in not_ready], 'frozen':[_key_name(k) for k in sorted(c.frozen_keys)],'locked':[_key_name(k) for k in sorted(c.locked_keys)],'completed':[_key_name(k) for k in sorted(c.completed_keys)],'entered_candidates':entered,'rejection_reasons':dict(getattr(c,'generation_failure_reasons',{}) or {})}

def build_coupled_graph(env):
    c=env.context; scope=collect_repair_scope(env); nodes={}; edges=defaultdict(set)
    if c is None:return {'nodes':{},'edges':{},'seed_operations':[],'scope_audit':scope}
    original={(int(o['job_id']),int(o['op_id'])):o for o in c.original_schedule}
    universe=set(tuple(k) for k in c.all_repair_keys)|set(tuple(k) for k in c.remaining_keys)|set(tuple(k) for k in c.scope_keys)
    for k in sorted(universe):
        op=original.get(k,c.repaired_map.get(k));
        if not op: continue
        name=_key_name(k); machines=[int(op.get('machine_id',-1))]
        try: machines=sorted({int(x[0]) for x in env.instance['jobs'][int(k[0])-1][int(k[1])-1]}) or machines
        except Exception: pass
        nodes[name]={'operation_id':name,'key':list(k),'job_id':int(k[0]),'op_id':int(k[1]),'machine':int(op.get('machine_id',-1)),'machines':machines,'start':int(op.get('start_time',0)),'end':int(op.get('end_time',0)),'proc_time':int(op.get('proc_time',0)),'ready':name in scope['ready'],'locked':name in scope['locked'],'frozen':name in scope['frozen'],'completed':name in scope['completed']}
    for a,n in nodes.items():
        for b,m in nodes.items():
            if a==b: continue
            if n['job_id']==m['job_id'] and abs(n['op_id']-m['op_id'])==1: edges[a].add(b)
            if set(n['machines'])&set(m['machines']): edges[a].add(b)
    seeds=[name for name,n in nodes.items() if n['ready'] or name in scope['entered_candidates']]
    return {'nodes':nodes,'edges':{k:sorted(v) for k,v in edges.items()},'seed_operations':sorted(seeds),'scope_audit':scope,'visible_only':True}

def build_adjustable_neighborhood(env,graph,max_ops=6):
    selected=set(graph.get('seed_operations',[]))
    for _ in range(2):
        for a,b in graph.get('edges',{}).items():
            if a in selected or selected&set(b): selected.add(a); selected.update(b)
        if len(selected)>=int(max_ops): break
    out=[]
    for name in sorted(selected):
        n=graph['nodes'].get(name,{})
        if n.get('frozen') or n.get('locked') or n.get('completed'): continue
        out.append(name)
        if len(out)>=int(max_ops): break
    return out

