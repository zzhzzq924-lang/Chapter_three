"""C45 causal operation graph built only from current visible env state."""
from __future__ import annotations
from collections import defaultdict
def build_coupled_graph(env):
    nodes={}; edges=defaultdict(set); actions=env.get_candidate_actions()
    for i,m in enumerate(actions):
        op=str(getattr(m,'operation_id',getattr(m,'operation_key',i))); mach=int(getattr(m,'target_machine',-1))
        nodes.setdefault(op,{'operation_id':op,'machines':set(),'candidate_indices':[]})['machines'].add(mach);nodes[op]['candidate_indices'].append(i)
    keys=list(nodes)
    for a in keys:
        for b in keys:
            if a>=b:continue
            if nodes[a]['machines'] & nodes[b]['machines'] or str(a).split('-')[0]==str(b).split('-')[0]:edges[a].add(b);edges[b].add(a)
    return {'nodes':{k:{**v,'machines':sorted(v['machines'])} for k,v in nodes.items()},'edges':{k:sorted(v) for k,v in edges.items()},'seed_operations':keys,'visible_only':True}
def build_adjustable_neighborhood(env,graph,max_ops=6):
    rows=[]
    for op in sorted(graph['nodes']):
        if len(rows)>=max_ops:break
        rows.append(op)
    return rows

