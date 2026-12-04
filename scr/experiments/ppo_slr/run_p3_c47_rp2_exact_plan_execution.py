"""C47-RP2 exact solver-plan execution and fixed MB+PT evaluation.

This wrapper deliberately reuses the C47 candidate search.  RP2 changes only
execution semantics: exact placements are replayed through the environment's
opt-in reservation-aware plan mode; no nearest-time mapping or candidate
search modification is performed.
"""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'
sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from run_p3_c42_mbpt_supervised_training import DEV_IDS
from run_p3_c47_rp1_solver_guided_block_candidate import candidate_for

OUT=ROOT/'results/p3_c47_rp2_exact_plan_execution'; OUT.mkdir(parents=True,exist_ok=True)

def true_composite(sc):
    e=sc.metadata.get('disturbance_event') or {}
    return e.get('type')=='composite_mb_pt' and isinstance(e.get('mb_event'),dict) and isinstance(e.get('pt_event'),dict)

def plan_hash(plan):
    return hashlib.sha256(json.dumps(plan,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()

def add_metadata(r):
    sol=r.get('solver') or {}; placements=sol.get('schedule') or []
    actual=r.get('actual_execution') or {}
    active=[]; support=[]
    for a in actual.get('actions',[]):
        if a.get('support_preapplied'): support.append(a.get('key'))
        elif a.get('requested'):
            op=a['requested'].get('operation_id','')
            try:
                j,o=op.split('-O'); active.append([int(j.lstrip('J')),int(o)])
            except Exception: pass
    r['rp2_plan']={
        'plan_hash':plan_hash({'placements':placements,'active_keys':active}),
        'active_keys':active,'support_keys':support,
        'placement_count':len(actual.get('solver_plan_placements') or []),
        'exact_action_count':sum(1 for a in actual.get('actions',[]) if a.get('requested') and not a.get('support_preapplied')),
        'no_nearest_time_mapping':True,
    }
    return r

def train_audit(limit=24):
    rows=[]; seen=set()
    for sc in pipe.load_scenarios(pipe.TRAIN_MANIFEST):
        if not true_composite(sc) or not str(sc.scenario_id).lower().startswith(tuple(f'mk{i:02d}' for i in range(1,7))): continue
        fam=str(sc.metadata.get('row',{}).get('parent_composite_id') or sc.scenario_id)
        if fam in seen: continue
        seen.add(fam); r=add_metadata(candidate_for(sc,expansion=0,time_limit=8.0)); r['scenario_id']=sc.scenario_id; r['parent_family']=fam; r['coupling_label']=sc.metadata.get('row',{}).get('coupling_label'); rows.append(r)
        if len(rows)>=limit: break
    p=OUT/'train_candidates.jsonl'; p.write_text('',encoding='utf8')
    with p.open('a',encoding='utf8') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False,default=str)+'\n')
    audit={'true_composite':True,'formal_test_accessed':False,'scenario_count':len(rows),'parent_family_count':len({r['parent_family'] for r in rows}),'coupled_count':sum('coupl' in str(r.get('coupling_label','')).lower() for r in rows),'independent_count':sum('indep' in str(r.get('coupling_label','')).lower() for r in rows),'status_counts':{}}
    for r in rows: audit['status_counts'][r.get('status')]=audit['status_counts'].get(r.get('status'),0)+1
    (OUT/'train_composite_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8'); return audit

def dev_run():
    by={s.scenario_id:s for s in pipe.load_scenarios(pipe.DEV_MANIFEST)}; rows=[]; p=OUT/'dev_results.jsonl'
    done={}
    if p.exists():
        for line in p.read_text(encoding='utf8').splitlines():
            try:
                x=json.loads(line); done[x['scenario_id']]=x
            except Exception: pass
    for sid in DEV_IDS:
        if sid in done: rows.append(done[sid]); continue
        sc=by[sid]; t=time.perf_counter(); r=add_metadata(candidate_for(sc,expansion=0,time_limit=12.0)); ig=r.get('ig',{}); act=r.get('actual_execution',{}); use=bool(r.get('positive'))
        row={'scenario_id':sid,'coupling_label':sc.metadata.get('row',{}).get('coupling_label'),'base_instance':sc.metadata.get('row',{}).get('base_instance'),'max_steps':100,'ig':ig,'c47_rp2':{'J':act.get('J') if use else ig.get('J'),'feasible':act.get('explicit_valid') if use else ig.get('feasible'),'truncated':act.get('truncated') if use else ig.get('truncated'),'steps':act.get('steps') if use else ig.get('steps'),'executed_plan':use,'fallback_ig':not use,'metrics':act.get('metrics') if use else ig.get('metrics'),'actual_execution':act,'plan_metadata':r.get('rp2_plan',{}),'solver_status':r.get('status'),'solver_J':(r.get('solver') or {}).get('J'),'runtime_seconds':time.perf_counter()-t}}
        rows.append(row); done[sid]=row
        with p.open('a',encoding='utf8') as f: f.write(json.dumps(row,ensure_ascii=False,default=str)+'\n'); f.flush()
        (OUT/'heartbeat.json').write_text(json.dumps({'count':len(done),'scenario_id':sid}),encoding='utf8')
    def avg(xs): return sum(float(x) for x in xs)/len(xs) if xs else None
    groups={}
    for x in rows:
        g='coupled' if 'coupl' in str(x['coupling_label']).lower() else ('independent' if 'indep' in str(x['coupling_label']).lower() else 'unknown'); groups.setdefault(g,[]).append(x)
    summary={'formal_test_accessed':False,'max_steps':100,'count':len(rows),'executed_plan_count':sum(int(x['c47_rp2']['executed_plan']) for x in rows),'fallback_ig_count':sum(int(x['c47_rp2']['fallback_ig']) for x in rows),'IG_mean_J':avg([x['ig']['J'] for x in rows]),'C47_RP2_mean_J':avg([x['c47_rp2']['J'] for x in rows]),'groups':{g:{'count':len(v),'IG_mean_J':avg([x['ig']['J'] for x in v]),'C47_RP2_mean_J':avg([x['c47_rp2']['J'] for x in v]),'strict_improvement_count':sum(float(x['c47_rp2']['J'])<float(x['ig']['J'])-1e-9 for x in v),'feasible_count':sum(bool(x['c47_rp2']['feasible']) for x in v),'truncated_count':sum(bool(x['c47_rp2']['truncated']) for x in v)} for g,v in groups.items()}}
    (OUT/'dev_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8'); return summary

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--train-audit',action='store_true'); ap.add_argument('--dev',action='store_true'); args=ap.parse_args()
    if args.train_audit: print(json.dumps(train_audit(),ensure_ascii=False))
    if args.dev: print(json.dumps(dev_run(),ensure_ascii=False))

