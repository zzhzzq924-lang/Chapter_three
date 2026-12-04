"""P3-C47-RP1: IG versus solver-guided local block on fixed MB+PT dev scenes."""
from __future__ import annotations
import json,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from run_p3_c42_mbpt_supervised_training import DEV_IDS
from run_p3_c47_rp1_solver_guided_block_candidate import candidate_for
OUT=ROOT/'results/p3_c47_rp1_dev_comparison'; OUT.mkdir(parents=True,exist_ok=True)

def main():
    scs=pipe.load_scenarios(pipe.DEV_MANIFEST); by={s.scenario_id:s for s in scs}; rows=[]
    with (OUT/'results.jsonl').open('w',encoding='utf8') as fh:
        for sid in DEV_IDS:
            sc=by[sid]; t=time.perf_counter(); r=candidate_for(sc,expansion=0,time_limit=12.0); ig=r.get('ig',{}); actual=r.get('actual_execution',{})
            use=bool(r.get('positive'))
            c47={'scenario_id':sid,'model':'C47_RP1','J':actual.get('J') if use else ig.get('J'),'feasible':actual.get('explicit_valid') if use else ig.get('feasible'),'truncated':actual.get('truncated') if use else ig.get('truncated'),'steps':actual.get('steps') if use else ig.get('steps'),'executed_block':use,'fallback_ig':not use,'solver_J':r.get('solver',{}).get('J'),'free_keys':r.get('free_keys',[]),'actual_execution':actual,'metrics':actual.get('metrics') if use else ig.get('metrics'),'runtime_seconds':time.perf_counter()-t}
            out={'scenario_id':sid,'coupling_label':sc.metadata.get('row',{}).get('coupling_label'),'ig':{'model':'IG',**ig},'c47':c47,'solver_candidate_status':r.get('status'),'solver_candidate':r.get('solver',{}),'base_instance':sc.metadata.get('row',{}).get('base_instance')}
            rows.append(out); fh.write(json.dumps(out,ensure_ascii=False,default=str)+'\n'); fh.flush(); (OUT/'heartbeat.json').write_text(json.dumps({'count':len(rows),'scenario_id':sid}),encoding='utf8')
    def avg(xs): return sum(float(x) for x in xs)/len(xs) if xs else None
    groups={}
    for r in rows:
        g=str(r.get('coupling_label') or 'unknown').lower(); g='coupled' if 'coupl' in g else ('independent' if 'indep' in g else g); groups.setdefault(g,[]).append(r)
    summary={'formal_test_accessed':False,'max_steps':100,'count':len(rows),'c47_positive_executed':sum(int(r['c47']['executed_block']) for r in rows),'c47_fallback_ig':sum(int(r['c47']['fallback_ig']) for r in rows),'IG_mean_J':avg([r['ig']['J'] for r in rows]),'C47_mean_J':avg([r['c47']['J'] for r in rows]),'groups':{g:{'count':len(v),'IG_mean_J':avg([x['ig']['J'] for x in v]),'C47_mean_J':avg([x['c47']['J'] for x in v]),'strict_improvement_count':sum(float(x['c47']['J']) < float(x['ig']['J'])-1e-9 for x in v),'feasible':sum(bool(x['c47']['feasible']) for x in v),'truncated':sum(bool(x['c47']['truncated']) for x in v)} for g,v in groups.items()}}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()

