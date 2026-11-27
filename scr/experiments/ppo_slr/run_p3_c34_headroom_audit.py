"""P3-C34 audit of coupled MB+PT optimization headroom."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
IN=ROOT/'results/p3_c33_joint_neighborhood/joint_neighborhood_results.json'
DEV=ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json'
OUT=ROOT/'results/p3_c34_headroom_audit'
OUT.mkdir(parents=True,exist_ok=True)
def main():
 data=json.loads(IN.read_text(encoding='utf-8')); rows=json.loads(DEV.read_text(encoding='utf-8'))['scenarios']; labels={r['scenario_id']:r.get('coupling_label') for r in rows}; dev_ids=set(labels); out=[]
 for x in data:
  if x['scenario_id'] not in dev_ids: continue
  out.append({**x,'coupling_label':labels.get(x['scenario_id']),'search_interpretation':'feasible_incumbent_under_C33_budget_not_proven_optimum'})
 coupled_ids={x['scenario_id'] for x in out if x['coupling_label']=='composite-coupled' and x['scenario_id'].endswith('_MB_PT')}
 independent_ids={x['scenario_id'] for x in out if x['coupling_label']=='composite-independent'}
 summary={'solver_available':False,'solver_check':'No CP-SAT/OR-Tools model matching RepairContext was found in the project','dev_coupled_cases':len(coupled_ids),'dev_independent_cases':len(independent_ids),'methods':['C','D'],'formal_test_accessed':False}
 for m in ('C','D'):
  q=[x for x in out if x['method']==m and x['scenario_id'] in coupled_ids]; summary[m]={'mean_J':sum(x['J'] for x in q)/len(q),'mean_steps':sum(x['steps'] for x in q)/len(q),'mean_evaluations':sum(x['candidate_evaluations'] for x in q)/len(q),'interventions':sum(x['interventions'] for x in q),'feasible_rate':sum(bool(x['feasible']) for x in q)/len(q)}
 (OUT/'headroom_records.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'C34_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__': main()

