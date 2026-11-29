from __future__ import annotations
import copy,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path[:0]=[str(ROOT/'scr'),str(ROOT/'scr/experiments/ppo_slr')]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from gr_c47_reservation_aware_block_repair import build_reservation_block,commit_reservation_block
from run_p3_c42_mbpt_supervised_training import DEV_IDS
OUT=ROOT/'results/p3_c47_reservation_aware_block_repair';OUT.mkdir(parents=True,exist_ok=True);MAX=100
def run_ig(sc):
 e=pipe.make_env(sc,max_steps=MAX);t=time.perf_counter()
 while not e.done and e.step_count<MAX:
  o=build_greedy_residual_observation_from_env(e);e.step(int(o.greedy_flat_action_index))
 f=e.final_result();return {'model':'IG','scenario_id':sc.scenario_id,'J':f.get('final_J',f.get('J')),'feasible':bool(f.get('final_feasible_by_constraints',f.get('feasible'))),'truncated':bool(f.get('truncated')),'steps':e.step_count,'metrics':{k:f.get(k) for k in ('makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count')},'runtime_seconds':time.perf_counter()-t}
def run_c47(sc, ig_reference=None):
 e=pipe.make_env(sc,max_steps=MAX);t=time.perf_counter();block=build_reservation_block(e)
 # Evaluate the opt-in block in an isolated branch and retain the mature IG
 # action path unless the complete block is strictly better and feasible.
 branch_block=copy.deepcopy(e); block_result=None
 if block.get('ok'):
  ok,reason=commit_reservation_block(branch_block,block)
  bf=branch_block.final_result(); block_result={'ok':ok,'reason':reason,'J':bf.get('final_J',bf.get('J')),'feasible':bool(bf.get('final_feasible_by_constraints',bf.get('feasible'))),'truncated':bool(bf.get('truncated'))}
 igj = (ig_reference or {}).get('J')
 if igj is None:
  ig_branch=copy.deepcopy(e)
  while not ig_branch.done and ig_branch.step_count<MAX:
   o=build_greedy_residual_observation_from_env(ig_branch); ig_branch.step(int(o.greedy_flat_action_index))
  igf=ig_branch.final_result(); igj=igf.get('final_J',igf.get('J'))
 accept=bool(block_result and block_result['ok'] and block_result['feasible'] and not block_result['truncated'] and float(block_result['J']) < float(igj)-1e-9)
 if accept:
  ok,reason=commit_reservation_block(e,block); f=e.final_result(); executed='reservation_block'
 else:
  while not e.done and e.step_count<MAX:
   o=build_greedy_residual_observation_from_env(e); e.step(int(o.greedy_flat_action_index))
  f=e.final_result(); ok=False; reason='rejected_not_strictly_better_than_ig'; executed='ig_fallback'
 return {'model':'C47_BLOCK','scenario_id':sc.scenario_id,'J':f.get('final_J',f.get('J')),'feasible':bool(f.get('final_feasible_by_constraints',f.get('feasible'))),'truncated':bool(f.get('truncated')),'steps':e.step_count,'block':block,'block_branch':block_result,'ig_reference_J':igj,'commit_ok':accept,'commit_reason':reason,'executed_policy':executed,'metrics':{k:f.get(k) for k in ('makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count')},'runtime_seconds':time.perf_counter()-t}
def main():
 scs=pipe.load_scenarios(pipe.DEV_MANIFEST); chosen=[s for sid in DEV_IDS for s in scs if s.scenario_id==sid];rows=[]
 with (OUT/'episode_results.jsonl').open('w',encoding='utf8') as fh:
  for sc in chosen:
   ig=run_ig(sc); rows.append(ig); fh.write(json.dumps(ig,ensure_ascii=False,default=str)+'\n'); fh.flush()
   r=run_c47(sc,ig); rows.append(r); fh.write(json.dumps(r,ensure_ascii=False,default=str)+'\n'); fh.flush()
   (OUT/'heartbeat.json').write_text(json.dumps({'scenario_id':sc.scenario_id,'records':len(rows)}),encoding='utf8')
 summary={'records':len(rows),'formal_test_accessed':False,'methods':{}}
 for m in ('IG','C47_BLOCK'):
  rr=[r for r in rows if r['model']==m];summary['methods'][m]={'count':len(rr),'mean_J':sum(float(r['J']) for r in rr)/len(rr),'feasible':sum(r['feasible'] for r in rr),'truncated':sum(r['truncated'] for r in rr),'mean_runtime':sum(r['runtime_seconds'] for r in rr)/len(rr)}
 (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()

