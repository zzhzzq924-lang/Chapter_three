"""Check whether LOCAL_REINSERT and KEEP_RIGHT_SHIFT are truly equivalent."""
import copy,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from run_p3_c35_operator_candidate_reward_joint_fix import load_scenarios, make_env, TRAIN_MANIFEST
from greedy_residual_observation import build_greedy_residual_observation_from_env
from candidate_move_generator import apply_repair_move, context_schedule, generate_candidate_moves

def sig(m): return (m.action_type,m.operation_id,m.target_machine,m.insertion_start,m.insertion_end)
def main():
 rows=[]
 for s in load_scenarios(TRAIN_MANIFEST)[:24]:
  e=make_env(s); obs=build_greedy_residual_observation_from_env(e); c=e.get_candidate_actions(); locals=[m for m in c if m.action_type=='LOCAL_REINSERT']; keeps=[m for m in c if m.action_type=='KEEP_RIGHT_SHIFT']
  for lm in locals:
   match=[km for km in keeps if km.operation_id==lm.operation_id and km.target_machine==lm.target_machine]
   if not match: continue
   km=match[0]; a,ea=apply_repair_move(e.context,lm); b,eb=apply_repair_move(e.context,km)
   if ea or eb: continue
   sa=context_schedule(a); sb=context_schedule(b)
   na=generate_candidate_moves(schedule=sa,disturbance_event=a.event,repair_context=a,top_k=8,include_stop=False)
   nb=generate_candidate_moves(schedule=sb,disturbance_event=b.event,repair_context=b,top_k=8,include_stop=False)
   rows.append({'scenario_id':s.scenario_id,'local':sig(lm),'keep':sig(km),'schedule_equal':sa==sb,'next_candidates_equal':sorted(sig(x) for x in na)==sorted(sig(x) for x in nb),'context_equal':a.remaining_keys==b.remaining_keys and a.completed_keys==b.completed_keys})
 out=ROOT/'results/p3_c35_operator_candidate_reward_joint_fix'; out.mkdir(parents=True,exist_ok=True); (out/'local_keep_equivalence.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'pairs':len(rows),'schedule_equivalent':sum(x['schedule_equal'] for x in rows),'fully_equivalent':sum(x['schedule_equal'] and x['next_candidates_equal'] and x['context_equal'] for x in rows),'formal_test_accessed':False}))
if __name__=='__main__': main()

