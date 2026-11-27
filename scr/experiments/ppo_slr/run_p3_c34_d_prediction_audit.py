"""Audit C33 bounded two-step predictions against actual rolling execution."""
import json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'
sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from run_p3_c11_v1_preservation import env, scenario
from run_p3_c27_long_term_return import rows, DEV
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_candidate_oracle import evaluate_candidate, context_schedule
from candidate_move_generator import generate_candidate_moves, apply_repair_move
from run_p3_c33_joint_neighborhood import screen, pay, CAP
OUT=ROOT/'results/p3_c34_headroom_audit'; OUT.mkdir(parents=True,exist_ok=True)

def run(row, mode):
    e=env(scenario(row), max_repair_steps=CAP); trace=[]; n_eval=0; t0=time.perf_counter()
    while not e.done and e.step_count<CAP:
        o=build_greedy_residual_observation_from_env(e); ig=int(o.greedy_flat_action_index)
        cands=e.get_candidate_actions(); chosen=ig
        igm,_,_=evaluate_candidate(e.context,cands[ig],e.objective_weights); n_eval+=1
        predicted_ig=igm.get('J') if igm else None; predicted_best=predicted_ig; first_ids=screen(cands,ig)
        if mode=='D':
            for i in first_ids:
                if i==ig: continue
                ctx1,err=apply_repair_move(e.context,cands[i])
                if err: continue
                nxt=generate_candidate_moves(schedule=context_schedule(ctx1), disturbance_event=ctx1.event, repair_context=ctx1, top_k=8, include_stop=False)
                for j in nxt[:3]:
                    m,_,_=evaluate_candidate(ctx1,j,e.objective_weights); n_eval+=1
                    if m and (predicted_best is None or m['J']<predicted_best-1e-9):
                        chosen=i; predicted_best=m['J']
        _,reward,done,info=e.step(chosen)
        trace.append({'step':e.step_count,'ig':pay(cands[ig]),'executed':pay(cands[chosen]),
                      'predicted_ig_J':predicted_ig,'predicted_selected_J':predicted_best,
                      'predicted_gain':(predicted_ig-predicted_best) if predicted_ig is not None and predicted_best is not None else None,
                      'reward':reward,'done':done})
    f=e.final_result()
    return {'scenario_id':row['scenario_id'],'method':mode,'J':f.get('J'),'feasible':f.get('feasible'),'truncated':f.get('truncated'),'steps':len(trace),'candidate_evaluations':n_eval,'runtime_seconds':time.perf_counter()-t0,'trace':trace}

def main():
    dev=rows(DEV); selected=[r for r in dev if str(r.get('scenario_mode',''))=='MB+PT' and 'MK07' in str(r.get('scenario_id','')).upper() or False]
    # Manifest scenario_mode is normalized inconsistently; retain the eight coupled IDs used by C33.
    selected=[r for r in dev if str(r.get('scenario_id','')).endswith('_MB_PT') and str(r.get('scenario_id','')).startswith(('mk07_','mk08_'))]
    out=[]
    for r in selected:
        print(r['scenario_id'], flush=True); out.extend([run(r,'IG'),run(r,'D')])
    summary={'scenario_count':len(selected),'formal_test_accessed':False,'predicted_steps':sum(1 for x in out if x['method']=='D' for z in x['trace'] if (z['predicted_gain'] or 0)>1e-9),
             'actual_D_interventions':sum(1 for x in out if x['method']=='D' for z in x['trace'] if z['executed']!=z['ig']),
             'solver_available':False}
    (OUT/'d_prediction_records.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'d_prediction_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__': main()

