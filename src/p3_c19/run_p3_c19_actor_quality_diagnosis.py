"""P3-C19: candidate-level counterfactual diagnosis of Actor-only degradation."""
from __future__ import annotations
import csv, hashlib, json, copy, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from greedy_residual_observation import build_greedy_residual_observation_from_env
from run_p3_c11_v1_preservation import env,scenario
from run_p3_c14_mature_restoration import load_complete_policy,sha256_file
DEV=ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json'; ACTOR=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_600.pt'; OUT=ROOT/'results/p3_c19_actor_quality_diagnosis'; CONFIG=ROOT/'configs/gr_hm_ppo_complete_training_matrix.json'
COMPLETION_CAP = 30
DECISION_CAP = 20
LOG_CAP = 8
def finish(e):
    n=0
    while not e.done and n<COMPLETION_CAP:
        if hasattr(e, 'context') and hasattr(e.context, 'scope_expansion_log'):
            e.context.scope_expansion_log = e.context.scope_expansion_log[-LOG_CAP:]
        o=build_greedy_residual_observation_from_env(e); e.step(int(o.greedy_flat_action_index)); n+=1
    f=e.final_result(); return f,n
def sched_hash(f): return hashlib.sha256(json.dumps(f.get('final_schedule_complete',[]),ensure_ascii=False,sort_keys=True,default=str).encode()).hexdigest()
def name(move): return str(getattr(move,'action_type',getattr(move,'type','unknown')))
def move_meta(i,m): return {'index':int(i),'action_type':name(m),'operation_id':str(getattr(m,'operation_id','')),'job':str(getattr(m,'job_id','')),'original_machine':int(getattr(m,'original_machine',-1)),'target_machine':int(getattr(m,'target_machine',-1)),'start':float(getattr(m,'insertion_start',getattr(m,'start',0.0))),'end':float(getattr(m,'estimated_completion',getattr(m,'insertion_end',0.0)))}
def main():
    OUT.mkdir(parents=True,exist_ok=True); cfg=json.loads(CONFIG.read_text(encoding='utf-8')); rows=json.loads(DEV.read_text(encoding='utf-8'))['scenarios']; probe=build_greedy_residual_observation_from_env(env(scenario(rows[0]))); full,*_=load_complete_policy(0,probe,cfg); full.load_state_dict(torch.load(ACTOR,map_location='cpu',weights_only=False)['policy_state_dict'],strict=True); full.eval()
    cand_rows=[]; state_rows=[]; action_sem=[]; trunc=Counter(); category=Counter(); action_counts=Counter(); total_steps=0
    for r in rows:
      e=env(scenario(r)); step=0
      while not e.done and step<DECISION_CAP:
        o=build_greedy_residual_observation_from_env(e); actions=e.get_candidate_actions(); mask=list(e.get_action_mask()); ig=int(o.greedy_flat_action_index); legal=[i for i,v in enumerate(mask) if int(v)>0];
        try: d=full.forward_observation(o,deterministic=True); actor=int(d.flat_action_index)
        except Exception: actor=ig
        if actor not in legal: actor=ig
        results=[]
        for i in legal:
          e.context.scope_expansion_log = e.context.scope_expansion_log[-LOG_CAP:]
          b=copy.deepcopy(e); b.context.scope_expansion_log = b.context.scope_expansion_log[-LOG_CAP:]; b.step(int(i)); f,n=finish(b); valid=bool(f.get('feasible',f.get('final_feasible',False))) and not bool(f.get('truncated',False)); j=float(f.get('final_J',f.get('J',float('nan')))); results.append((i,f,j,valid,n));
        igrec=next((x for x in results if x[0]==ig),None); igj=igrec[2] if igrec else float('nan'); valid_ig=igrec[3] if igrec else False
        validres=[x for x in results if x[3] and np.isfinite(x[2])]; best=min(validres,key=lambda x:x[2]) if validres else None; actorrec=next((x for x in results if x[0]==actor),None)
        cat = (r.get('coupling_label') if r.get('event_type') == 'MB+PT' else r.get('event_type', r.get('scenario_mode', 'unknown')))
        category[cat]+=1; total_steps+=1
        if not valid_ig or not validres: trunc['unreliable_state']+=1
        if actorrec and not actorrec[3]: trunc['actor_unreliable']+=1
        action_counts[name(actions[actor])]+=1
        best_gain=(igj-best[2]) if valid_ig and best else None; actor_gain=(igj-actorrec[2]) if valid_ig and actorrec and actorrec[3] else None; regret=(actorrec[2]-best[2]) if actorrec and actorrec[3] and best else None
        kind='E' if not valid_ig or not validres else ('A' if best_gain is not None and best_gain<=1e-9 else ('B' if actorrec is None or actorrec[0]!=best[0] else ('C' if actor_gain is not None and actor_gain< -1e-9 else 'D' if actorrec and sched_hash(actorrec[1])==sched_hash(igrec[1]) else 'A')))
        state_rows.append({'scenario_id':r['scenario_id'],'category':cat,'step':step,'legal_count':len(legal),'ig_action':ig,'actor_action':actor,'best_action':best[0] if best else None,'ig_J':igj,'actor_J':actorrec[2] if actorrec else None,'best_J':best[2] if best else None,'actor_gain':actor_gain,'best_gain':best_gain,'selection_regret':regret,'classification':kind,'ig_valid':valid_ig,'actor_valid':actorrec[3] if actorrec else False})
        for i,f,j,v,n in results:
          mm=move_meta(i,actions[i]); cand_rows.append({'scenario_id':r['scenario_id'],'category':cat,'step':step,'legal':True,**mm,'J':j,'valid':v,'truncated':bool(f.get('truncated',False)),'feasible':bool(f.get('feasible',f.get('final_feasible',False))),'schedule_hash':sched_hash(f),'gain_vs_ig':(igj-j) if valid_ig and v else None,'is_ig':i==ig,'is_actor':i==actor,'is_best':bool(best and i==best[0])})
        if igrec: action_sem.append({'scenario_id':r['scenario_id'],'step':step,'ig_action':ig,'actor_action':actor,'ig_schedule_hash':sched_hash(igrec[1]),'actor_schedule_hash':sched_hash(actorrec[1]) if actorrec else None,'actor_same_schedule':bool(actorrec and sched_hash(actorrec[1])==sched_hash(igrec[1])),'best_schedule_hash':sched_hash(best[1]) if best else None})
        e.step(ig); step+=1
    for path,rows_out in [('counterfactual_candidate_results.csv',cand_rows),('actor_vs_best_candidate.csv',state_rows),('actor_selection_trace.csv',state_rows),('action_semantic_equivalence.csv',action_sem)]:
      if rows_out:
        fields=list(rows_out[0].keys());
        with (OUT/path).open('w',encoding='utf-8-sig',newline='') as fh:w=csv.DictWriter(fh,fieldnames=fields);w.writeheader();w.writerows(rows_out)
    def summarize(v):
      return {'states':len(v),'A_no_better':sum(x['classification']=='A' for x in v),'B_actor_missed_better':sum(x['classification']=='B' for x in v),'C_actor_chain_or_execution':sum(x['classification']=='C' for x in v),'D_semantic_redundancy':sum(x['classification']=='D' for x in v),'E_unreliable':sum(x['classification']=='E' for x in v),'actor_better':sum(x['actor_gain'] is not None and x['actor_gain']>1e-9 for x in v),'actor_equal':sum(x['actor_gain'] is not None and abs(x['actor_gain'])<=1e-9 for x in v),'actor_worse':sum(x['actor_gain'] is not None and x['actor_gain']<-1e-9 for x in v),'best_better':sum(x['best_gain'] is not None and x['best_gain']>1e-9 for x in v)}
    summary={'actor_checkpoint_sha256':sha256_file(ACTOR),'states':total_steps,'category_counts':dict(category),'action_counts':dict(action_counts),'unreliable_counts':dict(trunc),'overall':summarize(state_rows),'by_category':{k:summarize([x for x in state_rows if x['category']==k]) for k in sorted(category)},'formal_test_accessed':False}
    (OUT/'counterfactual_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'truncation_diagnosis.json').write_text(json.dumps({'decision_cap':DECISION_CAP,'completion_cap':COMPLETION_CAP,'states':total_steps,'unreliable_counts':dict(trunc),'formal_test_accessed':False},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()

