"""P3-C20: protocol-faithful, resumable Actor counterfactual diagnosis."""
from __future__ import annotations
import csv, hashlib, json, copy, sys, time, traceback, os
from collections import Counter
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
from candidate_move_generator import copy_repair_context
from run_p3_c11_v1_preservation import env,scenario
from run_p3_c14_mature_restoration import load_complete_policy,sha256_file
from run_gr_hm_ppo_untouched_confirmation_final import actor_proposal

DEV=ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json'
ACTOR=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_600.pt'
OUT=Path(os.environ.get('P3_C20_OUT',str(ROOT/'results/p3_c20_counterfactual'))); CONFIG=ROOT/'configs/gr_hm_ppo_complete_training_matrix.json'
DECISION_CAP=40; J_TOL=1e-8

def sched_hash(f):
    return hashlib.sha256(json.dumps(f.get('final_schedule_complete',[]),ensure_ascii=False,sort_keys=True,default=str).encode()).hexdigest()
def name(move): return str(getattr(move,'action_type',getattr(move,'type','unknown')))
def move_meta(i,m):
    return {'index':int(i),'action_type':name(m),'operation_id':str(getattr(m,'operation_id','')),'job':str(getattr(m,'job_id','')),'original_machine':int(getattr(m,'original_machine',-1)),'target_machine':int(getattr(m,'target_machine',-1)),'start':float(getattr(m,'insertion_start',getattr(m,'start',0.0))),'end':float(getattr(m,'estimated_completion',getattr(m,'insertion_end',0.0)))}

def clone_env(base):
    """Branch-isolated clone; constructor-level inputs remain shared and immutable."""
    b=copy.copy(base); b.context=copy_repair_context(base.context)
    for attr in ('twin_state','hierarchical_action_view','hierarchical_observation','candidate_actions'):
        setattr(b,attr,copy.deepcopy(getattr(base,attr)))
    for attr in ('action_mask','candidate_invalid_reasons','affected_operations','frozen_operations','adjustable_operations','legacy_affected_operations','legacy_frozen_operations','legacy_adjustable_operations','operation_classification'):
        setattr(b,attr,copy.deepcopy(getattr(base,attr)))
    b.scope_expansion_log=list(base.scope_expansion_log); b.cost_metrics=dict(base.cost_metrics)
    return b

def finish(e):
    n=0; trace=[]
    while not e.done and n<DECISION_CAP:
        o=build_greedy_residual_observation_from_env(e); a=int(o.greedy_flat_action_index)
        _,r,d,info=e.step(a); trace.append({'action':a,'reward':float(r),'done':bool(d),'current_J':float(info.get('current_J',e.current_J))}); n+=1
    f=e.final_result(); f['_completion_trace']=trace; f['_completion_steps']=n; return f,n

def evaluate_branch(base,index):
    b=clone_env(base); _,r,d,info=b.step(int(index)); f,n=finish(b)
    feasible=bool(f.get('feasible',f.get('final_feasible',False))); truncated=bool(f.get('truncated',False))
    return {'index':int(index),'final':f,'final_J':float(f.get('final_J',f.get('J',float('nan')))),'valid':bool(feasible and not truncated),'truncated':truncated,'feasible':feasible,'steps_after':n,'first_reward':float(r),'first_done':bool(d),'first_current_J':float(info.get('current_J',b.current_J))}

def action_protocol(policy,obs,available):
    if not available: return int(obs.greedy_flat_action_index), None
    return int(actor_proposal(policy,obs)['flat_action_index']), True

def ensure_writer(path,fields):
    exists=path.exists(); fh=path.open('a',encoding='utf-8-sig',newline=''); w=csv.DictWriter(fh,fieldnames=fields)
    if not exists: w.writeheader()
    return fh,w

def main():
    OUT.mkdir(parents=True,exist_ok=True); cfg=json.loads(CONFIG.read_text(encoding='utf-8')); rows=json.loads(DEV.read_text(encoding='utf-8'))['scenarios']
    limit=int(os.environ.get('P3_C20_MAX_SCENARIOS','0') or 0); rows=rows[:limit] if limit else rows
    probe=build_greedy_residual_observation_from_env(env(scenario(rows[0]))); full,*_=load_complete_policy(0,probe,cfg); full.load_state_dict(torch.load(ACTOR,map_location='cpu',weights_only=False)['policy_state_dict'],strict=True); full.eval()
    state_path=OUT/'actor_vs_best_candidate.csv'; cand_path=OUT/'counterfactual_candidate_results.csv'; err_path=OUT/'diagnostic_errors.jsonl'; done_states=set()
    if state_path.exists():
        with state_path.open(encoding='utf-8-sig',newline='') as fh: done_states={(x['scenario_id'],int(x['step'])) for x in csv.DictReader(fh)}
    sf,sw=ensure_writer(state_path,['scenario_id','event_type','coupling_label','step','legal_count','ig_action','actor_action','actor_error','best_action','ig_J','actor_J','best_J','actor_gain','best_gain','selection_regret','classification','ig_valid','actor_valid','state_seconds'])
    cf,cw=ensure_writer(cand_path,['scenario_id','event_type','coupling_label','step','legal','index','action_type','operation_id','job','original_machine','target_machine','start','end','J','valid','truncated','feasible','schedule_hash','gain_vs_ig','is_ig','is_actor','is_best','steps_after','first_reward','first_done'])
    total=errors=0; cat_counts=Counter(); action_counts=Counter(); t0=time.perf_counter()
    try:
      for r in rows:
        e=env(scenario(r)); step=0
        while not e.done and step<DECISION_CAP:
          obs=build_greedy_residual_observation_from_env(e); actions=e.get_candidate_actions(); mask=list(e.get_action_mask()); legal=[i for i,v in enumerate(mask) if int(v)>0]; ig=int(obs.greedy_flat_action_index); available=bool(obs.gate_mask[INTERVENE]) and any(obs.residual_flat_action_mask)
          actor=ig; actor_error=''
          try: actor,_=action_protocol(full,obs,available)
          except Exception as ex:
              actor_error=f'{type(ex).__name__}: {ex}'; errors+=1; err_path.open('a',encoding='utf-8').write(json.dumps({'scenario_id':r['scenario_id'],'step':step,'kind':'actor_proposal_error','error':actor_error,'traceback':traceback.format_exc()},ensure_ascii=False)+'\n')
          if actor not in legal: actor_error=(actor_error+'; ' if actor_error else '')+'actor_action_not_legal'; errors+=1
          results=[]; st=time.perf_counter()
          for i in legal:
            try: results.append(evaluate_branch(e,i))
            except Exception as ex:
              errors+=1; err_path.open('a',encoding='utf-8').write(json.dumps({'scenario_id':r['scenario_id'],'step':step,'candidate':i,'kind':'candidate_evaluation_error','error':f'{type(ex).__name__}: {ex}','traceback':traceback.format_exc()},ensure_ascii=False)+'\n')
          elapsed=time.perf_counter()-st; igrec=next((x for x in results if x['index']==ig),None); actorrec=next((x for x in results if x['index']==actor),None); validres=[x for x in results if x['valid'] and np.isfinite(x['final_J'])]; best=min(validres,key=lambda x:x['final_J']) if validres else None
          igj=igrec['final_J'] if igrec else float('nan'); valid_ig=bool(igrec and igrec['valid']); actorj=actorrec['final_J'] if actorrec else float('nan'); valid_actor=bool(actorrec and actorrec['valid']); best_gain=(igj-best['final_J']) if valid_ig and best else None; actor_gain=(igj-actorj) if valid_ig and valid_actor else None; regret=(actorj-best['final_J']) if valid_actor and best else None
          if not valid_ig or not best: kind='E'
          elif best_gain<=J_TOL: kind='A'
          elif not valid_actor: kind='E'
          elif actor_gain is not None and actor_gain>J_TOL: kind='actor_better'
          elif actor_gain is not None and abs(actor_gain)<=J_TOL: kind='actor_equal'
          else: kind='B_actor_missed_better'
          cat=(r.get('coupling_label') if r.get('event_type')=='MB+PT' else r.get('event_type',r.get('scenario_mode','unknown'))); cat_counts[cat]+=1; action_counts[name(actions[actor])] += 1 if actor in legal else 0; total+=1
          key=(r['scenario_id'],step)
          if key not in done_states:
            sw.writerow({'scenario_id':r['scenario_id'],'event_type':r.get('event_type'),'coupling_label':r.get('coupling_label'),'step':step,'legal_count':len(legal),'ig_action':ig,'actor_action':actor,'actor_error':actor_error,'best_action':best['index'] if best else '','ig_J':igj,'actor_J':actorj,'best_J':best['final_J'] if best else '','actor_gain':actor_gain,'best_gain':best_gain,'selection_regret':regret,'classification':kind,'ig_valid':valid_ig,'actor_valid':valid_actor,'state_seconds':elapsed}); sf.flush()
            for x in results:
              mm=move_meta(x['index'],actions[x['index']]); cw.writerow({'scenario_id':r['scenario_id'],'event_type':r.get('event_type'),'coupling_label':r.get('coupling_label'),'step':step,'legal':True,**mm,'J':x['final_J'],'valid':x['valid'],'truncated':x['truncated'],'feasible':x['feasible'],'schedule_hash':sched_hash(x['final']),'gain_vs_ig':(igj-x['final_J']) if valid_ig and x['valid'] else '','is_ig':x['index']==ig,'is_actor':x['index']==actor,'is_best':bool(best and x['index']==best['index']),'steps_after':x['steps_after'],'first_reward':x['first_reward'],'first_done':x['first_done']})
            cf.flush(); done_states.add(key)
          e.step(ig); step+=1
    finally: sf.close(); cf.close()
    states=[]
    with state_path.open(encoding='utf-8-sig',newline='') as fh: states=list(csv.DictReader(fh))
    def n(pred): return sum(bool(pred(x)) for x in states)
    summary={'schema':'p3_c20_actor_counterfactual_v1','actor_checkpoint_sha256':sha256_file(ACTOR),'decision_cap':DECISION_CAP,'j_tolerance':J_TOL,'states':len(states),'category_counts':dict(cat_counts),'action_counts':dict(action_counts),'errors':errors,'overall':{'no_better':n(lambda x:x['classification']=='A'),'actor_missed_better':n(lambda x:x['classification']=='B_actor_missed_better'),'actor_better':n(lambda x:x['classification']=='actor_better'),'actor_equal':n(lambda x:x['classification']=='actor_equal'),'unreliable':n(lambda x:x['classification']=='E')},'formal_test_accessed':False,'elapsed_seconds':time.perf_counter()-t0}
    (OUT/'counterfactual_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__': main()

