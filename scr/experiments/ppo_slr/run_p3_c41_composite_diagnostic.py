"""C41 composite MB+PT action-level diagnosis (development only)."""
import copy, hashlib, json, sys, time
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'scr/experiments/ppo_slr'
sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_hierarchical_policy_network_v2 import GreedyResidualHierarchicalPolicyNetworkV2
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_candidate_oracle import evaluate_candidate
from greedy_residual_action_space import INTERVENE

OUT=ROOT/'results/p3_c41_effective_learning'; OUT.mkdir(parents=True,exist_ok=True)
MAX_STEPS=80

def load_v2():
    tr=pipe.load_scenarios(pipe.TRAIN_MANIFEST); e=pipe.make_env(tr[0]); o=build_greedy_residual_observation_from_env(e)
    p=GreedyResidualHierarchicalPolicyNetworkV2(len(o.global_features),len(o.operator_features[0]),len(o.candidate_feature_names),len(o.gate_features),hidden_dim=64,seed=735,gate_accept_prior=.65)
    p.load_state_dict(torch.load(OUT/'D_V2_corrected.pt',map_location='cpu',weights_only=False)['policy_state_dict'])
    h=hashlib.sha256()
    for k,v in sorted(p.state_dict().items()): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return p,h.hexdigest()

def action_debug(m):
    return {'action_type':m.action_type,'operation_id':m.operation_id,'original_machine':m.original_machine,
            'target_machine':m.target_machine,'insertion_start':m.insertion_start,'insertion_end':m.insertion_end}

def fixed_ig_continuation(base, first_idx):
    e=copy.deepcopy(base); actions=[]; errors=[]
    try:
        e.step(int(first_idx)); actions.append(int(first_idx))
        while not e.done and e.step_count < MAX_STEPS:
            o=build_greedy_residual_observation_from_env(e); idx=int(o.greedy_flat_action_index)
            e.step(idx); actions.append(idx)
        f=e.final_result()
        return {'J':f.get('final_J',f.get('J')),'feasible':bool(f.get('feasible')),'done':bool(e.done),
                'truncated':bool(f.get('truncated')),'steps':e.step_count,'stop_reason':f.get('stop_reason'),
                'remaining_decision_ops':f.get('remaining_ops'),'remaining_completion_ops':f.get('remaining_completion_ops'),
                'actions':actions,'errors':errors}
    except Exception as exc:
        errors.append(repr(exc)); return {'J':None,'feasible':False,'done':False,'truncated':False,'steps':e.step_count,'stop_reason':'exception','actions':actions,'errors':errors}

def main():
    scenarios=[s for s in pipe.load_scenarios(pipe.DEV_MANIFEST) if s.metadata.get('scenario_mode', s.metadata.get('row',{}).get('scenario_mode'))=='MB+PT']
    p,ph=load_v2(); out=OUT/'composite_action_diagnostics.jsonl'; existing={}
    if out.exists():
        for line in out.read_text(encoding='utf-8').splitlines():
            try:
                x=json.loads(line); existing[(x['scenario_id'],x['state_step'])]=x
            except Exception: pass
    for sc in scenarios:
        e=pipe.make_env(sc,max_steps=MAX_STEPS); actual=[]; t0=time.perf_counter()
        while not e.done and e.step_count<MAX_STEPS:
            step=e.step_count; o=build_greedy_residual_observation_from_env(e); cands=e.get_candidate_actions()
            ig=int(o.greedy_flat_action_index)
            d=p.forward_observation(o,deterministic=True,forced_gate_id=INTERVENE if any(o.residual_flat_action_mask) else None)
            v2=int(d.flat_action_index)
            remaining_before=len(e.context.remaining_keys) if e.context is not None else None
            actual.append({'step':step,'ig_index':ig,'v2_index':v2,'v2_operator':d.selected_operator_name,'v2_candidate':d.candidate_id,
                           'remaining_before':remaining_before})
            if v2!=ig and (sc.scenario_id,step) not in existing:
                rows=[]
                for idx,m in enumerate(cands):
                    if idx>=len(o.residual_flat_action_mask) or not o.residual_flat_action_mask[idx]: continue
                    metrics,_,err=evaluate_candidate(e.context,m,e.objective_weights)
                    rows.append({'index':idx,**action_debug(m),'J':None if metrics is None else float(metrics.get('J')),'feasible':err is None and metrics is not None,'error':err})
                valid=[r for r in rows if r['feasible'] and r['J'] is not None]
                best=min(valid,key=lambda r:r['J']) if valid else None
                branch_a=fixed_ig_continuation(e,ig)
                branch_b=fixed_ig_continuation(e,v2)
                branch_c=fixed_ig_continuation(e,best['index']) if best else None
                rec={'scenario_id':sc.scenario_id,'scenario_mode':'MB+PT','coupling_label':sc.metadata.get('row',{}).get('coupling_label'),
                     'model':'V2_corrected','checkpoint_hash':ph,'max_steps':MAX_STEPS,'state_step':step,
                     'ig_action':action_debug(cands[ig]),'v2_action':action_debug(cands[v2]),'candidate_rows':rows,'best_candidate':best,
                     'fixed_ig_continuation':branch_a,'fixed_v2_continuation':branch_b,'fixed_best_continuation':branch_c,
                     'actual_v2_remaining_before':remaining_before}
                with out.open('a',encoding='utf-8') as f: f.write(json.dumps(rec,ensure_ascii=False)+'\n'); f.flush()
                existing[(sc.scenario_id,step)]=rec
            try: e.step(v2)
            except Exception as exc: actual.append({'step':step,'error':repr(exc)}); break
        final=e.final_result()
        summary={'scenario_id':sc.scenario_id,'scenario_mode':'MB+PT','coupling_label':sc.metadata.get('row',{}).get('coupling_label'),
                 'model':'V2_corrected','checkpoint_hash':ph,'max_steps':MAX_STEPS,'J':final.get('final_J',final.get('J')),
                 'feasible':bool(final.get('feasible')),'done':bool(e.done),'truncated':bool(final.get('truncated')),
                 'repair_complete':bool(final.get('repair_complete')),'stop_reason':final.get('stop_reason'),'steps':e.step_count,
                 'remaining_decision_ops':final.get('remaining_ops'),'remaining_completion_ops':final.get('remaining_completion_ops'),
                 'actual_actions':actual,'runtime_seconds':time.perf_counter()-t0}
        with (OUT/'composite_action_episode_summaries.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(summary,ensure_ascii=False)+'\n'); f.flush()
    count=sum(1 for _ in out.open(encoding='utf-8')) if out.exists() else 0
    print(json.dumps({'formal_test_accessed':False,'scenario_count':len(scenarios),'diagnostic_records':count},ensure_ascii=False))

if __name__=='__main__': main()

