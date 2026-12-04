"""C41 V2 Actor-only versus independent relative-IG acceptance gate."""
import argparse, hashlib, json, sys, time, traceback
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'
sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_hierarchical_policy_network_v2 import GreedyResidualHierarchicalPolicyNetworkV2
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
from relative_ig_acceptance_gate import RelativeIGAcceptanceGate, load_frozen_thresholds

OUT=ROOT/'results/p3_c41_effective_learning'; OUT.mkdir(parents=True,exist_ok=True)

def load_v2():
    tr=pipe.load_scenarios(pipe.TRAIN_MANIFEST); e=pipe.make_env(tr[0]); o=build_greedy_residual_observation_from_env(e)
    p=GreedyResidualHierarchicalPolicyNetworkV2(len(o.global_features),len(o.operator_features[0]),len(o.candidate_feature_names),len(o.gate_features),hidden_dim=64,seed=735,gate_accept_prior=.65)
    p.load_state_dict(torch.load(OUT/'D_V2_corrected.pt',map_location='cpu',weights_only=False)['policy_state_dict'])
    h=hashlib.sha256()
    for k,v in sorted(p.state_dict().items()): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return p,h.hexdigest()

def normalize_labels(sc):
    sid=sc.scenario_id; row=sc.metadata.get('row',{})
    if sid.endswith('_MB_only'): return 'MB-only','MB','single-mb'
    if sid.endswith('_PT_only'): return 'PT-only','PT','single-pt'
    return 'MB+PT','MB+PT',row.get('coupling_label','composite-coupled')

def run_one(sc, mode, actor, actor_hash, max_steps, epsilon, gate_mode='G0', gain_threshold=None):
    env=pipe.make_env(sc,max_steps=max_steps); gate=RelativeIGAcceptanceGate(epsilon=epsilon,max_steps=max_steps,mode=gate_mode,gain_threshold=gain_threshold)
    actions=[]; gate_logs=[]; t0=time.perf_counter()
    while not env.done and env.step_count<max_steps:
        obs=build_greedy_residual_observation_from_env(env); ig=int(obs.greedy_flat_action_index)
        if mode=='IG':
            proposal=ig; decision={'accept':False,'executed_action':ig,'reason':'ig_baseline','predicted_gain':None,'evaluation_time':0.0}
        else:
            out=actor.forward_observation(obs,deterministic=True,forced_gate_id=INTERVENE if any(obs.residual_flat_action_mask) else None)
            proposal=int(out.flat_action_index)
            if mode=='actor_only':
                decision={'accept':False,'executed_action':proposal,'reason':'actor_only','predicted_gain':None,'evaluation_time':0.0}
            else:
                decision=gate.decide(env,ig,proposal)
        actions.append({'step':env.step_count,'ig_action':ig,'proposal_action':proposal,'executed_action':int(decision['executed_action']),
                        'proposal_differs_from_ig':proposal!=ig,'accepted':bool(decision.get('accept',False)),
                        'reason':decision.get('reason'),'predicted_gain':decision.get('predicted_gain'),
                        'evaluation_time':decision.get('evaluation_time',0.0),'extra_branch_steps':decision.get('extra_branch_steps',0),
                        'cache_hits':decision.get('cache_hits',0),'equivalence_shortcuts':decision.get('equivalence_shortcuts',0)})
        if mode=='gated': gate_logs.append(decision)
        env.step(int(decision['executed_action']))
    final=env.final_result(); sm,et,cl=normalize_labels(sc)
    return {'model':mode,'checkpoint_hash':actor_hash if mode!='IG' else 'ig','scenario_id':sc.scenario_id,
            'scenario_mode':sm,'event_type':et,'coupling_label':cl,'max_steps':max_steps,'epsilon':epsilon,
            'J':final.get('final_J',final.get('J')),'feasible':bool(final.get('feasible')),'done':bool(env.done),
            'truncated':bool(final.get('truncated')),'repair_complete':bool(final.get('repair_complete')),
            'stop_reason':final.get('stop_reason'),'steps':env.step_count,'remaining_decision_ops':final.get('remaining_ops'),
            'remaining_completion_ops':final.get('remaining_completion_ops'),'finalization_mode':final.get('finalization_mode'),
            'final_feasible_by_constraints':bool(final.get('final_feasible_by_constraints')),
            'proposal_count':sum(x['proposal_differs_from_ig'] for x in actions),'accepted_count':sum(x['accepted'] for x in actions),
            'rejected_count':sum(x['proposal_differs_from_ig'] and not x['accepted'] for x in actions),
            'gate_time_seconds':sum(x['evaluation_time'] for x in actions),'extra_branch_steps':sum(x['extra_branch_steps'] for x in actions),
            'equivalence_shortcut_count':sum(x.get('reason')=='reject_equivalent_next_state' for x in actions),
            'branch_cache_hit_count':sum(int(x.get('cache_hits',0) or 0) for x in gate_logs),
            'runtime_seconds':time.perf_counter()-t0,'actions':actions,'gate_logs':gate_logs,'gate_mode':gate_mode,'gain_threshold':gain_threshold}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--max-steps',type=int,default=80); ap.add_argument('--epsilon',type=float,default=1e-6); ap.add_argument('--limit',type=int,default=None); ap.add_argument('--gate-mode',choices=['G0','G1','G2','G3'],default='G0'); ap.add_argument('--gain-threshold',type=float,default=None); ap.add_argument('--calibration-file',type=str,default=None); args=ap.parse_args()
    scenarios=pipe.load_scenarios(pipe.DEV_MANIFEST); scenarios=scenarios if args.limit is None else scenarios[:args.limit]
    actor,ah=load_v2()
    if args.gate_mode in {'G2','G3'}:
        if not args.calibration_file:
            raise ValueError('--calibration-file is required for G2/G3')
        frozen=load_frozen_thresholds(args.calibration_file, ah, args.gate_mode)
        if args.gain_threshold is not None and abs(float(args.gain_threshold)-frozen['threshold'])>1e-12:
            raise ValueError('explicit gain threshold does not match frozen calibration')
        args.gain_threshold=frozen['threshold']
    out=OUT/f'relative_gate_evaluation_{args.gate_mode}_max{args.max_steps}.jsonl'; existing={}
    if out.exists():
        for line in out.read_text(encoding='utf-8').splitlines():
            try:
                x=json.loads(line); existing[(x['model'],x['scenario_id'],x.get('checkpoint_hash'),x.get('max_steps'),x.get('epsilon'),x.get('gate_mode'),x.get('gain_threshold'))]=x
            except Exception: pass
    for mode in ('IG','actor_only','gated'):
        for i,sc in enumerate(scenarios,1):
            key=(mode,sc.scenario_id,ah if mode!='IG' else 'ig',args.max_steps,args.epsilon,args.gate_mode,args.gain_threshold)
            if key in existing: continue
            try: row=run_one(sc,mode,actor,ah,args.max_steps,args.epsilon,args.gate_mode,args.gain_threshold)
            except Exception: row={'model':mode,'scenario_id':sc.scenario_id,'checkpoint_hash':ah if mode!='IG' else 'ig','max_steps':args.max_steps,'epsilon':args.epsilon,'error':traceback.format_exc()}
            with out.open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
            (OUT/f'relative_gate_heartbeat_{args.gate_mode}_max{args.max_steps}.json').write_text(json.dumps({'model':mode,'scenario_index':i,'scenario_count':len(scenarios),'last_scenario':sc.scenario_id,'checkpoint_hash':ah,'gate_mode':args.gate_mode},ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'formal_test_accessed':False,'max_steps':args.max_steps,'epsilon':args.epsilon,'gate_mode':args.gate_mode,'scenario_count':len(scenarios),'records':sum(1 for _ in out.open(encoding='utf-8')),'checkpoint_hash':ah},ensure_ascii=False))

if __name__=='__main__': main()

