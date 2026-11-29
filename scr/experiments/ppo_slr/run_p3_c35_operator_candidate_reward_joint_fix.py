"""P3-C35: cross-operator ranking, relative-IG reward and short A/B/C run.

The script is intentionally development-only: it reads MK01--MK06 train and
MK07--MK08 dev manifests and never touches MK09--MK10.
"""
from __future__ import annotations
import argparse, copy, json, os, sys, time
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'
sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from run_p3_c11_v1_preservation import scenario, env as mature_env
from gr_p2_smoke_utils import parameter_hash
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
from greedy_residual_hierarchical_policy_network import GreedyResidualHierarchicalPolicyNetwork
from greedy_residual_rank_loss import rank_pretrain_step
from greedy_residual_ppo_trainer import GreedyResidualPPOTrainer
from greedy_candidate_oracle import evaluate_candidate

TRAIN_MANIFEST=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/manifests_v2/p3_c16_train_150_manifest.json'
DEV_MANIFEST=ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json'
START=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_0.pt'
OUT=Path(os.environ.get('P3_TRAINING_OUTPUT_DIR', str(ROOT/'results/p3_c35_operator_candidate_reward_joint_fix')))
CAP=80; ROLLOUT=6; EPOCHS=4

def make_env(scenario_obj, max_steps=CAP, reward_mode='legacy', multi_operation_candidate_mode=False):
    if reward_mode == 'legacy':
        return mature_env(scenario_obj, max_repair_steps=max_steps)
    from local_rescheduling_env import LocalReschedulingEnv
    from composite_disturbance import classify_composite_event
    from interrupted_operation_model import classify_operations_for_breakdown_rescheduling
    from processing_time_disturbance import classify_processing_time_extension
    m=scenario_obj.metadata; ev=copy.deepcopy(m['disturbance_event']); org=copy.deepcopy(m['original_schedule'])
    if ev.get('type')=='machine_breakdown': c=classify_operations_for_breakdown_rescheduling(org,ev,float(ev['start_time']))
    elif ev.get('type')=='processing_time_extension': c=classify_processing_time_extension(org,ev)
    else: c=classify_composite_event(org,ev)
    e=LocalReschedulingEnv(instance=m['instance'],original_schedule=org,disturbance_event=ev,affected_operations=c.get('affected_operations',[]),frozen_operations=c.get('frozen_operations',[]),adjustable_operations=c.get('adjustable_operations',[]),max_repair_steps=max_steps,scenario_id=scenario_obj.scenario_id,candidate_evaluation_mode='immediate_only',candidate_feature_mode='lightweight_v1',dynamic_scope_enabled=True,reward_mode=reward_mode,counterfactual_reward_scale=.25,multi_operation_candidate_mode=multi_operation_candidate_mode); e.reset(); return e

def load_scenarios(path):
    payload=json.loads(path.read_text(encoding='utf-8'))
    return [scenario(row) for row in payload['scenarios']]

def make_policy(seed=735):
    train=load_scenarios(TRAIN_MANIFEST); env=make_env(train[0],max_steps=CAP)
    obs=build_greedy_residual_observation_from_env(env)
    p=GreedyResidualHierarchicalPolicyNetwork(len(obs.global_features),len(obs.operator_features[0]),len(obs.candidate_feature_names),len(obs.gate_features),hidden_dim=64,seed=seed,gate_accept_prior=0.65)
    ck=torch.load(START,map_location='cpu',weights_only=False)['policy_state_dict']; target=p.state_dict(); core={k:v for k,v in ck.items() if k in target and tuple(v.shape)==tuple(target[k].shape)}; p.load_state_dict(core,strict=True)
    for name,param in p.named_parameters():
        if name.startswith(('global_encoder','gate_scorer')): param.requires_grad=False
    return p

def action_pair(obs, env):
    cands=env.get_candidate_actions(); ig=int(obs.greedy_flat_action_index); rows=[]
    ig_metrics,_,ig_error=evaluate_candidate(env.context,cands[ig],env.objective_weights)
    if ig_error or ig_metrics is None: return None
    ig_J=float(ig_metrics.get('J',1e9)); EPS=1e-9
    for flat,move in enumerate(cands):
        if flat==ig or not obs.original_flat_action_mask[flat] or flat>=len(cands): continue
        try:
            op,cid=obs.action_view.original_view.from_flat_index(flat)
            metrics,_,err=evaluate_candidate(env.context,move,env.objective_weights)
            if err or metrics is None: continue
            j=float(metrics.get('J',1e9)); label='beneficial' if j < ig_J-EPS else ('harmful' if j > ig_J+EPS else 'equal'); rows.append((j,op,cid,flat,label,move.action_type,int(move.target_machine)))
        except Exception: continue
    if len(rows)<2: return None
    rows.sort(key=lambda x:x[0]); beneficial=[r for r in rows if r[4]=='beneficial']; harmful_or_equal=[r for r in rows if r[4] in ('harmful','equal')]
    if beneficial and harmful_or_equal:
        best=min(beneficial,key=lambda x:x[0]); worst=max(harmful_or_equal,key=lambda x:x[0])
    else:
        # Residual-internal ranking is valid even when all candidates are on one side of IG.
        best,worst=rows[0],rows[-1]
        if best[0] >= worst[0]-EPS: return None
    return (copy.deepcopy(obs),int(best[1]),int(best[2]),int(worst[1]),int(worst[2]),1.0, best[0], worst[0], ig_J, best[4], worst[4], best[5], best[6], worst[5], worst[6])

def collect_rank_pairs(scenarios, max_events=16):
    pairs=[]; meta=[]
    for scenario in scenarios[:max_events]:
        env=make_env(scenario,max_steps=CAP)
        for phase in range(3):
            obs=build_greedy_residual_observation_from_env(env)
            pair=action_pair(obs,env)
            if pair:
                pairs.append(pair[:6]); meta.append({'scenario_id':scenario.scenario_id,'state_step':phase,'ig_J':pair[8],'best_J':pair[6],'worst_J':pair[7],'best_label':pair[9],'worst_label':pair[10],'best_operator_id':pair[1],'best_candidate_id':pair[2],'best_action_type':pair[11],'best_target_machine':pair[12],'worst_operator_id':pair[3],'worst_candidate_id':pair[4],'worst_action_type':pair[13],'worst_target_machine':pair[14]})
            if env.done: break
            env.step(obs.greedy_flat_action_index)
    return pairs,meta

def pretrain(policy,pairs,epochs=20,lr=1e-3):
    opt=torch.optim.Adam([p for p in policy.parameters() if p.requires_grad],lr=lr); rows=[]
    for epoch in range(int(epochs)):
        row=rank_pretrain_step(policy,opt,pairs); row['epoch']=epoch; rows.append(row)
    return rows

def frozen_snapshot(policy):
    return {n:p.detach().clone() for n,p in policy.named_parameters() if n.startswith(('global_encoder','gate_scorer'))}

def frozen_delta(policy,before):
    return max((float(torch.max(torch.abs(p.detach()-before[n])).item()) for n,p in policy.named_parameters() if n in before), default=0.0)

def evaluate(policy,scenarios,label):
    rows=[]
    for scenario in scenarios:
        env=make_env(scenario,max_steps=CAP)
        actions=[]; t0=time.perf_counter()
        while not env.done and env.step_count<CAP:
            obs=build_greedy_residual_observation_from_env(env)
            decision=policy.forward_observation(obs,deterministic=True,forced_gate_id=INTERVENE if any(obs.residual_flat_action_mask) else None)
            actions.append({'step':env.step_count,'operator':decision.selected_operator_name,'candidate':decision.candidate_id,'flat':decision.flat_action_index,'ig':obs.greedy_flat_action_index})
            env.step(int(decision.flat_action_index))
        final=env.final_result(); rows.append({'model':label,'scenario_id':scenario.scenario_id,'scenario_mode':scenario.metadata.get('scenario_mode',scenario.metadata.get('mode','')),'J':final.get('final_J',final.get('J')),'feasible':bool(final.get('feasible')),'truncated':bool(final.get('truncated')),'steps':env.step_count,'runtime_seconds':time.perf_counter()-t0,'interventions':sum(int(x['flat']!=x['ig']) for x in actions),'actions':actions})
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--updates',type=int,default=30); ap.add_argument('--rank-epochs',type=int,default=20); ap.add_argument('--dev-limit',type=int,default=None); ap.add_argument('--train-limit',type=int,default=24); ap.add_argument('--rank-events',type=int,default=16); args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); train=load_scenarios(TRAIN_MANIFEST); dev=load_scenarios(DEV_MANIFEST)
    pairs,meta=collect_rank_pairs(train, max_events=min(int(args.rank_events),len(train))); common={'formal_test_accessed':False,'start_checkpoint':str(START),'start_hash':parameter_hash(make_policy()),'rank_pair_count':len(pairs),'rank_parent_count':len(set(x['scenario_id'] for x in meta)),'rank_events_requested':int(args.rank_events)}
    all_eval=[]; train_logs={}; pretrain_logs={}
    for label,reward_mode,do_rank in [('A_legacy','legacy',False),('B_rank_legacy','legacy',True),('C_rank_relative_ig','relative_ig_quality_reward_v2',True)]:
        p=make_policy(seed=735); pre=[]
        frozen_before=frozen_snapshot(p)
        if do_rank: pre=pretrain(p,pairs,args.rank_epochs); pretrain_logs[label]=pre
        trainer=GreedyResidualPPOTrainer(p,train[:int(args.train_limit)],{'seed':735,'learning_rate':1e-4,'rollout_steps':ROLLOUT,'ppo_epochs':EPOCHS,'clip_range':0.2,'value_coefficient':0.5,'entropy_coefficient':0.01,'gamma':0.99,'gae_lambda':0.95,'max_grad_norm':0.5,'max_episode_steps':CAP,'forced_gate_id':INTERVENE,'reward_mode':reward_mode,'counterfactual_reward_scale':0.25,'environment_factory':make_env,'rank_pairs':pairs if do_rank else [],'rank_metadata':meta if do_rank else [],'rank_loss_coefficient':0.1 if do_rank else 0.0})
        logs=[]; start=time.perf_counter()
        for u in range(1,int(args.updates)+1):
            logs.append(trainer.run_update(u)['update_row'])
        ck=OUT/f'{label}_update_{args.updates}.pt'; torch.save({'policy_state_dict':p.state_dict(),'label':label,'updates':args.updates,'reward_mode':reward_mode,'rank_pair_count':len(pairs)},ck)
        train_logs[label]={'updates':args.updates,'elapsed_seconds':time.perf_counter()-start,'checkpoint':str(ck),'checkpoint_hash':parameter_hash(p),'rows':logs,'frozen_parameter_max_abs_delta':frozen_delta(p,frozen_before)}
        all_eval.extend(evaluate(p,dev if args.dev_limit is None else dev[:int(args.dev_limit)],label))
    (OUT/'rank_pairs_meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'training_logs.json').write_text(json.dumps(train_logs,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    (OUT/'pretraining_logs.json').write_text(json.dumps(pretrain_logs,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    (OUT/'dev_results.json').write_text(json.dumps(all_eval,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps({**common,'updates':args.updates,'models':list(train_logs),'dev_count':len(all_eval)},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({**common,'updates':args.updates,'dev_count':len(all_eval)},ensure_ascii=False))
if __name__=='__main__': main()

