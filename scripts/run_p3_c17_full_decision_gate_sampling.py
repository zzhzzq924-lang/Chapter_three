"""P3-C17: full reachable-state counterfactual sampling and mature-style Gate fit."""
from __future__ import annotations
import copy, hashlib, json, pickle, sys
from pathlib import Path
import numpy as np, torch
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from greedy_residual_action_space import INTERVENE
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_hierarchical_policy_network import GreedyResidualHierarchicalPolicyNetwork
from run_p3_c11_v1_preservation import env, scenario
from run_p3_c14_mature_restoration import load_complete_policy, sha256_file
from run_gr_hm_ppo_ppo_actor_tree_gate_diagnostic import engineer_features
from risk_aware_tree_gate_policy import RiskAwareTreeGatePolicy

BASE=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo'; MANIFEST=BASE/'manifests_v2/p3_c16_train_150_manifest.json'
ACTOR=BASE/'actor_training_600/seed_0/checkpoints/policy_update_600.pt'; OUT=ROOT/'results/p3_c17_mature_gate_reuse'
CONFIG=ROOT/'configs/gr_hm_ppo_complete_training_matrix.json'

def finish(e):
    n=0
    while not e.done and n<60:
        o=build_greedy_residual_observation_from_env(e); e.step(int(o.greedy_flat_action_index)); n+=1
    f=e.final_result(); return float(f['final_J']), bool(f.get('feasible')), bool(f.get('truncated',False))

def proposal(full, o):
    d=full.forward_observation(o, deterministic=True, forced_gate_id=INTERVENE)
    return {'flat_action_index':int(d.flat_action_index),'operator_id':int(d.operator_id),'candidate_id':int(d.candidate_id),
            'operator_probs':torch.as_tensor(d.operator_probs),'candidate_probs':torch.as_tensor(d.candidate_probs),
            'operator_entropy':torch.as_tensor(d.operator_entropy),'candidate_entropy':torch.as_tensor(d.candidate_entropy)}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows=json.loads(MANIFEST.read_text(encoding='utf-8'))['scenarios']; cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
    probe=build_greedy_residual_observation_from_env(env(scenario(rows[0]))); full,*_=load_complete_policy(0,probe,cfg)
    payload=torch.load(ACTOR,map_location='cpu',weights_only=False); full.load_state_dict(payload['policy_state_dict'],strict=True); full.eval()
    gate_base=RiskAwareTreeGatePolicy(len(probe.global_features),len(probe.operator_features[0]),len(probe.candidate_feature_names),len(probe.gate_features),hidden_dim=64,seed=0,gate_accept_prior=.7)
    gate_base.tree_state_feature_names=[f'global.{n}' for n in probe.feature_names]+[f'gate18.{n}' for n in probe.gate_feature_names]; gate_base.tree_candidate_feature_names=list(probe.candidate_feature_names)
    cache=OUT/'full_decision_samples.jsonl'; done_ids=set()
    if cache.exists():
        for line in cache.read_text(encoding='utf-8').splitlines():
            if line.strip(): done_ids.add(json.loads(line)['event_id'])
    mode_counts={}; step_count=0; proposal_count=0
    with cache.open('a',encoding='utf-8') as fh:
      for idx,r in enumerate(rows):
        eid=str(r['scenario_id'])
        if eid in done_ids: continue
        e=env(scenario(r)); step=0; samples=[]
        while not e.done and step<60:
            o=build_greedy_residual_observation_from_env(e)
            legal=bool(o.gate_mask[INTERVENE]) and any(o.residual_flat_action_mask)
            ig=int(o.greedy_flat_action_index)
            if legal:
                p=proposal(full,o); pa=int(p['flat_action_index'])
                if pa!=ig:
                    a=copy.deepcopy(e); b=copy.deepcopy(e); a.step(ig); b.step(pa)
                    jig,fig,tig=finish(a); jp,fpr,tpr=finish(b); gain=jig-jp
                    arrays=gate_base._build_online_arrays(o,p); feat=engineer_features(arrays)[0]
                    if not np.all(np.isfinite(feat)): raise RuntimeError('non-finite Gate feature')
                    label='beneficial' if gain>1e-6 else ('harmful' if gain<-1e-6 else 'equal')
                    rec={'event_id':eid,'scenario_id':eid,'decision_step':step,'category':r.get('scenario_mode'),
                         'feature':feat.tolist(),'ig_J':jig,'proposal_J':jp,'gain':gain,'label':label,
                         'ig_action':ig,'proposal_action':pa,'ig_feasible':fig,'proposal_feasible':fpr,
                         'ig_truncated':tig,'proposal_truncated':tpr,'actor_checkpoint_sha256':sha256_file(ACTOR)}
                    samples.append(rec); proposal_count+=1
            e.step(ig); step+=1; step_count+=1
        for rec in samples: fh.write(json.dumps(rec,ensure_ascii=False)+'\n')
        fh.flush(); done_ids.add(eid); mode_counts[r.get('scenario_mode','unknown')]=mode_counts.get(r.get('scenario_mode','unknown'),0)+len(samples)
        print(json.dumps({'event':eid,'samples':len(samples),'completed':idx+1},ensure_ascii=False),flush=True)
    records=[json.loads(x) for x in cache.read_text(encoding='utf-8').splitlines() if x.strip()]
    X=np.asarray([x['feature'] for x in records],dtype=np.float32); gains=np.asarray([x['gain'] for x in records],dtype=np.float64)
    yb=(gains>1e-6).astype(int); yh=(gains<-1e-6).astype(int)
    if len(X)<10 or len(np.unique(yb))<2 or len(np.unique(yh))<2: raise RuntimeError(f'insufficient labels n={len(X)} benefit={np.unique(yb)} harm={np.unique(yh)}')
    models=[]
    for i in range(5):
        common={'n_estimators':200,'max_features':'sqrt','min_samples_leaf':2,'n_jobs':1}
        bc=ExtraTreesClassifier(**common,class_weight='balanced',random_state=26000+i); hc=ExtraTreesClassifier(**common,class_weight='balanced',random_state=36000+i); rg=ExtraTreesRegressor(**common,random_state=46000+i)
        bc.fit(X,yb); hc.fit(X,yh); rg.fit(X,gains); models.append({'benefit_classifier':bc,'harm_classifier':hc,'regressor':rg})
    ck={'model_type':'extra_trees_benefit_harm_quantile_consensus_v2','feature_version':'p3_c17_mature_engineered_features',
        'models':models,'selected_rule':{'tau_b':.8,'tau_h':.25,'tau_mean_g':0.,'tau_q_g':-.005},'tau_b':.8,'tau_h':.25,'tau_mean_g':0.,'tau_q_g':-.005,'gain_quantile':.2,'decision_epsilon':1e-6,'ensemble_member_count':5,'consensus_count':5,
        'proposal_actor_checkpoint':str(ACTOR),'proposal_actor_checkpoint_sha256':sha256_file(ACTOR),'state_feature_names':gate_base.tree_state_feature_names,'candidate_feature_names':gate_base.tree_candidate_feature_names,'engineered_feature_count':int(X.shape[1]),'state_feature_count':len(gate_base.tree_state_feature_names),'candidate_feature_count':len(gate_base.tree_candidate_feature_names)}
    with (OUT/'risk_gate_v2_p3_c17_seed0.pkl').open('wb') as f: pickle.dump(ck,f,pickle.HIGHEST_PROTOCOL)
    mode_counts={}
    for rec in records:
        k=rec.get('category','unknown'); mode_counts[k]=mode_counts.get(k,0)+1
    summary={'status':'P3_C17_SAMPLED','records':len(records),'events':len(done_ids),'step_count':step_count,'mode_counts':mode_counts,'labels':{'beneficial':int(yb.sum()),'harmful':int(yh.sum()),'equal':int(((yb==0)&(yh==0)).sum())},'gain_mean':float(gains.mean()),'gain_min':float(gains.min()),'gain_max':float(gains.max()),'actor_checkpoint_sha256':sha256_file(ACTOR),'gate_checkpoint_sha256':sha256_file(OUT/'risk_gate_v2_p3_c17_seed0.pkl'),'formal_test_accessed':False}
    (OUT/'sampling_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__': main()

