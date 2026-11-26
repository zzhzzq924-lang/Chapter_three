"""P3-C18: grouped-OOF calibration and mature-style composite Gate retraining."""
from __future__ import annotations
import hashlib, json, pickle, sys
from pathlib import Path
import numpy as np, torch
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import StratifiedGroupKFold
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_hierarchical_policy_network import GreedyResidualHierarchicalPolicyNetwork
from run_p3_c11_v1_preservation import env,scenario
from run_p3_c14_mature_restoration import load_complete_policy,sha256_file
BASE=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo'; SAMPLE=ROOT/'results/p3_c17_mature_gate_reuse/full_decision_samples.jsonl'; OUT=ROOT/'results/p3_c18_mature_composite_restoration'; CONFIG=ROOT/'configs/gr_hm_ppo_complete_training_matrix.json'; ACTOR=BASE/'actor_training_600/seed_0/checkpoints/policy_update_600.pt'; MANIFEST=BASE/'manifests_v2/p3_c16_train_150_manifest.json'
def export_actor(full,obs,path):
    bare=GreedyResidualHierarchicalPolicyNetwork(len(obs.global_features),len(obs.operator_features[0]),len(obs.candidate_feature_names),len(obs.gate_features),hidden_dim=64,seed=0,gate_accept_prior=.7)
    src=full.state_dict(); bare.load_state_dict({k:src[k] for k in bare.state_dict()},strict=True)
    torch.save({'policy_state_dict':bare.state_dict(),'source_checkpoint':str(ACTOR),'source_checkpoint_sha256':sha256_file(ACTOR),'parameter_equivalence':'strict_state_dict_copy'},path)
    return sha256_file(path)
def fit(X,yb,yh,g,seed):
    common={'n_estimators':200,'max_features':'sqrt','min_samples_leaf':2,'n_jobs':1}
    bc=ExtraTreesClassifier(**common,class_weight='balanced',random_state=seed); hc=ExtraTreesClassifier(**common,class_weight='balanced',random_state=seed+10000); rg=ExtraTreesRegressor(**common,random_state=seed+20000)
    bc.fit(X,yb); hc.fit(X,yh); rg.fit(X,g); return {'benefit_classifier':bc,'harm_classifier':hc,'regressor':rg}
def prob(m,X):
    c=list(m.classes_); return m.predict_proba(X)[:,c.index(1)] if 1 in c else np.zeros(len(X))
def main():
    OUT.mkdir(parents=True,exist_ok=True); records=[json.loads(x) for x in SAMPLE.read_text(encoding='utf-8').splitlines() if x.strip()]
    keys=[(r['event_id'],int(r['decision_step'])) for r in records]; dup=len(keys)-len(set(keys)); assert dup==0, f'duplicate decision rows: {dup}'
    invalid=[r for r in records if (not r['ig_feasible']) or (not r['proposal_feasible']) or r['ig_truncated'] or r['proposal_truncated']]
    records=[r for r in records if r not in invalid]
    (OUT/'sampling_validation.json').write_text(json.dumps({'raw_records':len(records)+len(invalid),'usable_records':len(records),'excluded_records':len(invalid),'excluded_reason':'either counterfactual infeasible or truncated','raw_events':len(set(r['event_id'] for r in records+invalid)),'usable_events':len(set(r['event_id'] for r in records)),'formal_test_accessed':False},ensure_ascii=False,indent=2),encoding='utf-8')
    X=np.asarray([r['feature'] for r in records],dtype=np.float32); gains=np.asarray([float(r['gain']) for r in records]); yb=(gains>1e-6).astype(int); yh=(gains<-1e-6).astype(int); labels=np.where(yb==1,1,np.where(yh==1,2,0)); groups=np.asarray([r['event_id'] for r in records])
    assert np.isfinite(X).all() and len(np.unique(groups))<=150
    oof_b=np.full(len(X),np.nan); oof_h=np.full(len(X),np.nan); oof_g=np.full(len(X),np.nan); folds=[]
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=1818)
    for fi,(tr,va) in enumerate(splitter.split(X,labels,groups),1):
        m=fit(X[tr],yb[tr],yh[tr],gains[tr],19000+fi); oof_b[va]=prob(m['benefit_classifier'],X[va]); oof_h[va]=prob(m['harm_classifier'],X[va]); oof_g[va]=m['regressor'].predict(X[va]); folds.append({'fold':fi,'train_rows':int(len(tr)),'valid_rows':int(len(va)),'train_events':int(len(set(groups[tr]))),'valid_events':int(len(set(groups[va])))})
    candidates=[]
    for tb in (.5,.6,.7,.8):
      for th in (.1,.25,.4):
       for tm in (0.0,):
        for tq in (-.005,):
         accept=(oof_b>=tb)&(oof_h<=th)&(oof_g.mean()*0+oof_g>=tm)&(oof_g>=tq)
         n=int(accept.sum()); ben=int(yb[accept].sum()); harm=int(yh[accept].sum()); candidates.append({'tau_b':tb,'tau_h':th,'tau_mean_g':tm,'tau_q_g':tq,'accepted':n,'beneficial':ben,'harmful':harm,'harmful_rate':harm/max(n,1),'gain_sum':float(gains[accept].sum())})
    feasible=[c for c in candidates if c['accepted']>0 and c['harmful']==0]
    rule=sorted(feasible,key=lambda c:(-c['gain_sum'],-c['beneficial'],c['accepted']))[0] if feasible else sorted(candidates,key=lambda c:(c['harmful_rate'],-c['gain_sum']))[0]
    models=[fit(X,yb,yh,gains,27000+i) for i in range(5)]
    probe=json.loads(MANIFEST.read_text(encoding='utf-8'))['scenarios'][0]; obs=build_greedy_residual_observation_from_env(env(scenario(probe))); full,*_=load_complete_policy(0,obs,json.loads(CONFIG.read_text(encoding='utf-8'))); full.load_state_dict(torch.load(ACTOR,map_location='cpu',weights_only=False)['policy_state_dict'],strict=True); full.eval(); proposal_path=OUT/'proposal_actor_ppo_residual.pt'; proposal_hash=export_actor(full,obs,proposal_path)
    ck={'model_type':'extra_trees_benefit_harm_quantile_consensus_v2','feature_version':'p3_c18_mature_grouped_oof_v1','models':models,'selected_rule':rule,'tau_b':rule['tau_b'],'tau_h':rule['tau_h'],'tau_mean_g':rule['tau_mean_g'],'tau_q_g':rule['tau_q_g'],'gain_quantile':.2,'decision_epsilon':1e-6,'ensemble_member_count':5,'consensus_count':5,'proposal_actor_checkpoint':str(proposal_path),'proposal_actor_checkpoint_sha256':proposal_hash,'source_actor_checkpoint':str(ACTOR),'source_actor_checkpoint_sha256':sha256_file(ACTOR),'state_feature_names':[f'global.{n}' for n in obs.feature_names]+[f'gate18.{n}' for n in obs.gate_feature_names],'candidate_feature_names':list(obs.candidate_feature_names),'engineered_feature_count':int(X.shape[1]),'grouped_oof':True,'oof_folds':folds}
    gate_path=OUT/'risk_gate_v2_p3_c18_grouped_oof.pkl'; pickle.dump(ck,gate_path.open('wb'),pickle.HIGHEST_PROTOCOL)
    summary={'raw_records':len(records)+len(invalid),'records':len(records),'excluded_records':len(invalid),'events':int(len(set(groups))),'duplicates':dup,'labels':{'beneficial':int(yb.sum()),'harmful':int(yh.sum()),'equal':int(((yb==0)&(yh==0)).sum())},'grouped_oof_folds':folds,'selected_rule':rule,'oof_gain_sum_at_rule':rule['gain_sum'],'actor_sha256':sha256_file(ACTOR),'proposal_actor_sha256':proposal_hash,'gate_sha256':sha256_file(gate_path),'formal_test_accessed':False}
    (OUT/'grouped_oof_metrics.json').write_text(json.dumps({'summary':summary,'candidates':candidates,'oof_predictions':{'p_beneficial':oof_b.tolist(),'p_harmful':oof_h.tolist(),'predicted_gain':oof_g.tolist()}},ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'model_registry.json').write_text(json.dumps({'actor_checkpoint':str(ACTOR),'actor_sha256':sha256_file(ACTOR),'proposal_actor':str(proposal_path),'proposal_actor_sha256':proposal_hash,'gate_checkpoint':str(gate_path),'gate_sha256':sha256_file(gate_path),'consensus_count':5,'formal_test_accessed':False},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__': main()

