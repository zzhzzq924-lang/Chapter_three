"""P3-C18: fixed-dev comparison of IG, Actor-only, and complete GR-HM-PPO."""
from __future__ import annotations
import csv,json,pickle,statistics,sys
from collections import defaultdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_hierarchical_policy_network import GreedyResidualHierarchicalPolicyNetwork
from risk_aware_tree_gate_policy import RiskAwareTreeGatePolicy
from run_p3_c11_v1_preservation import env,scenario
from run_p3_c14_mature_restoration import load_complete_policy,run_episode,sha256_file
BASE=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo'; DEV=ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json'; ACTOR=BASE/'actor_training_600/seed_0/checkpoints/policy_update_600.pt'; GATE=ROOT/'results/p3_c18_mature_composite_restoration/risk_gate_v2_p3_c18_grouped_oof.pkl'; PROPOSAL=ROOT/'results/p3_c18_mature_composite_restoration/proposal_actor_ppo_residual.pt'; OUT=ROOT/'results/p3_c18_mature_composite_restoration/dev_evaluation'; CONFIG=ROOT/'configs/gr_hm_ppo_complete_training_matrix.json'
def cat(r): return r.get('scenario_mode') if r.get('scenario_mode')!='MB+PT' else r.get('coupling_label')
def build_gate(full,obs):
    ck=pickle.load(GATE.open('rb')); expected=sha256_file(PROPOSAL); actual=str(ck.get('proposal_actor_checkpoint_sha256'))
    if expected.lower()!=actual.lower(): raise RuntimeError(f'proposal Actor hash mismatch: expected={actual} actual={expected}')
    src=full.state_dict(); g=RiskAwareTreeGatePolicy(len(obs.global_features),len(obs.operator_features[0]),len(obs.candidate_feature_names),len(obs.gate_features),hidden_dim=64,seed=0,gate_accept_prior=.7); target=g.state_dict(); g.load_state_dict({k:src[k] for k in target if k in src and tuple(src[k].shape)==tuple(target[k].shape)},strict=False); g.configure_risk_gate(ck,expected); return g
def stat(x):
    traces=[t for z in x for t in z.get('trace',[])]; proposal=sum(bool(t.get('proposal_differs_from_ig',False)) for t in traces); accepted=sum(bool(t.get('gate_id')==1 and t.get('executed_differs_from_ig',False)) for t in traces); rejected=sum(bool(t.get('gate_id')==0 and t.get('proposal_differs_from_ig',False)) for t in traces); return proposal,accepted,rejected
def main():
    OUT.mkdir(parents=True,exist_ok=True); cfg=json.loads(CONFIG.read_text(encoding='utf-8')); rows=json.loads(DEV.read_text(encoding='utf-8'))['scenarios']; obs=build_greedy_residual_observation_from_env(env(scenario(rows[0]))); full,*_=load_complete_policy(0,obs,cfg); full.load_state_dict(torch.load(ACTOR,map_location='cpu',weights_only=False)['policy_state_dict'],strict=True); full.eval(); gate=build_gate(full,obs)
    results=[]
    for r in rows:
      for policy,protocol,name in ((None,'ig','IG'),(full,'actor_only','Actor-only'),(gate,'formal_risk_gate','P3-C18_full_GR-HM-PPO')):
        z=run_episode(r,policy,protocol); z.update(model=name,category=cat(r),scenario_mode=r.get('scenario_mode')); results.append(z)
    base={z['scenario_id']:float(z['final_J']) for z in results if z['model']=='IG'}
    for z in results:z['delta_J_vs_IG']=float(z['final_J'])-base[z['scenario_id']]
    grouped=defaultdict(list)
    for z in results:grouped[(z['category'],z['model'])].append(z)
    summary=[]
    for (c,m),v in sorted(grouped.items()):
      p,a,r=stat(v); summary.append({'category':c,'model':m,'n':len(v),'mean_J':statistics.mean(float(z['final_J']) for z in v),'std_J':statistics.pstdev(float(z['final_J']) for z in v),'mean_delta_J_vs_IG':statistics.mean(z['delta_J_vs_IG'] for z in v),'improved':sum(z['delta_J_vs_IG']<0 for z in v),'tied':sum(abs(z['delta_J_vs_IG'])<1e-12 for z in v),'worsened':sum(z['delta_J_vs_IG']>0 for z in v),'feasible_rate':sum(bool(z['feasible']) for z in v)/len(v),'truncated':sum(bool(z['truncated']) for z in v),'legal_different_proposals':p,'gate_accepts':a,'gate_rejects':r,'acceptance_rate':a/max(p,1),'harmful_acceptance_rate':sum(z['delta_J_vs_IG']>0 for z in v)/max(a,1) if m.startswith('P3-C18') else None})
    payload={'formal_test_accessed':False,'actor_checkpoint':str(ACTOR),'actor_sha256':sha256_file(ACTOR),'proposal_actor':str(PROPOSAL),'proposal_actor_sha256':sha256_file(PROPOSAL),'gate_checkpoint':str(GATE),'gate_sha256':sha256_file(GATE),'results':results,'summary':summary,'category_counts':{c:sum(cat(r)==c for r in rows) for c in ('MB-only','PT-only','composite-independent','composite-coupled')}}
    (OUT/'dev_raw_results.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8');
    with (OUT/'dev_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print(json.dumps({'status':'P3_C18_DEV_COMPLETE','episodes':len(results),'formal_test_accessed':False},ensure_ascii=False))
if __name__=='__main__':main()

