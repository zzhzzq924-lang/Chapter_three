"""P3-C17: full formal Gate evaluation on the frozen MK07/MK08 dev manifest."""
from __future__ import annotations
import csv,json,pickle,statistics,sys
from collections import defaultdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from greedy_residual_observation import build_greedy_residual_observation_from_env
from risk_aware_tree_gate_policy import RiskAwareTreeGatePolicy
from run_p3_c11_v1_preservation import env,scenario
from run_p3_c14_mature_restoration import load_complete_policy,run_episode,sha256_file
from greedy_residual_hierarchical_policy_network import GreedyResidualHierarchicalPolicyNetwork
BASE=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo'; DEV=ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json'; ACTOR=BASE/'actor_training_600/seed_0/checkpoints/policy_update_600.pt'; GATE=ROOT/'results/p3_c17_mature_gate_reuse/risk_gate_v2_p3_c17_seed0.pkl'; OUT=ROOT/'results/p3_c17_mature_gate_reuse/dev_evaluation'; CONFIG=ROOT/'configs/gr_hm_ppo_complete_training_matrix.json'
def cat(r): return r.get('scenario_mode') if r.get('scenario_mode')!='MB+PT' else r.get('coupling_label')
def build_gate(full,obs):
    ck=pickle.load(GATE.open('rb')); g=RiskAwareTreeGatePolicy(len(obs.global_features),len(obs.operator_features[0]),len(obs.candidate_feature_names),len(obs.gate_features),hidden_dim=64,seed=0,gate_accept_prior=.7)
    target=g.state_dict(); src=full.state_dict(); g.load_state_dict({k:src[k] for k in target if k in src and tuple(src[k].shape)==tuple(target[k].shape)},strict=False)
    export=OUT/'proposal_actor_ppo_residual.pt'; bare=GreedyResidualHierarchicalPolicyNetwork(len(obs.global_features),len(obs.operator_features[0]),len(obs.candidate_feature_names),len(obs.gate_features),hidden_dim=64,seed=0,gate_accept_prior=.7); bare.load_state_dict({k:src[k] for k in bare.state_dict()},strict=True); torch.save({'policy_state_dict':bare.state_dict()},export)
    actual=sha256_file(export); expected=str(ck.get('proposal_actor_checkpoint_sha256'))
    if expected.lower()!=actual.lower(): raise RuntimeError(f'Gate/Actor binding mismatch; refusing checkpoint rewrite: expected={expected} actual={actual}')
    g.configure_risk_gate(ck, actual); return g
def main():
    OUT.mkdir(parents=True,exist_ok=True); cfg=json.loads(CONFIG.read_text(encoding='utf-8')); rows=json.loads(DEV.read_text(encoding='utf-8'))['scenarios']; obs=build_greedy_residual_observation_from_env(env(scenario(rows[0]))); full,*_=load_complete_policy(0,obs,cfg); full.load_state_dict(torch.load(ACTOR,map_location='cpu',weights_only=False)['policy_state_dict'],strict=True); full.eval(); gate=build_gate(full,obs)
    results=[]
    for r in rows:
        z=run_episode(r,gate,'formal_risk_gate'); z.update(model='P3-C17_full_GR-HM-PPO',category=cat(r)); results.append(z)
    ig=[]
    for r in rows:
        z=run_episode(r,None,'ig'); z.update(model='IG',category=cat(r)); ig.append(z); results.append(z)
    base={r['scenario_id']:float(r['final_J']) for r in ig}
    for r in results:r['delta_J_vs_IG']=float(r['final_J'])-base[r['scenario_id']]
    grouped=defaultdict(list)
    for r in results:grouped[(r['category'],r['model'])].append(r)
    summary=[]
    for (c,m),v in sorted(grouped.items()):
        traces=[t for x in v for t in x.get('trace',[])]
        proposed=sum(t.get('proposal_action') is not None for t in traces); accepted=sum(t.get('gate_id')==1 and t.get('executed_differs_from_ig') for t in traces); beneficial=sum(t.get('executed_differs_from_ig') and t.get('delta_J_vs_IG',0)<0 for t in traces)
        summary.append({'category':c,'model':m,'n':len(v),'mean_J':statistics.mean(float(x['final_J']) for x in v),'mean_delta_J_vs_IG':statistics.mean(x['delta_J_vs_IG'] for x in v),'improved':sum(x['delta_J_vs_IG']<0 for x in v),'tied':sum(abs(x['delta_J_vs_IG'])<1e-12 for x in v),'worsened':sum(x['delta_J_vs_IG']>0 for x in v),'feasible_rate':sum(bool(x['feasible']) for x in v)/len(v),'truncated':sum(bool(x['truncated']) for x in v),'proposal_steps':proposed,'accepted_residual_steps':accepted,'acceptance_rate':accepted/max(proposed,1)})
    payload={'formal_test_accessed':False,'actor_checkpoint':str(ACTOR),'actor_sha256':sha256_file(ACTOR),'gate_checkpoint':str(GATE),'gate_sha256':sha256_file(GATE),'results':results,'summary':summary,'category_counts':{c:sum(cat(r)==c for r in rows) for c in ('MB-only','PT-only','composite-independent','composite-coupled')}}
    (OUT/'dev_results.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8');
    if summary:
      with (OUT/'dev_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print(json.dumps({'status':'P3_C17_DEV_COMPLETE','episodes':len(results),'formal_test_accessed':False},ensure_ascii=False))
if __name__=='__main__':main()

