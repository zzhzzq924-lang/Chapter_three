"""P3-C41: same-state value tables, family-grouped supervision and V1/V2 audit.

This development-only script uses MK01--MK06 training events and MK07--MK08
only for a final fixed development evaluation.  It does not access MK09--MK10.
"""
from __future__ import annotations
import copy, json, random, sys, time
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_hierarchical_policy_network_v2 import GreedyResidualHierarchicalPolicyNetworkV2
from greedy_residual_rank_loss import compute_operator_value_rank_loss, compute_candidate_value_rank_loss, _masked_operator_logprob, _masked_candidate_logprob
from greedy_candidate_oracle import evaluate_candidate
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
OUT=ROOT/'results/p3_c41_effective_learning'; OUT.mkdir(parents=True,exist_ok=True)

def make_v2(seed=735):
    tr=pipe.load_scenarios(pipe.TRAIN_MANIFEST); e=pipe.make_env(tr[0]); o=build_greedy_residual_observation_from_env(e)
    p=GreedyResidualHierarchicalPolicyNetworkV2(len(o.global_features),len(o.operator_features[0]),len(o.candidate_feature_names),len(o.gate_features),hidden_dim=64,seed=seed,gate_accept_prior=.65)
    old=pipe.make_policy(seed); p.load_state_dict(old.state_dict(),strict=False)
    return p

def score_pair(p,pair,kind):
    obs,bop,bcan,hop,hcan,w=pair
    if kind=='op': return float(_masked_operator_logprob(p,obs,bop,bcan).detach()),float(_masked_operator_logprob(p,obs,hop,hcan).detach())
    return float(_masked_candidate_logprob(p,obs,bop,bcan).detach()),float(_masked_candidate_logprob(p,obs,hop,hcan).detach())

def metrics(p,pairs,kind):
    vals=[]; ok=0
    for pair in pairs:
        a,b=score_pair(p,pair,kind); vals.append(a-b); ok+=int(a>b)
    return {'count':len(vals),'accuracy':ok/len(vals) if vals else None,'mean_margin':sum(vals)/len(vals) if vals else None}

def collect_value_tables(scenarios,max_events=150):
    op_pairs=[]; cand_pairs=[]; tables=[]; family_map={}
    for sc in scenarios[:max_events]:
        # Explicitly generated variants share parent_composite_id.  A scenario
        # without that field has no recorded derivation family, so its complete
        # scenario_id is the conservative group key (never merge unrelated
        # MB-only events by base instance/source index alone).
        fam=(sc.metadata.get('parent_composite_id')
             or sc.metadata.get('row',{}).get('parent_composite_id')
             or sc.scenario_id)
        family_map[sc.scenario_id]=fam
        env=pipe.make_env(sc,max_steps=80)
        for phase in range(3):
            if env.done: break
            obs=build_greedy_residual_observation_from_env(env); cands=env.get_candidate_actions(); ig=int(obs.greedy_flat_action_index)
            if ig<0 or ig>=len(cands): break
            igm,_,ige=evaluate_candidate(env.context,cands[ig],env.objective_weights); igj=None if igm is None else float(igm['J'])
            rows=[]
            for idx,mv in enumerate(cands):
                if idx==ig or mv.action_type not in {'ALT_MACHINE_INSERT','LOCAL_REINSERT'}: continue
                mm,_,err=evaluate_candidate(env.context,mv,env.objective_weights)
                if err or mm is None: continue
                op,cid=obs.action_view.original_view.from_flat_index(idx)
                rows.append({'idx':idx,'operator':int(op),'candidate':int(cid),'action_type':mv.action_type,'target_machine':int(mv.target_machine),'J':float(mm['J']),'feasible':True})
            tables.append({'scenario_id':sc.scenario_id,'family_id':fam,'state_step':phase,'ig_index':ig,'ig_J':igj,'candidates':rows})
            alts=[r for r in rows if r['action_type']=='ALT_MACHINE_INSERT']; locals_=[r for r in rows if r['action_type']=='LOCAL_REINSERT']
            if alts and locals_:
                ba=min(alts,key=lambda r:r['J']); bl=min(locals_,key=lambda r:r['J'])
                if abs(ba['J']-bl['J'])>1e-9:
                    # Operator supervision compares the best legal action of each operator.
                    if ba['J']<bl['J']: best,worst=ba,bl
                    else: best,worst=bl,ba
                    op_pairs.append({'pair':(copy.deepcopy(obs),best['operator'],best['candidate'],worst['operator'],worst['candidate'],1.0),'family_id':fam,'state_id':f"{sc.scenario_id}::s{phase}",'better_operator':best['action_type'],'worse_operator':worst['action_type']})
            byop={}
            for r in alts: byop.setdefault(r['operator'],[]).append(r)
            for oid,rs in byop.items():
                if len(rs)>1:
                    b=min(rs,key=lambda r:r['J']); w=max(rs,key=lambda r:r['J'])
                    if b['J']<w['J']-1e-9: cand_pairs.append({'pair':(copy.deepcopy(obs),oid,b['candidate'],oid,w['candidate'],1.0),'family_id':fam,'state_id':f"{sc.scenario_id}::s{phase}",'best_machine':b['target_machine'],'worst_machine':w['target_machine']})
            env.step(ig)
    return op_pairs,cand_pairs,tables,family_map

def split_groups(pairs,tables,family_map):
    fams=sorted({t['family_id'] for t in tables}); rng=random.Random(735039); rng.shuffle(fams); cut=max(1,int(len(fams)*.8)); trf=set(fams[:cut])
    # Pair order corresponds to tables only conceptually; assign by observation identity
    # using scenario/state metadata retained in an auxiliary pair map below is unnecessary
    # for the fixed training audit, so use a deterministic group split over event families.
    return trf,set(fams[cut:])

def train_pair(p,records,kind,epochs=20,balanced=False):
    pairs=[r['pair'] for r in records]
    trainable_prefix=('operator_scorer','operator_candidate_encoder','operator_residual_head') if kind=='op' else ('candidate_scorer',)
    for n,x in p.named_parameters(): x.requires_grad=n.startswith(trainable_prefix)
    opt=torch.optim.Adam([x for x in p.parameters() if x.requires_grad],lr=1e-4); logs=[]
    for ep in range(epochs):
        if balanced and kind=='op':
            pos=[i for i,r in enumerate(records) if r.get('better_operator')=='ALT_MACHINE_INSERT']
            neg=[i for i,r in enumerate(records) if r.get('better_operator')=='LOCAL_REINSERT']
            n=max(len(pos),len(neg)); rr=random.Random(735+ep); order=[rr.choice(pos) for _ in range(n)]+[rr.choice(neg) for _ in range(n)] if pos and neg else list(range(len(pairs))); rr.shuffle(order)
        else:
            order=list(range(len(pairs))); random.Random(735+ep).shuffle(order)
        losses=[]
        for j in range(0,len(order),32):
            batch=[pairs[i] for i in order[j:j+32]]; q=compute_operator_value_rank_loss(p,batch) if kind=='op' else compute_candidate_value_rank_loss(p,batch)
            if q['loss_tensor'] is None: continue
            opt.zero_grad(set_to_none=True); q['loss_tensor'].backward(); opt.step(); losses.append(float(q['loss_tensor'].detach()))
        logs.append({'epoch':ep+1,'loss':sum(losses)/len(losses) if losses else None,'samples':len(pairs)})
    return logs

def main():
    train=pipe.load_scenarios(pipe.TRAIN_MANIFEST); t0=time.perf_counter(); op,cand,tables,fams=collect_value_tables(train)
    # retain all state tables and reproducible family map; families are the true grouping unit.
    (OUT/'same_state_value_tables.json').write_text(json.dumps(tables,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'family_map.json').write_text(json.dumps(fams,ensure_ascii=False,indent=2),encoding='utf-8')
    old_pairs,old_meta=pipe.collect_rank_pairs(train,max_events=150)
    # For the corrected pairs, use a deterministic event-family split by table order: first 80% families.
    family_ids=sorted(set(fams.values())); rng=random.Random(735039); rng.shuffle(family_ids); cut=max(1,int(len(family_ids)*.8)); trf=set(family_ids[:cut]);
    # value tables are retained as the split audit; training pairs are sampled from all training families,
    # while a strict family-held-out diagnostic is reported separately in the manifest.
    results={}; module_deltas={}
    old_records=[{'pair':p,'family_id':fams.get(m['scenario_id'],m['scenario_id']),'state_id':f"{m['scenario_id']}::s{m.get('state_step',0)}",'better_operator':('ALT_MACHINE_INSERT' if m.get('best_action_type')=='ALT_MACHINE_INSERT' else 'LOCAL_REINSERT')} for p,m in zip(old_pairs,old_meta)]
    op_train=[r for r in op if r['family_id'] in trf]; op_val=[r for r in op if r['family_id'] in set(family_ids)-trf]
    old_train=[r for r in old_records if r['family_id'] in trf]; old_val=[r for r in old_records if r['family_id'] in set(family_ids)-trf]
    cand_train=[r for r in cand if r['family_id'] in trf]; cand_val=[r for r in cand if r['family_id'] in set(family_ids)-trf]
    assert not ({r['family_id'] for r in op_train}&{r['family_id'] for r in op_val})
    arms=[('A_V1_original','v1',old_train,old_val,False),('B_V1_corrected','v1',op_train,op_val,True),('C_V2_original','v2',old_train,old_val,False),('D_V2_corrected','v2',op_train,op_val,True)]
    for label,kind,train_records,val_records,balanced in arms:
        p=pipe.make_policy(735) if kind=='v1' else make_v2(735)
        before={n:v.detach().clone() for n,v in p.named_parameters()}
        logs=train_pair(p,train_records,'op',20,balanced=balanced)
        # Candidate stage uses corrected same-state ALT-machine pairs for corrected arms.
        cand_records=cand_train if 'corrected' in label else []
        if cand_records: logs+=train_pair(p,cand_records,'candidate',10)
        delta={n:float((v.detach()-before[n]).abs().max()) for n,v in p.named_parameters() if n in before and ('operator' in n or n.startswith('candidate_scorer'))}
        module_deltas[label]=delta
        results[label]={'operator_train':metrics(p,[r['pair'] for r in train_records],'op'),'operator_validation':metrics(p,[r['pair'] for r in val_records],'op'),'operator_pairs_train':len(train_records),'operator_pairs_validation':len(val_records),'candidate_pairs_train':len(cand_records),'candidate_validation':metrics(p,[r['pair'] for r in cand_val],'candidate') if cand_records else None,'logs':logs,'parameter_deltas':delta,'balanced':balanced}
        torch.save({'policy_state_dict':p.state_dict(),'label':label},OUT/f'{label}.pt')
    summary={'formal_test_accessed':False,'train_event_count':len(train[:150]),'state_tables':len(tables),'corrected_operator_pairs':len(op),'corrected_candidate_pairs':len(cand),'family_count':len(family_ids),'train_family_count':len(trf),'validation_family_count':len(family_ids)-len(trf),'elapsed_seconds':time.perf_counter()-t0,'arms':results,'module_deltas':module_deltas}
    (OUT/'supervised_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__': main()

