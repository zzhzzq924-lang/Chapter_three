"""P3-C42 MB+PT-only Operator/Candidate relative-IG supervision."""
import copy, json, random, sys, time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_rank_loss import cross_operator_pairwise_rank_loss, compute_candidate_value_rank_loss
from greedy_residual_action_space import INTERVENE
from run_p3_c41_minimal_gate_100 import load_v2
from run_p3_c41_relative_gate_evaluation import run_one

OUT=ROOT/'results/p3_c42_mbpt_supervised'; OUT.mkdir(parents=True,exist_ok=True)
TABLES=ROOT/'results/p3_c41_effective_learning/same_state_value_tables.json'
DEV_IDS=['mk07_td467_m2_d2_rho1.25_s20261149_MB_PT','mk07_td467_m2_d2_rho1.5_s20261150_MB_PT','mk07_td467_m2_d2_rho2_s20261151_MB_PT','mk07_td467_m2_d4_rho1.25_s20261152_MB_PT','mk08_td47_m1_d2_rho1.25_s20261153_MB_PT','mk08_td47_m1_d2_rho1.5_s20261154_MB_PT','mk08_td47_m1_d2_rho2_s20261155_MB_PT','mk08_td47_m1_d4_rho1.25_s20261156_MB_PT','mk07_td21_m1_d2_rho1.25_s20269510','mk08_td2_m2_d2_rho1.25_s20279501']

def is_composite(sc): return sc.metadata.get('row',{}).get('scenario_mode')=='MB+PT'
def family(sc): return str(sc.metadata.get('row',{}).get('parent_composite_id') or sc.scenario_id)
def legal(obs, op, can):
    try:
        return bool(obs.residual_operator_mask[int(op)]) and bool(obs.residual_candidate_masks_by_operator[int(op)][int(can)])
    except Exception:
        return False

def collect():
    tables=json.loads(TABLES.read_text(encoding='utf-8')); scenarios=pipe.load_scenarios(pipe.TRAIN_MANIFEST); by={s.scenario_id:s for s in scenarios if is_composite(s)}
    grouped={};
    for t in tables:
        sc=by.get(t['scenario_id'])
        if sc is None: continue
        grouped.setdefault(t['scenario_id'],[]).append(t)
    op=[]; cand=[]; audit=[]
    for sid,ts in grouped.items():
        sc=by[sid]; env=pipe.make_env(sc,max_steps=100)
        for t in sorted(ts,key=lambda x:x['state_step']):
            while env.step_count<t['state_step'] and not env.done:
                o=build_greedy_residual_observation_from_env(env); env.step(int(o.greedy_flat_action_index))
            if env.done: continue
            obs=copy.deepcopy(build_greedy_residual_observation_from_env(env)); rows=[r for r in t['candidates'] if r.get('feasible') and r.get('J') is not None]
            # rows are already non-IG residual candidates; compare every candidate to IG quality.
            positive=[r for r in rows if float(t['ig_J'])-float(r['J'])>1e-6]
            negative=[r for r in rows if float(t['ig_J'])-float(r['J'])<-1e-6]
            if positive and negative:
                p=min(positive,key=lambda r:r['J']); n=max(negative,key=lambda r:r['J'])
                if legal(obs,p['operator'],p['candidate']) and legal(obs,n['operator'],n['candidate']):
                    op.append({'pair':(obs,int(p['operator']),int(p['candidate']),int(n['operator']),int(n['candidate']),1.0),'family_id':family(sc),'state_id':f"{sid}::s{t['state_step']}",'gain':float(t['ig_J'])-float(p['J'])})
            # If no negative residual exists, IG is the explicit safe baseline.
            if positive:
                p=min(positive,key=lambda r:r['J']); igop,igcan=obs.action_view.original_view.from_flat_index(int(t['ig_index']))
                if int(p['operator'])!=int(igop) and legal(obs,p['operator'],p['candidate']) and legal(obs,igop,igcan):
                    op.append({'pair':(obs,int(p['operator']),int(p['candidate']),int(igop),int(igcan),1.0),'family_id':family(sc),'state_id':f"{sid}::s{t['state_step']}::ig" ,'gain':float(t['ig_J'])-float(p['J'])})
            for oid in sorted({int(r['operator']) for r in rows}):
                rr=[r for r in rows if int(r['operator'])==oid]
                if len(rr)>1:
                    p=min(rr,key=lambda r:r['J']); n=max(rr,key=lambda r:r['J'])
                    if float(n['J'])-float(p['J'])>1e-6 and legal(obs,oid,p['candidate']) and legal(obs,oid,n['candidate']):
                        cand.append({'pair':(obs,oid,int(p['candidate']),oid,int(n['candidate']),1.0),'family_id':family(sc),'state_id':f"{sid}::s{t['state_step']}",'gain':float(n['J'])-float(p['J'])})
            audit.append({'scenario_id':sid,'family_id':family(sc),'state_step':t['state_step'],'candidate_count':len(rows),'positive_count':len(positive),'negative_count':len(negative)})
    return op,cand,audit

def split(records):
    fams=sorted({r['family_id'] for r in records}); random.Random(735039).shuffle(fams); cut=max(1,int(len(fams)*.8)); tr=set(fams[:cut]); return [r for r in records if r['family_id'] in tr],[r for r in records if r['family_id'] not in tr],tr,set(fams)-tr

def evaluate(policy,records,kind):
    if not records:return {'count':0,'accuracy':None,'margin':None}
    ok=0;m=[]
    for r in records:
        obs,bop,bcan,hop,hcan,_=r['pair']; payload=policy.evaluate_action_logprob_tensor(obs,INTERVENE,bop,bcan); q=policy.evaluate_action_logprob_tensor(obs,INTERVENE,hop,hcan)
        a=(payload['new_operator_logprob']+payload['new_candidate_logprob']) if kind=='joint' else payload['new_operator_logprob']
        b=(q['new_operator_logprob']+q['new_candidate_logprob']) if kind=='joint' else q['new_operator_logprob']
        d=float((a-b).detach());m.append(d);ok+=d>0
    return {'count':len(m),'accuracy':ok/len(m),'margin':sum(m)/len(m)}

def train(policy,op_train,cand_train,epochs=20):
    for n,p in policy.named_parameters(): p.requires_grad=n.startswith(('operator_scorer','candidate_scorer','operator_candidate_encoder','operator_residual_head'))
    opt=torch.optim.Adam([p for p in policy.parameters() if p.requires_grad],lr=1e-4); logs=[]
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True); losses=[]
        if op_train:
            q=cross_operator_pairwise_rank_loss(policy,[r['pair'] for r in op_train]); losses.append(q['loss_tensor'])
        if cand_train:
            q=compute_candidate_value_rank_loss(policy,[r['pair'] for r in cand_train]);
            if q['loss_tensor'] is not None: losses.append(q['loss_tensor'])
        if losses:
            loss=torch.stack(losses).mean(); loss.backward(); opt.step(); logs.append({'epoch':ep+1,'loss':float(loss.detach())})
    return logs

def main():
    t0=time.perf_counter(); op,cand,audit=collect(); optr,opva,trf,vaf=split(op); ctr,ctva,_,_=split(cand)
    base,ah=load_v2(); before={n:p.detach().clone() for n,p in base.named_parameters()}
    logs=train(base,optr,ctr,epochs=20); delta={n:float((p.detach()-before[n]).abs().max()) for n,p in base.named_parameters() if n in before and p.requires_grad}
    ck=OUT/'mbpt_operator_candidate_supervised.pt'; torch.save({'policy_state_dict':base.state_dict(),'actor_hash_source':ah,'train_families':sorted(trf),'validation_families':sorted(vaf)},ck)
    summary={'formal_test_accessed':False,'source_actor_hash':ah,'train_table_count':len(audit),'operator_pairs':len(op),'candidate_pairs':len(cand),'operator_train_families':sorted(trf),'operator_validation_families':sorted(vaf),'operator_train':evaluate(base,optr,'joint'),'operator_validation':evaluate(base,opva,'joint'),'candidate_train':evaluate(base,ctr,'joint'),'candidate_validation':evaluate(base,ctva,'joint'),'parameter_deltas':delta,'logs':logs,'elapsed_seconds':time.perf_counter()-t0}
    (OUT/'training_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'mbpt_training_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__': main()

