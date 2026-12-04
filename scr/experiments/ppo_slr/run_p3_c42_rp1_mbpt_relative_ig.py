"""C42-RP1: IG-anchored MB+PT relative-benefit supervision and evaluation."""
import copy,json,random,sys,time,hashlib
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
from greedy_candidate_oracle import evaluate_candidate
from relative_ig_acceptance_gate import RelativeIGAcceptanceGate
from run_p3_c41_minimal_gate_100 import load_v2
from greedy_residual_rank_loss import cross_operator_pairwise_rank_loss,compute_candidate_value_rank_loss
OUT=ROOT/'results/p3_c42_rp1_mbpt'; OUT.mkdir(parents=True,exist_ok=True)
TABLES=ROOT/'results/p3_c41_effective_learning/same_state_value_tables.json'
EXPECTED='9c7d52d7f603e6d0e25b2a87a4e07569810330c63cbcb3a4a0ea88b9d38424fd'
DEV_IDS=['mk07_td467_m2_d2_rho1.25_s20261149_MB_PT','mk07_td467_m2_d2_rho1.5_s20261150_MB_PT','mk07_td467_m2_d2_rho2_s20261151_MB_PT','mk07_td467_m2_d4_rho1.25_s20261152_MB_PT','mk08_td47_m1_d2_rho1.25_s20261153_MB_PT','mk08_td47_m1_d2_rho1.5_s20261154_MB_PT','mk08_td47_m1_d2_rho2_s20261155_MB_PT','mk08_td47_m1_d4_rho1.25_s20261156_MB_PT','mk07_td21_m1_d2_rho1.25_s20269510','mk08_td2_m2_d2_rho1.25_s20279501']
def fam(sc): return str(sc.metadata.get('row',{}).get('parent_composite_id') or sc.scenario_id)
def composite(sc): return sc.metadata.get('row',{}).get('scenario_mode')=='MB+PT'
def legal(o,op,can):
    try:return bool(o.residual_operator_mask[int(op)]) and bool(o.residual_candidate_masks_by_operator[int(op)][int(can)])
    except:return False
def feat(o,op,can):
    vals=list(map(float,o.global_features)); vals+=list(map(float,o.operator_features[int(op)])); vals+=list(map(float,o.candidate_features_by_operator[int(op)][int(can)])); return torch.tensor(vals,dtype=torch.float32)
class Selector(nn.Module):
    def __init__(self,base,dim):
        super().__init__(); self.base=base; self.gain_head=nn.Sequential(nn.Linear(dim,64),nn.Tanh(),nn.Linear(64,1))
    def forward_observation(self,observation,deterministic=True,forced_gate_id=None):
        out=self.base.forward_observation(observation,deterministic=deterministic,forced_gate_id=forced_gate_id)
        if any(observation.residual_flat_action_mask):
            op,can=observation.action_view.residual_view.from_flat_index(int(out.flat_action_index))
            g=float(self.gain_head(feat(observation,op,can)).detach())
            if g<=0:
                out.flat_action_index=int(observation.greedy_flat_action_index)
            out.rp_predicted_gain=g
        return out
def load_records():
    tables=json.loads(TABLES.read_text(encoding='utf-8')); ss={s.scenario_id:s for s in pipe.load_scenarios(pipe.TRAIN_MANIFEST) if composite(s)}; by={}
    for t in tables:
        if t['scenario_id'] in ss: by.setdefault(t['scenario_id'],[]).append(t)
    records=[]; audit=[]; gate=RelativeIGAcceptanceGate(max_steps=100,mode='G0')
    for sid,ts in by.items():
        if len(records)>=60: break
        sc=ss[sid]; env=pipe.make_env(sc,max_steps=100)
        for t in sorted(ts,key=lambda x:x['state_step']):
            if len(records)>=60: break
            while env.step_count<t['state_step'] and not env.done:
                oo=build_greedy_residual_observation_from_env(env); env.step(int(oo.greedy_flat_action_index))
            if env.done:continue
            o=copy.deepcopy(build_greedy_residual_observation_from_env(env)); rows=[r for r in t['candidates'] if r.get('feasible') and r.get('J') is not None]
            pos=[r for r in rows if float(t['ig_J'])-float(r['J'])>1e-6]; neg=[r for r in rows if float(t['ig_J'])-float(r['J'])<-1e-6]
            for r in (sorted(pos,key=lambda x:x['J'])[:1]+sorted(neg,key=lambda x:x['J'],reverse=True)[:1]):
                op,can=int(r['operator']),int(r['candidate']); idx=int(r['idx'])
                if not legal(o,op,can): continue
                # true 100-step fixed IG continuation from the same state
                igidx=int(t['ig_index']); ib=gate._run_branch(env,igidx); rb=gate._run_branch(env,idx)
                gold=None
                if ib.get('explicit_valid') and rb.get('explicit_valid') and ib.get('J') is not None and rb.get('J') is not None:
                    gold=(float(ib['J'])-float(rb['J']))/(1+abs(float(ib['J'])))
                proxy=(float(t['ig_J'])-float(r['J']))/(1+abs(float(t['ig_J'])))
                records.append({'obs':o,'scenario_id':sid,'family_id':fam(sc),'state_step':t['state_step'],'op':op,'can':can,'idx':idx,'ig_idx':igidx,'proxy_gain':proxy,'gold_gain':gold,'gold_known':gold is not None,'ig_branch':{k:ib.get(k) for k in ('J','explicit_valid','truncated','feasible')},'residual_branch':{k:rb.get(k) for k in ('J','explicit_valid','truncated','feasible')}})
                audit.append({'scenario_id':sid,'family_id':fam(sc),'state_step':t['state_step'],'proxy_gain':proxy,'gold_gain':gold,'gold_known':gold is not None})
            env.step(int(o.greedy_flat_action_index))
    rng=random.Random(735039); families=sorted({r['family_id'] for r in records}); rng.shuffle(families); cut=max(1,int(.8*len(families))); tr=set(families[:cut]); va=set(families[cut:]);
    records=records[:60]; return records,tr,va,audit
def pair_records(rs):
    pos=[r for r in rs if r['gold_known'] and r['gold_gain']>1e-6]; neg=[r for r in rs if r['gold_known'] and r['gold_gain']<=1e-6]; pairs=[]
    for p in pos:
        n=min((x for x in neg if x['scenario_id']==p['scenario_id'] and x['state_step']==p['state_step']),key=lambda x:x['gold_gain'],default=None)
        if n is not None:pairs.append((p,n))
    return pairs
def train():
    records,tr,va,audit=load_records(); base,ah=load_v2();
    if ah!=EXPECTED: raise RuntimeError('source Actor hash mismatch')
    dim=len(records[0]['obs'].global_features)+len(records[0]['obs'].operator_features[0])+len(records[0]['obs'].candidate_features_by_operator[0][0]); model=Selector(base,dim)
    for n,p in model.base.named_parameters(): p.requires_grad=n.startswith(('candidate_scorer','operator_scorer','operator_candidate_encoder','operator_residual_head'))
    for p in model.gain_head.parameters():p.requires_grad=True
    trr=[r for r in records if r['family_id'] in tr]; var=[r for r in records if r['family_id'] in va]; opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-4); logs=[]
    # Stage 1: gain head, IG is explicit zero baseline.
    for ep in range(10):
        vals=[r for r in trr if r['gold_known']]; pred=torch.stack([model.gain_head(feat(r['obs'],r['op'],r['can'])).squeeze() for r in vals]); y=torch.tensor([max(-1,min(1,r['gold_gain'])) for r in vals]); loss=F.mse_loss(pred,y); opt.zero_grad(); loss.backward(); opt.step(); logs.append({'stage':'gain','epoch':ep+1,'loss':float(loss.detach())})
    # Stage 2: relative-IG gain + hard positive/negative joint action ranking.
    for ep in range(15):
        vals=[r for r in trr if r['gold_known']]; mse=F.mse_loss(torch.stack([model.gain_head(feat(r['obs'],r['op'],r['can'])).squeeze() for r in vals]),torch.tensor([max(-1,min(1,r['gold_gain'])) for r in vals]))
        pairs=pair_records(trr); rank=[]
        for p,n in pairs:
            a=model.base.evaluate_action_logprob_tensor(p['obs'],INTERVENE,p['op'],p['can']); b=model.base.evaluate_action_logprob_tensor(n['obs'],INTERVENE,n['op'],n['can']); rank.append(-F.logsigmoid((a['new_operator_logprob']+a['new_candidate_logprob'])-(b['new_operator_logprob']+b['new_candidate_logprob'])))
        loss=mse+(torch.stack(rank).mean() if rank else 0); opt.zero_grad(); loss.backward(); opt.step(); logs.append({'stage':'joint','epoch':ep+1,'loss':float(loss.detach()),'pairs':len(pairs)})
    ck=OUT/'c42_rp1_selector.pt'; torch.save({'selector_state_dict':model.state_dict(),'source_actor_hash':ah,'train_families':sorted(tr),'validation_families':sorted(va),'feature_dim':dim},ck)
    (OUT/'gold_records.json').write_text(json.dumps([{k:v for k,v in r.items() if k!='obs'} for r in records],ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'family_split.json').write_text(json.dumps({'train':sorted(tr),'validation':sorted(va),'intersection':sorted(tr&va)},ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'gold_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'training_log.json').write_text(json.dumps(logs,ensure_ascii=False,indent=2),encoding='utf-8'); return model,ah,records,logs
def main():
    model,ah,records,logs=train(); ss=pipe.load_scenarios(pipe.DEV_MANIFEST); chosen=[s for sid in DEV_IDS for s in ss if s.scenario_id==sid]; import run_p3_c41_relative_gate_evaluation as ev; out=OUT/'dev_comparison_100.jsonl'; rows=[]
    for s in chosen:
        for mode,actor in [('IG',model.base),('V2_original',load_v2()[0]),('C42_RP1',model)]:
            row=ev.run_one(s,'IG' if mode=='IG' else 'actor_only',actor,ah,100,1e-6,'G0',None); row['model']=mode; row['evaluation_group']='MB+PT_only'; rows.append(row)
            with out.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
    summary={'records':len(rows),'train_records':len(records),'gold_known':sum(r['gold_known'] for r in records),'source_actor_hash':ah,'formal_test_accessed':False,'log_tail':logs[-1] if logs else None}; (OUT/'rp1_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()

