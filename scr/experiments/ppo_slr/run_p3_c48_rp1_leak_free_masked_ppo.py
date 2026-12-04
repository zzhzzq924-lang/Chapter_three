"""C48-RP1: leak-free proposal features and genuine clipped PPO.

The plan branch is an event-level contextual decision.  Proposal features are
constructed before execution; labels/rewards are collected in a separate
environment and never enter the observation.  C47-RP2 remains the only plan
decoder.
"""
from __future__ import annotations
import hashlib,json,random,sys,time,copy
from pathlib import Path
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from run_p3_c42_mbpt_supervised_training import DEV_IDS
from run_p3_c47_rp1_solver_guided_block_candidate import candidate_for,execute_solver_plan_then_ig
from run_p3_c47_rp2_exact_plan_execution import true_composite

OUT=ROOT/'results/p3_c48_rp1_leak_free'; OUT.mkdir(parents=True,exist_ok=True)
SEED=48481; EPS=1e-9

def proposal_observation(proposal, scenario):
    """Only pre-execution, proposal-known fields; no actual_execution/label."""
    ig=proposal.get('ig') or {}; sol=proposal.get('solver') or {}; igj=ig.get('J')
    igj=0.0 if igj is None else float(igj); sj=sol.get('J'); sj=igj if sj is None else float(sj)
    proxy_gain=(igj-sj)/(1+abs(igj)) if igj!=0 or sj!=0 else 0.0
    ev=scenario.metadata.get('disturbance_event') or {}; row=scenario.metadata.get('row',{})
    spec=proposal.get('actual_execution') or {}; specs=spec.get('specs') or []
    igmap={(int(x.get('job_id')),int(x.get('op_id'))):x for x in (ig.get('schedule') or [])}
    smap={(int(x.get('job_id')),int(x.get('op_id'))):x for x in (sol.get('schedule') or [])}
    changed=[(k,igmap[k],smap[k]) for k in igmap.keys() & smap.keys() if (int(igmap[k].get('machine_id',0)),int(igmap[k].get('start_time',0)),int(igmap[k].get('end_time',0)))!=(int(smap[k].get('machine_id',0)),int(smap[k].get('start_time',0)),int(smap[k].get('end_time',0)))]
    machine_changes=sum(int(a.get('machine_id',0))!=int(b.get('machine_id',0)) for _,a,b in changed)
    start_shift=sum(abs(int(a.get('start_time',0))-int(b.get('start_time',0))) for _,a,b in changed)
    makespan=max([int(x.get('end_time',0)) for x in (sol.get('schedule') or [])] or [0])
    ig_makespan=max([int(x.get('end_time',0)) for x in (ig.get('schedule') or [])] or [0])
    return {
      'ig_reference_J':igj,'solver_proxy_J':sj,'solver_proxy_gain':proxy_gain,
      'solver_feasible':float(bool(sol.get('feasible'))),'solver_status_positive':float(bool(proposal.get('solver_positive'))),
      'free_key_count':float(len(proposal.get('free_keys') or [])),'spec_count':float(len(specs)),
      'coupled':float('coupl' in str(row.get('coupling_label','')).lower()),
      'mb_machine':float(((ev.get('mb_event') or {}).get('machine_id') or 0))/10.0,
      'pt_machine':float(((ev.get('pt_event') or {}).get('machine_id') or 0))/10.0,
      'pt_rho':float(((ev.get('pt_event') or {}).get('rho') or 1.0))/2.0,
      'mk':float(str(scenario.scenario_id)[2:4])/6.0,
      'changed_count':float(len(changed))/300.0,'machine_changes':float(machine_changes)/50.0,
      'start_shift':float(start_shift)/3000.0,'makespan_delta':float(makespan-ig_makespan)/3000.0,
      'plan_mask':1.0 if bool(proposal.get('solver_positive')) and specs else 0.0,
    }

FEATURES=['ig_reference_J','solver_proxy_J','solver_proxy_gain','solver_feasible','solver_status_positive','free_key_count','spec_count','coupled','mb_machine','pt_machine','pt_rho','mk','changed_count','machine_changes','start_shift','makespan_delta']

class MaskedPlanPolicy(nn.Module):
    def __init__(self):
        super().__init__(); self.body=nn.Sequential(nn.Linear(len(FEATURES),32),nn.Tanh(),nn.Linear(32,1))
    def logits(self,x): return self.body(x).squeeze(-1)
    def probs(self,x,mask):
        l=self.logits(x); p=torch.sigmoid(l); mask=torch.as_tensor(mask,dtype=torch.bool,device=l.device)
        return torch.where(mask,p,torch.zeros_like(p))

def vector(obs): return [float(obs[k]) for k in FEATURES]
def family_id(sc): return str(sc.metadata.get('row',{}).get('parent_composite_id') or sc.scenario_id)

def _true_composites():
    out=[]; seen=set()
    for sc in pipe.load_scenarios(pipe.TRAIN_MANIFEST):
        if not true_composite(sc) or str(sc.scenario_id).lower()[:4] not in tuple(f'mk{i:02d}' for i in range(1,7)): continue
        f=family_id(sc)
        if f in seen: continue
        seen.add(f); out.append(sc)
    return out

def collect():
    random.seed(SEED); rows=[]
    for sc in _true_composites():
        proposal=candidate_for(sc,expansion=0,time_limit=8.0,execute=False)
        obs=proposal_observation(proposal,sc)
        actual=None; ig=None; actual_gain=0.0; execution_valid=False; failure='no_plan'
        if obs['plan_mask']:
            from run_p3_c47_rp1_solver_guided_block_candidate import run_ig
            _,ig=run_ig(sc); env=pipe.make_env(sc,max_steps=100); actual=execute_solver_plan_then_ig(env,(proposal.get('actual_execution') or {}).get('specs') or [],(proposal.get('solver') or {}).get('schedule') or [],max_steps=100)
            if actual.get('explicit_valid') and actual.get('feasible') and actual.get('J') is not None:
                actual_gain=float(ig['J'])-float(actual['J']); execution_valid=True; failure='none'
            else: failure=str(actual.get('error') or 'execution_not_feasible')
        label=1.0 if execution_valid and actual_gain>EPS else 0.0
        rows.append({'scenario_id':sc.scenario_id,'family_id':family_id(sc),'base_instance':str(sc.scenario_id)[:4],'coupling_label':sc.metadata.get('row',{}).get('coupling_label'),'observation':obs,'label':label,'actual_gain':actual_gain,'execution_valid':execution_valid,'failure':failure,'ig':ig,'actual_execution':actual,'proposal_solver_J':(proposal.get('solver') or {}).get('J'),'proposal_plan_hash':proposal.get('rp2_plan',{}).get('plan_hash')})
    (OUT/'training_proposals.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False,default=str) for x in rows)+'\n',encoding='utf8')
    return rows

def load_rows(): return [json.loads(x) for x in (OUT/'training_proposals.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]

def train(rows):
    random.seed(SEED); torch.manual_seed(SEED); fams=sorted({r['family_id'] for r in rows}); val_fams=set(fams[::5]); tr=[r for r in rows if r['family_id'] not in val_fams]; va=[r for r in rows if r['family_id'] in val_fams]
    model=MaskedPlanPolicy(); opt=torch.optim.Adam(model.parameters(),lr=2e-3)
    X=torch.tensor([vector(r['observation']) for r in tr],dtype=torch.float32); y=torch.tensor([r['label'] for r in tr],dtype=torch.float32); mask=torch.tensor([r['observation']['plan_mask'] for r in tr],dtype=torch.float32)
    logs=[]
    for e in range(1,201):
        logits=model.logits(X); loss=nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none'); loss=torch.where(mask>0,loss,torch.zeros_like(loss)).sum()/mask.sum().clamp_min(1.0); opt.zero_grad(); loss.backward(); gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)); opt.step()
        if e in (1,50,100,200):
            with torch.no_grad():
                pr=(torch.sigmoid(model.logits(X))>=.5).float(); tr_acc=float((pr==y).float()[mask>0].mean()) if mask.sum() else None
                vx=torch.tensor([vector(r['observation']) for r in va],dtype=torch.float32); vy=torch.tensor([r['label'] for r in va],dtype=torch.float32); vm=torch.tensor([r['observation']['plan_mask'] for r in va],dtype=torch.float32); vp=(torch.sigmoid(model.logits(vx))>=.5).float(); va_acc=float((vp==vy).float()[vm>0].mean()) if vm.sum() else None
            logs.append({'stage':'supervised','epoch':e,'loss':float(loss.detach()),'grad_norm':gn,'train_acc':tr_acc,'val_acc':va_acc})
    # Genuine clipped PPO: one frozen old policy per batch, fixed old logprob,
    # real episode gain reward and four epochs over the same on-policy batch.
    for update in range(1,51):
        X=torch.tensor([vector(r['observation']) for r in tr],dtype=torch.float32); m=torch.tensor([r['observation']['plan_mask'] for r in tr],dtype=torch.bool)
        with torch.no_grad(): old_logit=model.logits(X); old_p=torch.sigmoid(old_logit); dist=torch.distributions.Bernoulli(probs=old_p.clamp(1e-5,1-1e-5)); act=dist.sample(); old_lp=dist.log_prob(act); rewards=torch.tensor([float(r['actual_gain']) for r in tr],dtype=torch.float32)*act
        adv=(rewards-rewards.mean())/(rewards.std(unbiased=False)+1e-8); epoch_rows=[]
        for ep in range(4):
            p=torch.sigmoid(model.logits(X)).clamp(1e-5,1-1e-5); lp=torch.distributions.Bernoulli(probs=p).log_prob(act); ratio=torch.exp(lp-old_lp); clipped=torch.clamp(ratio,.8,1.2); surr=torch.minimum(ratio*adv,clipped*adv); valid=m.float(); loss=-(surr*valid).sum()/valid.sum().clamp_min(1.0); opt.zero_grad(); loss.backward(); gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)); opt.step(); epoch_rows.append({'loss':float(loss.detach()),'grad_norm':gn,'ratio_mean':float(ratio[m].mean()) if m.any() else 1.0,'clip_fraction':float(((ratio!=clipped)[m]).float().mean()) if m.any() else 0.0,'entropy':float(torch.distributions.Bernoulli(probs=p).entropy()[m].mean()) if m.any() else 0.0})
        logs.append({'stage':'ppo','update':update,'old_logprob_mean':float(old_lp[m].mean()) if m.any() else 0.0,'adv_mean':float(adv[m].mean()) if m.any() else 0.0,'reward_mean':float(rewards[m].mean()) if m.any() else 0.0,'epochs':epoch_rows})
    ckpt=OUT/'c48_rp1_masked_ppo.pt'; torch.save({'state_dict':model.state_dict(),'seed':SEED,'features':FEATURES,'train_families':sorted({r['family_id'] for r in tr}),'validation_families':sorted(val_fams),'updates':50},ckpt); sha=hashlib.sha256(ckpt.read_bytes()).hexdigest(); (OUT/'training_log.json').write_text(json.dumps(logs,ensure_ascii=False,indent=2),encoding='utf8'); (OUT/'checkpoint_manifest.json').write_text(json.dumps({'checkpoint':str(ckpt),'sha256':sha,'features':FEATURES,'train_rows':len(tr),'validation_rows':len(va),'train_families':len({r['family_id'] for r in tr}),'validation_families':len(val_fams),'seed':SEED},ensure_ascii=False,indent=2),encoding='utf8'); return model,{'checkpoint':str(ckpt),'sha256':sha,'train_rows':len(tr),'validation_rows':len(va),'validation_families':len(val_fams),'logs':logs}

def evaluate(model):
    model.eval(); by={s.scenario_id:s for s in pipe.load_scenarios(pipe.DEV_MANIFEST)}; rows=[]
    for sid in DEV_IDS:
        sc=by[sid]; start=time.perf_counter(); from run_p3_c47_rp1_solver_guided_block_candidate import run_ig
        _,ig_env=run_ig(sc); proposal=candidate_for(sc,expansion=0,time_limit=12.0,execute=False); obs=proposal_observation(proposal,sc); x=torch.tensor([vector(obs)],dtype=torch.float32); mask=obs['plan_mask']; prob=float(torch.sigmoid(model.logits(x)).item()) if mask else 0.0; decision='KEEP_IG'; c48=ig_env; actual=None
        if mask and prob>=.5:
            env=pipe.make_env(sc,max_steps=100); actual=execute_solver_plan_then_ig(env,(proposal.get('actual_execution') or {}).get('specs') or [],(proposal.get('solver') or {}).get('schedule') or [],max_steps=100)
            if actual.get('explicit_valid') and actual.get('feasible'): c48=actual; decision='PLAN'
            else: decision='FALLBACK_IG'
        rows.append({'scenario_id':sid,'coupling_label':sc.metadata.get('row',{}).get('coupling_label'),'ig':ig_env,'c48_rp1':c48,'decision':decision,'plan_probability':prob,'plan_mask':mask,'proposal_solver_J':(proposal.get('solver') or {}).get('J'),'runtime_seconds':time.perf_counter()-start,'formal_test_accessed':False})
    (OUT/'dev_results.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False,default=str) for x in rows)+'\n',encoding='utf8')
    def avg(a): return sum(float(x) for x in a)/len(a)
    groups={}
    for x in rows: groups.setdefault('coupled' if 'coupl' in str(x['coupling_label']).lower() else 'independent',[]).append(x)
    sm={'count':10,'IG_mean_J':avg([x['ig']['J'] for x in rows]),'C48_RP1_mean_J':avg([x['c48_rp1']['J'] for x in rows]),'plan_mask_count':sum(x['plan_mask']>0 for x in rows),'plan_selected_count':sum(x['decision']=='PLAN' for x in rows),'fallback_count':sum(x['decision']=='FALLBACK_IG' for x in rows),'groups':{g:{'count':len(v),'IG_mean_J':avg([x['ig']['J'] for x in v]),'C48_RP1_mean_J':avg([x['c48_rp1']['J'] for x in v]),'feasible':sum(bool(x['c48_rp1'].get('feasible')) for x in v),'truncated':sum(bool(x['c48_rp1'].get('truncated')) for x in v)} for g,v in groups.items()},'formal_test_accessed':False}
    (OUT/'dev_summary.json').write_text(json.dumps(sm,ensure_ascii=False,indent=2),encoding='utf8'); return sm

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--eval-only',action='store_true'); args=ap.parse_args()
    if args.eval_only:
        man=json.loads((OUT/'checkpoint_manifest.json').read_text(encoding='utf8')); ck=Path(man['checkpoint']); assert hashlib.sha256(ck.read_bytes()).hexdigest()==man['sha256']; model=MaskedPlanPolicy(); model.load_state_dict(torch.load(ck,map_location='cpu')); print(json.dumps(evaluate(model),ensure_ascii=False))
    else:
        rows=collect(); model,meta=train(rows); print(json.dumps(meta,ensure_ascii=False)); print(json.dumps(evaluate(model),ensure_ascii=False))

