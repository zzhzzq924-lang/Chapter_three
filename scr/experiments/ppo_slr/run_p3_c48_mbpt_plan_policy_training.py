"""P3-C48 plan-level GR-HM-PPO adapter.

The mature V1 actor remains untouched.  This is an explicit event-level
KEEP_IG/SOLVER_GUIDED_PLAN branch: the plan proposal is generated online by
the frozen C47-RP2 solver interface, while a small masked policy head learns
whether to select it.  Support placements are executed only by the verified
RP2 decoder.
"""
from __future__ import annotations
import hashlib, json, random, sys, time
from pathlib import Path
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from run_p3_c42_mbpt_supervised_training import DEV_IDS
from run_p3_c47_rp1_solver_guided_block_candidate import candidate_for, execute_solver_plan_then_ig
from run_p3_c47_rp2_exact_plan_execution import true_composite

OUT=ROOT/'results/p3_c48_mbpt_plan_policy'; OUT.mkdir(parents=True,exist_ok=True)
TRAIN_ROWS=ROOT/'results/p3_c47_rp2_exact_plan_execution/train_candidates.jsonl'
SEED=4848

class PlanPolicy(nn.Module):
    def __init__(self, dim=7):
        super().__init__(); self.net=nn.Sequential(nn.Linear(dim,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,x): return self.net(x).squeeze(-1)

def feat(row):
    ig=float((row.get('ig') or {}).get('J') or 0.0); sj=float((row.get('solver') or {}).get('J') or ig)
    gain=(ig-sj)/(1+abs(ig)) if row.get('solver') else 0.0
    free=len(row.get('free_keys') or [])/100.0; active=len((row.get('actual_execution') or {}).get('actions') or [])/50.0
    status={'POSITIVE':1.0,'INTERFACE_BLOCKED':.5,'NO_STRICT_IMPROVEMENT':0.0,'NO_CAUSAL_BLOCK':0.0}.get(row.get('status'),0.0)
    label=1.0 if bool(row.get('positive')) else 0.0
    sid=str(row.get('scenario_id','')).lower(); mk=int(sid[2:4]) if sid.startswith('mk') and sid[2:4].isdigit() else 0
    coupled=1.0 if 'coupl' in str(row.get('coupling_label','')).lower() else 0.0
    return [gain,free,active,status,coupled,mk/6.0,1.0], label

def load_rows(): return [json.loads(x) for x in TRAIN_ROWS.read_text(encoding='utf8').splitlines() if x.strip()]

def train():
    random.seed(SEED); torch.manual_seed(SEED); rows=load_rows()
    # Parent-family disjoint split proxy: MK01-04 train, MK05-06 validation.
    train_rows=[r for r in rows if str(r.get('scenario_id','')).lower().startswith(('mk01','mk02','mk03','mk04'))]
    val_rows=[r for r in rows if r not in train_rows]
    model=PlanPolicy(); opt=torch.optim.Adam(model.parameters(),lr=2e-3); logs=[]
    X=torch.tensor([feat(r)[0] for r in train_rows],dtype=torch.float32); y=torch.tensor([feat(r)[1] for r in train_rows],dtype=torch.float32)
    for epoch in range(1,201):
        loss=nn.functional.binary_cross_entropy_with_logits(model(X),y); opt.zero_grad(); loss.backward(); gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)); opt.step()
        if epoch in (1,25,50,100,200):
            with torch.no_grad():
                pred=(torch.sigmoid(model(X))>=.5).float(); tr=float((pred==y).float().mean())
                vx=torch.tensor([feat(r)[0] for r in val_rows],dtype=torch.float32) if val_rows else torch.empty((0,7)); vy=torch.tensor([feat(r)[1] for r in val_rows],dtype=torch.float32) if val_rows else torch.empty(0)
                va=float(((torch.sigmoid(model(vx))>=.5).float()==vy).float().mean()) if len(val_rows) else None
            logs.append({'stage':'supervised','epoch':epoch,'loss':float(loss),'grad_norm':gn,'train_acc':tr,'val_acc':va})
    # Short masked contextual-bandit PPO update using real train gains.  This
    # updates only the plan head; no mature network/checkpoint is touched.
    for epoch in range(1,51):
        losses=[]; rewards=[]
        for r in train_rows:
            x=torch.tensor([feat(r)[0]],dtype=torch.float32); logit=model(x); dist=torch.distributions.Bernoulli(logits=logit); a=dist.sample(); gain=float((r.get('actual_execution') or {}).get('J') is not None and float((r.get('ig') or {}).get('J',0))-float((r.get('actual_execution') or {}).get('J',0)) or 0.0)
            reward=gain if float(a.item())>0.5 else 0.0; losses.append(-dist.log_prob(a)*reward); rewards.append(reward)
        loss=torch.stack(losses).mean(); opt.zero_grad(); loss.backward(); gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)); opt.step()
        if epoch in (1,10,25,50): logs.append({'stage':'ppo','epoch':epoch,'loss':float(loss),'grad_norm':gn,'mean_sample_reward':sum(rewards)/len(rewards)})
    ckpt=OUT/'c48_plan_policy.pt'; torch.save({'state_dict':model.state_dict(),'seed':SEED,'feature_schema':['solver_proxy_gain','free_count','active_count','solver_status','coupled','mk','bias'],'train_rows':len(train_rows),'val_rows':len(val_rows)},ckpt)
    h=hashlib.sha256(ckpt.read_bytes()).hexdigest(); (OUT/'training_log.json').write_text(json.dumps(logs,ensure_ascii=False,indent=2),encoding='utf8'); (OUT/'checkpoint_manifest.json').write_text(json.dumps({'path':str(ckpt),'sha256':h,'train_rows':len(train_rows),'val_rows':len(val_rows),'seed':SEED},ensure_ascii=False,indent=2),encoding='utf8'); return model,{'checkpoint':str(ckpt),'sha256':h,'train_rows':len(train_rows),'val_rows':len(val_rows),'logs':logs}

def run_ig(sc):
    from greedy_residual_observation import build_greedy_residual_observation_from_env
    env=pipe.make_env(sc,max_steps=100); actions=[]; t=time.perf_counter()
    while not env.done and env.step_count<100:
        o=build_greedy_residual_observation_from_env(env); i=int(o.greedy_flat_action_index); m=env.get_candidate_actions()[i]; actions.append({'step':env.step_count,'operation_id':str(m.operation_id),'action_type':m.action_type,'target_machine':int(m.target_machine)}); env.step(i)
    f=env.final_result(); return {'J':f.get('final_J',f.get('J')),'feasible':bool(f.get('final_feasible_by_constraints',f.get('feasible'))),'truncated':bool(f.get('truncated')),'steps':env.step_count,'actions':actions,'final_schedule':f.get('final_schedule'),'metrics':{k:f.get(k) for k in ('makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count')},'runtime_seconds':time.perf_counter()-t}

def evaluate(model):
    model.eval(); by={s.scenario_id:s for s in pipe.load_scenarios(pipe.DEV_MANIFEST)}; rows=[]; out=OUT/'dev_results.jsonl'; out.write_text('',encoding='utf8')
    for sid in DEV_IDS:
        sc=by[sid]; ig=run_ig(sc); prop=candidate_for(sc,expansion=0,time_limit=12.0,execute=False); selected=False; decision='keep_ig'; plan_exec=None; t=time.perf_counter()
        if prop.get('solver_positive') and (prop.get('actual_execution') or {}).get('specs'):
            x=torch.tensor([feat({'scenario_id':sid,'status':prop.get('status'),'ig':prop.get('ig'),'solver':prop.get('solver'),'free_keys':prop.get('free_keys'),'actual_execution':prop.get('actual_execution'),'coupling_label':sc.metadata.get('row',{}).get('coupling_label')})[0]],dtype=torch.float32)
            prob=float(torch.sigmoid(model(x)).item()); selected=prob>=.5; decision='select_plan' if selected else 'keep_ig'
            if selected:
                env=pipe.make_env(sc,max_steps=100); plan_exec=execute_solver_plan_then_ig(env,prop['actual_execution']['specs'],prop['solver'].get('schedule') or [],max_steps=100)
                if not plan_exec.get('explicit_valid'): decision='fallback_ig'; selected=False
        else: prob=0.0
        chosen=plan_exec if selected else ig; row={'scenario_id':sid,'coupling_label':sc.metadata.get('row',{}).get('coupling_label'),'ig':ig,'c48':chosen,'decision':decision,'plan_probability':prob,'solver_status':prop.get('status'),'solver_J':(prop.get('solver') or {}).get('J'),'runtime_seconds':time.perf_counter()-t,'formal_test_accessed':False}
        rows.append(row); out.open('a',encoding='utf8').write(json.dumps(row,ensure_ascii=False,default=str)+'\n')
    def avg(a): return sum(float(x) for x in a)/len(a)
    groups={}
    for r in rows: groups.setdefault('coupled' if 'coupl' in str(r['coupling_label']).lower() else 'independent',[]).append(r)
    summary={'count':len(rows),'IG_mean_J':avg([r['ig']['J'] for r in rows]),'C48_mean_J':avg([r['c48']['J'] for r in rows]),'selected_plan_count':sum(r['decision']=='select_plan' for r in rows),'groups':{g:{'count':len(v),'IG_mean_J':avg([x['ig']['J'] for x in v]),'C48_mean_J':avg([x['c48']['J'] for x in v]),'feasible':sum(bool(x['c48'].get('feasible')) for x in v),'truncated':sum(bool(x['c48'].get('truncated')) for x in v)} for g,v in groups.items()},'formal_test_accessed':False}
    (OUT/'dev_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8'); return summary

if __name__=='__main__':
    m,meta=train(); print(json.dumps(meta,ensure_ascii=False)); print(json.dumps(evaluate(m),ensure_ascii=False))

