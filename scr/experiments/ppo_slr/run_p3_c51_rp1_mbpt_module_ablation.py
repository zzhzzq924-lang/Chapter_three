"""P3-C51-RP1 corrected ablation runner.

This entry point deliberately leaves the original C51 results untouched.  It
separates the frozen C48-RP1 PPO model from the supervised-only checkpoint and
applies one-module-at-a-time switches at the proposal/decision boundary.
"""
from __future__ import annotations
import copy, hashlib, json, os, random, sys, time, traceback
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
import run_p3_c49_formal_comparison_100 as c49
from run_p3_c47_rp1_solver_guided_block_candidate import (candidate_for, conflict_block, solve_full_schedule,
    execute_solver_plan_then_ig, run_ig)
from run_p3_c48_rp1_leak_free_masked_ppo import MaskedPlanPolicy, proposal_observation, vector
from greedy_residual_observation import build_greedy_residual_observation_from_env
from fjsp_parser import load_fjsp_instance

OUT=ROOT/'results/p3_c51_rp1_mbpt_module_ablation'; OUT.mkdir(parents=True,exist_ok=True)
MAN=ROOT/'results/p3_c50_formal_comparison_150/formal_manifest_150.json'; CK=ROOT/'results/p3_c48_rp1_leak_free/c48_rp1_masked_ppo.pt'
MAX_STEPS=100; LIMIT=12.0; THRESHOLD=.5; EXPECTED_PPO_SHA='09e3a50426c848a0ad40cdefc517dd5e676ce903e375c835ce05899c56ad0152'
GROUPS=['A0_FULL','A1_WO_GRAPH','A2_WO_JOINT','A3_WO_POLICY','A4_WO_RESERVATION','A5_WO_PPO']

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def metrics(x): return {k:x.get(k) for k in ('makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count')}
def load_scenarios(rows=None):
    rows=rows if rows is not None else json.loads(MAN.read_text(encoding='utf8'))['scenarios']; out=[]
    for r in rows:
        inst=load_fjsp_instance(str(ROOT/'data'/f"{r['base_instance']}.txt")); out.append(type('S',(),{'scenario_id':r['scenario_id'],'instance_name':r['base_instance'],'metadata':{'instance':inst,'original_schedule':copy.deepcopy(r['original_schedule']),'disturbance_event':copy.deepcopy(r['event']),'row':r}})())
    return out

def load_ppo():
    actual=sha(CK)
    if actual!=EXPECTED_PPO_SHA: raise RuntimeError(f'PPO checkpoint hash mismatch: {actual} != {EXPECTED_PPO_SHA}')
    m=MaskedPlanPolicy(); state=torch.load(CK,map_location='cpu',weights_only=False); m.load_state_dict(state['state_dict'],strict=True); m.eval(); return m,actual

def supervised_only():
    ck=OUT/'supervised_only.pt'; logp=OUT/'supervised_only_training.json'
    if ck.exists() and logp.exists():
        m=MaskedPlanPolicy(); st=torch.load(ck,map_location='cpu',weights_only=False); m.load_state_dict(st['state_dict'],strict=True); m.eval(); return m,sha(ck),json.loads(logp.read_text(encoding='utf8'))
    src=ROOT/'results/p3_c48_rp1_leak_free/training_proposals.jsonl'; rows=[json.loads(x) for x in src.read_text(encoding='utf8').splitlines() if x.strip()]
    random.seed(48481); torch.manual_seed(48481); fams=sorted({r['family_id'] for r in rows}); val=set(fams[::5]); tr=[r for r in rows if r['family_id'] not in val]; va=[r for r in rows if r['family_id'] in val]
    m=MaskedPlanPolicy(); opt=torch.optim.Adam(m.parameters(),lr=2e-3); X=torch.tensor([vector(r['observation']) for r in tr],dtype=torch.float32); y=torch.tensor([r['label'] for r in tr],dtype=torch.float32); mask=torch.tensor([r['observation']['plan_mask'] for r in tr],dtype=torch.float32); logs=[]
    for e in range(1,201):
        z=m.logits(X); loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y,reduction='none'); loss=(loss*mask).sum()/mask.sum().clamp_min(1); opt.zero_grad(); loss.backward(); gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),5.0)); opt.step()
        if e in (1,50,100,200): logs.append({'epoch':e,'loss':float(loss.detach()),'grad_norm':gn})
    torch.save({'state_dict':m.state_dict(),'seed':48481,'epochs':200,'train_families':sorted(set(fams)-val),'validation_families':sorted(val)},ck); payload={'seed':48481,'epochs':200,'train_rows':len(tr),'validation_rows':len(va),'train_families':len(set(fams)-val),'validation_families':len(val),'logs':logs,'sha256':sha(ck)}; logp.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8'); m.eval(); return m,sha(ck),payload

def safe_obs(proposal,sc):
    if str(sc.scenario_id).lower().startswith('mk'): return proposal_observation(proposal,sc)
    tmp=copy.copy(sc); tmp.scenario_id=f"{sc.metadata['row'].get('base_instance','mk00')}_{sc.scenario_id}"; return proposal_observation(proposal,tmp)
def specs_from(p): return (p.get('actual_execution') or {}).get('specs') or []
def legacy_cache():
    """Reuse only the frozen pre-execution proposal from old C51 traces.

    This avoids re-solving an identical proposal for A0/A3/A4/A5.  The new
    runner still executes every group in an independent environment; A1 always
    builds its own replacement block.
    """
    p=ROOT/'results/p3_c51_mbpt_module_ablation/ablation_results_900.jsonl'
    out={}
    if not p.exists(): return out
    for line in p.read_text(encoding='utf8').splitlines():
        try:
            r=json.loads(line); sid=r.get('scenario_id'); specs=r.get('proposal_specs') or []
            if sid and specs and r.get('solver_status'):
                out[sid]={'status':r.get('solver_status'),'solver':{'schedule':r.get('final_schedule') or [],'J':r.get('solver_proxy_J')},'actual_execution':{'specs':specs},'legacy_proposal_reused':True}
        except Exception: pass
    return out
def ig_result(sc): _,x=run_ig(sc); return x

def policy_decision(group,eligible,prob,model_role):
    """Pure decision boundary used by runner and unit tests."""
    if not eligible: return {'accept':False,'reason':'mask_or_specs_false'}
    if group=='A3_WO_POLICY': return {'accept':True,'reason':'policy_removed_direct_eligible'}
    if group not in ('A0_FULL','A1_WO_GRAPH','A4_WO_RESERVATION','A5_WO_PPO'): return {'accept':False,'reason':'non_policy_variant'}
    return {'accept':bool(prob is not None and prob>=THRESHOLD),'reason':f'{model_role}_threshold_{THRESHOLD}'}

def _specs_from_solution(base,sol,block):
    orig={(int(o['job_id']),int(o['op_id'])):o for o in base.original_schedule}; smap={(int(o['job_id']),int(o['op_id'])):o for o in sol.get('schedule',[])}; specs=[]
    for k in [tuple(k) for k in base.context.remaining_keys if tuple(k) in set(block)]:
        o,n=smap.get(k),orig.get(k)
        if not o or not n: continue
        typ='ALT_MACHINE_INSERT' if int(o['machine_id'])!=int(n['machine_id']) else ('KEEP_RIGHT_SHIFT' if int(o['start_time'])>=int(n['start_time']) else 'LOCAL_REINSERT')
        specs.append({'operation_id':f'J{k[0]}-O{k[1]}','action_type':typ,'target_machine':int(o['machine_id']),'insertion_start':int(o['start_time']),'insertion_end':int(o['end_time'])})
    return specs

def replacement_plan(sc,ig):
    base=pipe.make_env(sc,max_steps=MAX_STEPS); original_block=conflict_block(base,ig.get('schedule') or [],0); frozen=set(base.context.frozen_keys)|set(base.context.locked_keys); allowed=sorted(set(tuple(k) for k in base.context.all_repair_keys)-frozen); k=len(original_block); seed=int(hashlib.sha256(('202651:'+sc.scenario_id).encode()).hexdigest()[:8],16); rng=random.Random(seed); rng.shuffle(allowed); repl=sorted(allowed[:k]); sol=solve_full_schedule(base,time_limit=LIMIT,fixed_schedule=ig.get('schedule'),hint_schedule=ig.get('schedule'),free_keys=repl,objective_upper_bound=int(round(float(ig.get('J',0))*1000)),optimize=True)
    specs=_specs_from_solution(base,sol,repl); return {'status':'WO_GRAPH_SOLVED','solver':sol,'actual_execution':{'specs':specs},'wo_graph_original_block':[list(x) for x in original_block],'wo_graph_replacement_block':[list(x) for x in repl],'block_size_equal':len(original_block)==len(repl),'allowed_size':len(allowed)}

def direct_reservation(sc,specs):
    env=pipe.make_env(sc,max_steps=MAX_STEPS); actions=[]; idx=0; started=time.perf_counter()
    while not env.done and env.step_count<MAX_STEPS:
        if time.perf_counter()-started>90.0:
            return {'explicit_valid':False,'feasible':False,'truncated':False,'repair_complete':False,'remaining':None,'J':None,'steps':env.step_count,'actions':actions,'final_schedule':None,'error':'reservation_wall_timeout'}
        moves=env.get_candidate_actions(); mask=env.get_action_mask(); found=None
        if idx<len(specs):
            spec=specs[idx]
            for i,m in enumerate(moves):
                if mask[i] and str(m.operation_id)==str(spec.get('operation_id')) and str(m.action_type)==str(spec.get('action_type')) and int(m.target_machine)==int(spec.get('target_machine')) and int(m.insertion_start)==int(spec.get('insertion_start')) and int(m.insertion_end)==int(spec.get('insertion_end')): found=i; break
        if found is not None:
            _,_,done,_=env.step(found); actions.append({'step':env.step_count-1,'reserved':True,'spec':spec}); idx+=1
        else:
            # A non-预约 environment must not execute an arbitrary action to
            # manufacture the reserved state.  If the exact semantic move is
            # not currently legal, record the guard failure and fall back to
            # IG in the caller.
            return {'explicit_valid':False,'feasible':False,'truncated':False,'repair_complete':False,'remaining':None,'J':None,'steps':env.step_count,'actions':actions,'final_schedule':None,'error':'exact_spec_unavailable'}
        if done: break
    f=env.final_result(); remaining=sum(k not in env.context.completed_keys for k in env.context.remaining_keys); feasible=bool(f.get('final_feasible_by_constraints',f.get('feasible'))); ok=bool(idx==len(specs) and env.done and not f.get('truncated') and remaining==0 and feasible)
    return {'explicit_valid':ok,'feasible':feasible,'truncated':bool(f.get('truncated')),'repair_complete':bool(f.get('repair_complete')),'remaining':remaining,'J':f.get('final_J',f.get('J')),'steps':env.step_count,'actions':actions,'final_schedule':f.get('final_schedule'),'error':None if ok else ('exact_spec_unavailable' if idx<len(specs) else 'reservation_completion_guard')}

def execute(group,sc,proposal,ppo,sup,ppo_sha,sup_sha,ig=None):
    t=time.perf_counter(); ig=ig if ig is not None else ig_result(sc); plan=proposal; role='none'; model=None
    if group=='A2_WO_JOINT': return {'J':ig.get('J'),'feasible':ig.get('feasible'),'truncated':ig.get('truncated'),'steps':ig.get('steps'),'metrics':metrics(ig),'decision':'KEEP_IG_NO_JOINT','plan_mask':0,'eligible':False,'accepted':False,'executed':False,'model_role':'none','model_sha':None,'fallback_reason':'joint_disabled','runtime_seconds':time.perf_counter()-t,'actions':ig.get('actions'),'final_schedule':ig.get('schedule')}
    if group=='A1_WO_GRAPH': plan=replacement_plan(sc,ig)
    if group=='A3_WO_POLICY': role='none'
    elif group=='A5_WO_PPO': role='supervised_only'; model=sup
    else: role='frozen_c48_ppo'; model=ppo
    obs=safe_obs(plan,sc); specs=specs_from(plan); eligible=bool(obs.get('plan_mask')) and bool(specs); prob=None
    if model is not None and eligible:
        with torch.no_grad(): prob=float(torch.sigmoid(model.logits(torch.tensor([vector(obs)],dtype=torch.float32))).item())
    dec=policy_decision(group,eligible,prob,role); actual=None; fallback=''
    if dec['accept']:
        if group=='A4_WO_RESERVATION': actual=direct_reservation(sc,specs)
        else:
            env=pipe.make_env(sc,max_steps=MAX_STEPS); actual=execute_solver_plan_then_ig(env,specs,(plan.get('solver') or {}).get('schedule') or [],max_steps=MAX_STEPS)
        if actual.get('explicit_valid') and actual.get('feasible'): decision='DIRECT_ACCEPT' if group=='A3_WO_POLICY' else 'SOLVER_GUIDED_PLAN'
        else: fallback=actual.get('error','invalid_plan'); decision='KEEP_IG_FALLBACK'
    else: decision='KEEP_IG_REJECT'
    chosen=actual if decision not in ('KEEP_IG_FALLBACK','KEEP_IG_REJECT') and actual else ig
    return {'J':chosen.get('J'),'feasible':bool(chosen.get('feasible')),'truncated':bool(chosen.get('truncated')),'steps':chosen.get('steps'),'metrics':metrics(chosen),'decision':decision,'plan_mask':int(bool(obs.get('plan_mask'))),'eligible':eligible,'accepted':bool(dec['accept']),'executed':bool(actual and decision not in ('KEEP_IG_FALLBACK','KEEP_IG_REJECT')),'plan_probability':prob,'threshold':None if group=='A3_WO_POLICY' else THRESHOLD,'model_role':role,'model_sha':ppo_sha if role=='frozen_c48_ppo' else (sup_sha if role=='supervised_only' else None),'fallback_reason':fallback,'solver_status':plan.get('status'),'solver_proxy_J':(plan.get('solver') or {}).get('J'),'runtime_seconds':time.perf_counter()-t,'actions':chosen.get('actions'),'final_schedule':chosen.get('final_schedule') or chosen.get('schedule'),'proposal_specs':specs,'plan_hash':hashlib.sha256(json.dumps(plan,sort_keys=True,default=str).encode()).hexdigest()}

def run_rows(scenarios,formal=False,resume=False):
    ppo,ppo_sha=load_ppo(); sup,sup_sha,sup_log=supervised_only(); out=OUT/('ablation_results_900.jsonl' if formal else 'dev_validation_10.jsonl'); done=set()
    if resume and out.exists():
        for line in out.read_text(encoding='utf8').splitlines():
            try: z=json.loads(line); done.add((z['method'],z['scenario_id']))
            except Exception: pass
    legacy=legacy_cache()
    with out.open('a',encoding='utf8') as fh:
        for sc in scenarios:
            missing=[g for g in GROUPS if (g,sc.scenario_id) not in done]
            if not missing: continue
            ig_cached=ig_result(sc)
            cache=legacy.get(sc.scenario_id) or candidate_for(sc,expansion=0,time_limit=LIMIT,execute=False)
            for group in missing:
                if (group,sc.scenario_id) in done: continue
                try: x=execute(group,sc,cache,ppo,sup,ppo_sha,sup_sha,ig=ig_cached); row={'method':group,'scenario_id':sc.scenario_id,'base_instance':sc.metadata['row'].get('base_instance'),'parent_composite_id':sc.metadata['row'].get('parent_composite_id'),'coupling_label':sc.metadata['row'].get('coupling_label'),'max_steps':MAX_STEPS,'formal_test_accessed':bool(formal),**x}
                except Exception as ex: row={'method':group,'scenario_id':sc.scenario_id,'status':'ERROR','error':repr(ex),'traceback':traceback.format_exc(),'formal_test_accessed':bool(formal)}
                fh.write(json.dumps(row,ensure_ascii=False,default=str)+'\n'); fh.flush(); os.fsync(fh.fileno()); done.add((group,sc.scenario_id))
    return out,ppo_sha,sup_sha

def main():
    import argparse; ap=argparse.ArgumentParser(); ap.add_argument('--validate10',action='store_true'); ap.add_argument('--formal',action='store_true'); ap.add_argument('--resume',action='store_true'); args=ap.parse_args()
    if not (args.validate10 or args.formal): raise SystemExit('use --validate10 first, then --formal')
    allrows=json.loads(MAN.read_text(encoding='utf8'))['scenarios']; scenarios=load_scenarios(allrows[:10] if args.validate10 else allrows); out,ps,ss=run_rows(scenarios,formal=args.formal,resume=args.resume)
    result={'mode':'formal' if args.formal else 'validate10','scenario_count':len(scenarios),'expected_records':len(scenarios)*6,'result_file':str(out),'ppo_sha256':ps,'supervised_sha256':ss,'record_count':len(out.read_text(encoding='utf8').splitlines())}; (OUT/('rp1_formal_summary.json' if args.formal else 'rp1_validation_summary.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8'); print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__': main()

