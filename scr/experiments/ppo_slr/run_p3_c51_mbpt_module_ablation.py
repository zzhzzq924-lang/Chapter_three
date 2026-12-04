"""P3-C51 fixed six-module ablation on the sealed C50 MB+PT manifest."""
from __future__ import annotations
import copy, hashlib, json, os, random, sys, time, traceback
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
import run_p3_c49_formal_comparison_100 as c49
from run_p3_c47_rp1_solver_guided_block_candidate import candidate_for, conflict_block, solve_full_schedule, execute_solver_plan_then_ig, run_ig
from run_p3_c48_rp1_leak_free_masked_ppo import MaskedPlanPolicy, proposal_observation, vector
from fjsp_parser import load_fjsp_instance

OUT=ROOT/'results/p3_c51_mbpt_module_ablation'; OUT.mkdir(parents=True,exist_ok=True)
MAN=ROOT/'results/p3_c50_formal_comparison_150/formal_manifest_150.json'; MAX_STEPS=100; LIMIT=12.0; THRESHOLD=.5
GROUPS=['A0_FULL','A1_WO_GRAPH','A2_WO_JOINT','A3_WO_POLICY','A4_WO_RESERVATION','A5_WO_PPO']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_scenarios():
    out=[]
    for r in json.loads(MAN.read_text(encoding='utf8'))['scenarios']:
        inst=load_fjsp_instance(str(ROOT/'data'/f"{r['base_instance']}.txt")); out.append(type('S',(),{'scenario_id':r['scenario_id'],'instance_name':r['base_instance'],'metadata':{'instance':inst,'original_schedule':copy.deepcopy(r['original_schedule']),'disturbance_event':copy.deepcopy(r['event']),'row':r}})())
    return out
def metrics(x): return {k:x.get(k) for k in ('makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count')}
def ig_result(sc):
    _,x=run_ig(sc); return x
def supervised_only():
    src=ROOT/'results/p3_c48_rp1_leak_free/training_proposals.jsonl'; rows=[json.loads(x) for x in src.read_text(encoding='utf8').splitlines() if x.strip()]
    fams=sorted({r['family_id'] for r in rows}); val=set(fams[::5]); tr=[r for r in rows if r['family_id'] not in val]
    model=MaskedPlanPolicy(); opt=torch.optim.Adam(model.parameters(),lr=2e-3); X=torch.tensor([vector(r['observation']) for r in tr],dtype=torch.float32); y=torch.tensor([r['label'] for r in tr],dtype=torch.float32); mask=torch.tensor([r['observation']['plan_mask'] for r in tr],dtype=torch.float32); logs=[]
    for e in range(1,201):
        z=model.logits(X); loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y,reduction='none'); loss=(loss*mask).sum()/mask.sum().clamp_min(1); opt.zero_grad(); loss.backward(); opt.step()
        if e in (1,50,100,200): logs.append({'epoch':e,'loss':float(loss.detach())})
    ck=OUT/'supervised_only.pt'; torch.save({'state_dict':model.state_dict(),'seed':48481,'epochs':200,'features':getattr(model,'features',None)},ck); (OUT/'supervised_only_training.json').write_text(json.dumps({'epochs':200,'train_rows':len(tr),'validation_families':len(val),'logs':logs,'sha256':sha(ck)},indent=2),encoding='utf8'); model.eval(); return model
def specs_from(proposal): return (proposal.get('actual_execution') or {}).get('specs') or []
def safe_obs(proposal, sc):
    if str(sc.scenario_id).lower().startswith('mk'): return proposal_observation(proposal,sc)
    tmp=copy.copy(sc); tmp.scenario_id=f"{sc.metadata['row'].get('base_instance','mk00')}_{sc.scenario_id}"; return proposal_observation(proposal,tmp)
def direct_reservation(sc,specs):
    env=pipe.make_env(sc,max_steps=MAX_STEPS); actions=[]
    for spec in specs:
        found=None
        for _ in range(MAX_STEPS-env.step_count):
            moves=env.get_candidate_actions(); mask=env.get_action_mask(); target=str(spec.get('operation_id'))
            for i,m in enumerate(moves):
                if not mask[i] or str(getattr(m,'operation_id',''))!=target: continue
                if str(m.action_type)!=str(spec.get('action_type')) or int(m.target_machine)!=int(spec.get('target_machine')): continue
                if int(m.insertion_start)!=int(spec.get('insertion_start')) or int(m.insertion_end)!=int(spec.get('insertion_end')): continue
                found=i; break
            if found is not None: break
            legal=[i for i,v in enumerate(mask) if v]
            if not legal: return None,'no_legal_action'
            # execute IG-like first legal action only to advance to the exact reserved state
            env.step(legal[0])
        if found is None: return None,'exact_spec_unavailable'
        actions.append({'step':env.step_count,'operation_id':target,'action_type':spec.get('action_type'),'target_machine':spec.get('target_machine')}); env.step(found)
    f=env.final_result(); return f,None
def execute_group(group,sc,proposal,model=None):
    t=time.perf_counter(); ig=ig_result(sc); decision='KEEP_IG'; fallback=''; plan=proposal; actual=None; prob=0.0
    if group=='A2_WO_JOINT': return {'J':ig.get('J'),'feasible':ig.get('feasible'),'truncated':ig.get('truncated'),'steps':ig.get('steps'),'metrics':metrics(ig),'decision':'KEEP_IG_NO_JOINT','plan_mask':0,'fallback_reason':'joint_disabled','runtime_seconds':time.perf_counter()-t,'actions':ig.get('actions'),'final_schedule':ig.get('schedule')}
    if group=='A1_WO_GRAPH':
        # fixed-size deterministic replacement block; selection never uses J or policy output
        base=pipe.make_env(sc,max_steps=MAX_STEPS); block=conflict_block(base,ig.get('schedule') or [],0); allowed=sorted(set(tuple(k) for k in getattr(base.context,'remaining_keys',[]))); seed=int(hashlib.sha256(("202651:"+sc.scenario_id).encode()).hexdigest()[:8],16); rng=random.Random(seed); rng.shuffle(allowed); repl=sorted(allowed[:len(block)]); sol=solve_full_schedule(base,time_limit=LIMIT,fixed_schedule=ig.get('schedule'),hint_schedule=ig.get('schedule'),free_keys=repl,objective_upper_bound=int(round(float(ig.get('J',0))*1000)),optimize=True); orig={(int(o['job_id']),int(o['op_id'])):o for o in base.original_schedule}; smap={(int(o['job_id']),int(o['op_id'])):o for o in sol.get('schedule',[])}; specs=[]
        for k in repl:
            if k not in smap or k not in orig: continue
            o,n=smap[k],orig[k]; typ='ALT_MACHINE_INSERT' if int(o['machine_id'])!=int(n['machine_id']) else ('KEEP_RIGHT_SHIFT' if int(o['start_time'])>=int(n['start_time']) else 'LOCAL_REINSERT'); specs.append({'operation_id':f'J{k[0]}-O{k[1]}','action_type':typ,'target_machine':int(o['machine_id']),'insertion_start':int(o['start_time']),'insertion_end':int(o['end_time'])})
        plan={'status':'W_O_GRAPH_SOLVED','solver':sol,'actual_execution':{'specs':specs},'wo_graph_original_block':block,'wo_graph_replacement_block':repl}
    if group=='A3_WO_POLICY': threshold=True
    elif group in ('A0_FULL','A4_WO_RESERVATION','A5_WO_PPO'): threshold=bool(model and group=='A5_WO_PPO' and safe_obs(plan,sc).get('plan_mask') and torch.sigmoid(model.logits(torch.tensor([vector(safe_obs(plan,sc))],dtype=torch.float32))).item()>=THRESHOLD) if group=='A5_WO_PPO' else bool(safe_obs(plan,sc).get('plan_mask'))
    else: threshold=True
    specs=specs_from(plan); mask=bool(threshold and specs); prob=float(torch.sigmoid(model.logits(torch.tensor([vector(safe_obs(plan,sc))],dtype=torch.float32))).item()) if model and specs else 0.0
    if mask:
        if group=='A4_WO_RESERVATION':
            actual,err=direct_reservation(sc,specs)
            if actual is not None and actual.get('feasible'): decision='RESERVATION_EXECUTION'
            else: fallback=err or 'reservation_guard_failure'; decision='KEEP_IG_FALLBACK'
        else:
            env=pipe.make_env(sc,max_steps=MAX_STEPS); actual=execute_solver_plan_then_ig(env,specs,(plan.get('solver') or {}).get('schedule') or [],max_steps=MAX_STEPS)
            if actual.get('explicit_valid') and actual.get('feasible'): decision='SOLVER_GUIDED_PLAN' if group!='A3_WO_POLICY' else 'DIRECT_ACCEPT'
            else: fallback=actual.get('error','invalid_plan'); decision='KEEP_IG_FALLBACK'
    chosen=actual if decision not in ('KEEP_IG_FALLBACK','KEEP_IG') and actual else ig
    return {'J':chosen.get('J'),'feasible':bool(chosen.get('feasible')),'truncated':bool(chosen.get('truncated')),'steps':chosen.get('steps'),'metrics':metrics(chosen),'decision':decision,'plan_mask':int(mask),'plan_probability':prob,'fallback_reason':fallback,'solver_status':plan.get('status'),'solver_proxy_J':(plan.get('solver') or {}).get('J'),'runtime_seconds':time.perf_counter()-t,'actions':chosen.get('actions'),'final_schedule':chosen.get('final_schedule') or chosen.get('schedule'),'proposal_specs':specs}
def main():
    import argparse; ap=argparse.ArgumentParser(); ap.add_argument('--resume',action='store_true'); args=ap.parse_args(); scenarios=load_scenarios(); model_ppo=supervised_only(); out=OUT/'ablation_results_900.jsonl'; done=set()
    if args.resume and out.exists():
        for line in out.read_text(encoding='utf8').splitlines():
            try: z=json.loads(line); done.add((z['method'],z['scenario_id']))
            except: pass
    with out.open('a',encoding='utf8') as fh:
        for sc in scenarios:
            cache=candidate_for(sc,expansion=0,time_limit=LIMIT,execute=False)
            for group in GROUPS:
                if (group,sc.scenario_id) in done: continue
                try:
                    x=execute_group(group,sc,cache,model_ppo); row={'method':group,'scenario_id':sc.scenario_id,'base_instance':sc.metadata['row'].get('base_instance'),'parent_composite_id':sc.metadata['row'].get('parent_composite_id'),'coupling_label':sc.metadata['row'].get('coupling_label'),'max_steps':MAX_STEPS,'formal_test_accessed':True,**x}
                except Exception as ex: row={'method':group,'scenario_id':sc.scenario_id,'status':'ERROR','error':repr(ex),'traceback':traceback.format_exc(),'formal_test_accessed':True}
                fh.write(json.dumps(row,ensure_ascii=False,default=str)+'\n'); fh.flush(); os.fsync(fh.fileno()); done.add((group,sc.scenario_id)); (OUT/'heartbeat.json').write_text(json.dumps({'completed':len(done),'expected':900,'method':group,'scenario_id':sc.scenario_id}),encoding='utf8')
    print('completed',len(done))
if __name__=='__main__': main()

