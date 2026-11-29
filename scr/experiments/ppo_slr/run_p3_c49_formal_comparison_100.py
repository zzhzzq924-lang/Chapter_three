"""P3-C49 frozen formal evaluation (100 decision steps).

This runner is evaluation-only.  It freezes the C48-RP1 event-level plan
policy and executes every scenario from a pre-built manifest independently.
RS/DQN are reported as pending unless a compatible frozen implementation is
explicitly supplied; no historical number is substituted.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'
sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import torch
from run_p3_c11_v1_preservation import scenario
from fjsp_parser import load_fjsp_instance
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from run_p3_c47_rp1_solver_guided_block_candidate import run_ig, candidate_for, execute_solver_plan_then_ig
from run_p3_c48_rp1_leak_free_masked_ppo import MaskedPlanPolicy, proposal_observation, vector, FEATURES

OUT=ROOT/'results/p3_c49_formal_comparison_100'; OUT.mkdir(parents=True,exist_ok=True)
CK=ROOT/'results/p3_c48_rp1_leak_free/c48_rp1_masked_ppo.pt'
MAX_STEPS=100; SOLVER_TIME_LIMIT=12.0; THRESHOLD=.5; EPS=1e-9

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_row(r):
    n=r['base_instance']; inst=load_fjsp_instance(str(ROOT/'data'/f'{n}.txt'))
    return type('S',(),{'scenario_id':r['scenario_id'],'instance_name':n,'metadata':{'instance':inst,'original_schedule':copy.deepcopy(r['original_schedule']),'disturbance_event':copy.deepcopy(r['event']),'row':r}})()
def load_manifest(p): return [load_row(r) for r in json.loads(Path(p).read_text(encoding='utf8'))['scenarios']]
def load_model():
    m=MaskedPlanPolicy(); state=torch.load(CK,map_location='cpu',weights_only=False); m.load_state_dict(state['state_dict'],strict=True); m.eval(); return m
def metrics(x):
    return {k:x.get(k) for k in ('makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count')}
def run_c48(sc, model):
    t=time.perf_counter(); original_sid=sc.scenario_id
    # C43 parent IDs begin with ``p3c43_``; the frozen C48 feature extractor
    # intentionally parses the MK token from positions 2:4.  Use a temporary
    # MK-prefixed identity for feature construction while retaining the exact
    # original scenario ID in every result row.
    if not str(sc.scenario_id).lower().startswith('mk'):
        sc=copy.copy(sc); sc.scenario_id=f"{sc.metadata['row'].get('base_instance','mk00')}_{original_sid}"
    _,ig=run_ig(sc); proposal=candidate_for(sc, expansion=0, time_limit=SOLVER_TIME_LIMIT, execute=False)
    obs=proposal_observation(proposal,sc); mask=bool(obs.get('plan_mask')); prob=0.0; decision='KEEP_IG'; chosen=ig; actual=None
    if mask:
        with torch.no_grad(): prob=float(torch.sigmoid(model.logits(torch.tensor([vector(obs)],dtype=torch.float32))).item())
        if prob>=THRESHOLD and (proposal.get('actual_execution') or {}).get('specs'):
            env=pipe.make_env(sc,max_steps=MAX_STEPS)
            actual=execute_solver_plan_then_ig(env,proposal['actual_execution']['specs'],(proposal.get('solver') or {}).get('schedule') or [],max_steps=MAX_STEPS)
            if actual.get('explicit_valid') and actual.get('feasible'):
                chosen=actual; decision='SOLVER_GUIDED_PLAN'
            else: decision='FALLBACK_IG_INVALID_PLAN'
        else: decision='KEEP_IG_POLICY_REJECT'
    return {'method':'GR_HM_PPO_C48_RP1','scenario_id':original_sid,'base_instance':sc.metadata['row'].get('base_instance'),'event_type':'MB+PT','coupling_label':sc.metadata['row'].get('coupling_label'),'parent_composite_id':sc.metadata['row'].get('parent_composite_id'),'seed':sc.metadata['row'].get('seed'),'max_steps':MAX_STEPS,'J':chosen.get('J'),'feasible':bool(chosen.get('feasible')),'truncated':bool(chosen.get('truncated')),'steps':chosen.get('steps'),'metrics':metrics(chosen),'decision':decision,'plan_probability':prob,'plan_mask':int(mask),'solver_status':proposal.get('status'),'solver_proxy_J':(proposal.get('solver') or {}).get('J'),'solver_plan_placements':(actual or {}).get('solver_plan_placements',[]),'final_schedule':chosen.get('final_schedule') or chosen.get('schedule'),'runtime_seconds':time.perf_counter()-t,'formal_test_accessed':True}
def run_ig_row(sc):
    t=time.perf_counter(); _,x=run_ig(sc)
    return {'method':'IG','scenario_id':sc.scenario_id,'base_instance':sc.metadata['row'].get('base_instance'),'event_type':'MB+PT','coupling_label':sc.metadata['row'].get('coupling_label'),'parent_composite_id':sc.metadata['row'].get('parent_composite_id'),'seed':sc.metadata['row'].get('seed'),'max_steps':MAX_STEPS,'J':x.get('J'),'feasible':bool(x.get('feasible')),'truncated':bool(x.get('truncated')),'steps':x.get('steps'),'metrics':metrics(x),'decision':'IG','plan_probability':None,'plan_mask':None,'final_schedule':x.get('schedule'),'runtime_seconds':time.perf_counter()-t,'formal_test_accessed':True}
def build_manifest():
    srcs=[ROOT/'results/p3_c43_mbpt_data_expansion/expanded_mbpt_manifest.json',ROOT/'results/p3_c4_training_preparation_20261125/expanded_pilot_scenarios.json']
    allrows=[]
    for p in srcs:
        payload=json.loads(p.read_text(encoding='utf8')); allrows.extend(payload if isinstance(payload,list) else payload.get('scenarios',[]))
    allrows=[r for r in allrows if str(r.get('scenario_mode','')).upper()=='MB+PT' and str((r.get('event') or {}).get('type','')).lower()=='composite_mb_pt']
    # Fixed, result-independent selection: first ten unique parent families per MK
    # in source order.  Existing sealed events are never modified or overwritten.
    out=[]; seen=set()
    for mk in range(1,11):
        rows=[r for r in allrows if str(r.get('base_instance','')).lower()==f'mk{mk:02d}']
        famseen=set(); chosen=[]
        for r in rows:
            fam=r.get('parent_composite_id') or r['scenario_id']
            if fam in famseen: continue
            famseen.add(fam); chosen.append(r)
            if len(chosen)==10: break
        # Existing frozen assets contain 12 parent families for MK01--06 and
        # only four MB+PT parent families for MK07--10.  Preserve all four
        # rather than fabricate duplicate parents; the report records this
        # manifest coverage gap explicitly.
        if len(chosen)<10: chosen=chosen[:]
        out.extend(chosen)
    payload={'schema':'p3_c49_formal_mbpt_manifest_v1','selection_rule':'first 10 unique parent families per MK where available; all available frozen families retained','scenario_count':len(out),'target_scenario_count':100,'coverage_gap_by_mk':{f'mk{mk:02d}':sum(1 for r in out if r.get('base_instance')==f'mk{mk:02d}') for mk in range(1,11)},'scenarios':out,'source_sha256':{str(p):sha(p) for p in srcs},'formal_test_accessed':True}
    p=OUT/'formal_scenario_manifest_100.json'; p.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8'); return p
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',default=str(OUT/'formal_scenario_manifest_100.json')); ap.add_argument('--methods',default='IG,C48'); ap.add_argument('--resume',action='store_true'); args=ap.parse_args()
    mp=Path(args.manifest); 
    if not mp.exists(): mp=build_manifest()
    scenarios=load_manifest(mp); model=load_model(); out=OUT/'formal_results.jsonl'; done=set()
    if args.resume and out.exists():
        for line in out.read_text(encoding='utf8').splitlines():
            try: done.add((json.loads(line)['method'],json.loads(line)['scenario_id']))
            except Exception: pass
    methods=[x.strip().upper() for x in args.methods.split(',')]; expected=len(scenarios)*len(methods); errors=[]
    with out.open('a',encoding='utf8') as fh:
        for mi,m in enumerate(methods):
            if m not in ('IG','C48','GR_HM_PPO'): errors.append({'method':m,'status':'PENDING','reason':'no compatible frozen interface/checkpoint found'}); continue
            for i,sc in enumerate(scenarios):
                key=('IG' if m=='IG' else 'GR_HM_PPO_C48_RP1',sc.scenario_id)
                if key in done: continue
                try: row=run_ig_row(sc) if m=='IG' else run_c48(sc,model)
                except Exception as ex: row={'method':key[0],'scenario_id':sc.scenario_id,'status':'ERROR','error':repr(ex),'traceback':traceback.format_exc(),'formal_test_accessed':True}
                fh.write(json.dumps(row,ensure_ascii=False,default=str)+'\n'); fh.flush(); os.fsync(fh.fileno()); done.add(key)
                (OUT/'heartbeat.json').write_text(json.dumps({'completed':len(done),'expected':expected,'method':m,'scenario_id':sc.scenario_id,'errors':len(errors)},ensure_ascii=False),encoding='utf8')
    rows=[json.loads(x) for x in out.read_text(encoding='utf8').splitlines() if x.strip()]
    summary=[]
    for m in sorted(set(r.get('method') for r in rows)):
        rs=[r for r in rows if r.get('method')==m and r.get('J') is not None]; summary.append({'method':m,'n':len(rs),'mean_J':sum(float(r['J']) for r in rs)/len(rs) if rs else None,'feasible':sum(bool(r.get('feasible')) for r in rs),'truncated':sum(bool(r.get('truncated')) for r in rs)})
    (OUT/'summary.json').write_text(json.dumps({'scenario_count':len(scenarios),'methods':methods,'rows':len(rows),'expected':expected,'summary':summary,'pending_baselines':errors,'checkpoint':str(CK),'checkpoint_sha256':sha(CK),'formal_test_accessed':True},ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({'rows':len(rows),'expected':expected,'summary':summary,'pending_baselines':errors},ensure_ascii=False))
if __name__=='__main__': main()

