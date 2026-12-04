"""C41 fixed 12-scene, 100-step F0/F5/F10 forced acceptance experiment.

The global plan is frozen from F0 reference trajectories before any F5/F10
episode is run.  Scores are single-step right-shift completion proxies only;
they never use a complete episode outcome.
"""
import argparse, copy, hashlib, json, math, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'
sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
from greedy_candidate_oracle import evaluate_candidate
from relative_ig_acceptance_gate import RelativeIGAcceptanceGate
from run_p3_c41_minimal_gate_100 import load_v2

OUT=ROOT/'results/p3_c41_effective_learning'; OUT.mkdir(parents=True,exist_ok=True)
PLAN=OUT/'forced_acceptance_12_plan.json'; RESULTS=OUT/'forced_acceptance_12_results.jsonl'
ACTOR_HASH_EXPECTED='9c7d52d7f603e6d0e25b2a87a4e07569810330c63cbcb3a4a0ea88b9d38424fd'
IDS=[
 'mk07_td467_m2_d2_rho1.25_s20261149_MB_PT','mk08_td47_m1_d2_rho1.25_s20261153_MB_PT',
 'mk07_td21_m1_d2_rho1.25_s20269510','mk07_td467_m2_d2_rho1.25_s20261149_MB_only',
 'mk07_td467_m2_d2_rho1.25_s20261149_PT_only','mk08_td47_m1_d2_rho1.25_s20261153_PT_only',
 'mk08_td47_m1_d2_rho1.25_s20261153_MB_only','mk08_td47_m1_d4_rho1.25_s20261156_MB_only',
 'mk08_td47_m1_d2_rho2_s20261155_PT_only','mk07_td467_m2_d2_rho2_s20261151_MB_PT',
 'mk08_td47_m1_d2_rho2_s20261155_MB_PT','mk08_td2_m2_d2_rho1.25_s20279501',
]

def action_key(move):
    return {'operation_id':getattr(move,'operation_id',None),'action_type':getattr(move,'action_type',None),
            'target_machine':getattr(move,'target_machine',None),'original_machine':getattr(move,'original_machine',None),
            'insertion_start':getattr(move,'insertion_start',None),'insertion_end':getattr(move,'insertion_end',None)}

def scenario_map():
    ss=pipe.load_scenarios(pipe.DEV_MANIFEST); out=[]
    for sid in IDS:
        found=[s for s in ss if s.scenario_id==sid]
        if len(found)!=1: raise RuntimeError(f'missing fixed scenario {sid}')
        out.append(found[0])
    return out

def actor_move(env, actor):
    obs=build_greedy_residual_observation_from_env(env); ig=int(obs.greedy_flat_action_index)
    if any(obs.residual_flat_action_mask):
        out=actor.forward_observation(obs,deterministic=True,forced_gate_id=INTERVENE)
        proposal=int(out.flat_action_index)
    else: proposal=ig
    return obs,ig,proposal

def proxy_score(env, ig, proposal, gate):
    if proposal==ig or proposal<0 or proposal>=len(env.candidate_actions): return None
    if not bool(env.action_mask[proposal]): return None
    if gate._equivalent_next_state(env,ig,proposal): return None
    try:
        igm=env.candidate_actions[ig]; rm=env.candidate_actions[proposal]
        im,_,ie=evaluate_candidate(copy.deepcopy(env.context),igm,env.objective_weights)
        rmv,_,re=evaluate_candidate(copy.deepcopy(env.context),rm,env.objective_weights)
        if im is None or rmv is None or ie or re: return None
        gain=float(im['J'])-float(rmv['J'])
        return gain/(1.0+abs(float(im['J'])))
    except Exception:
        return None

def build_plan(actor, scenes, ah):
    gate=RelativeIGAcceptanceGate(max_steps=100,mode='G0')
    rows=[]
    for si,sc in enumerate(scenes,1):
        env=pipe.make_env(sc,max_steps=100); step=0
        while not env.done and env.step_count<100:
            obs,ig,proposal=actor_move(env,actor)
            score=proxy_score(env,ig,proposal,gate)
            if score is not None:
                move=env.candidate_actions[proposal]
                rows.append({'scenario_id':sc.scenario_id,'reference_step':env.step_count,'proposal_action':proposal,
                    'ig_action':ig,'score':score,'action':action_key(move),'proposal_legal':True,'non_equivalent':True})
            env.step(ig); step+=1
        print(json.dumps({'plan_scene':si,'scenario':sc.scenario_id,'rows':len(rows)},ensure_ascii=False),flush=True)
    rows.sort(key=lambda r:(-float(r['score']),r['scenario_id'],int(r['reference_step']),int(r['proposal_action'])))
    n=len(rows); k5=math.ceil(.05*n) if n else 0; k10=math.ceil(.10*n) if n else 0
    plan={'schema':'forced_acceptance_plan_v1','actor_hash':ah,'max_steps':100,'scenario_ids':IDS,
          'score_rule':'single_step_right_shift_proxy_normalized_gain; final_episode_J_never_used',
          'eligible_count':n,'K0':0,'K5':k5,'K10':k10,'rows':rows,'plan_sha256':None}
    raw=json.dumps(plan,ensure_ascii=False,sort_keys=True).encode(); plan['plan_sha256']=hashlib.sha256(raw).hexdigest()
    PLAN.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    return plan

def run_episode(sc,actor,ah,mode,plan_rows):
    env=pipe.make_env(sc,max_steps=100); gate=RelativeIGAcceptanceGate(max_steps=100,mode='G0')
    selected=[r for r in plan_rows if r['scenario_id']==sc.scenario_id]; used=set(); actions=[]; t0=time.perf_counter()
    while not env.done and env.step_count<100:
        obs,ig,proposal=actor_move(env,actor); eligible=proposal!=ig and proposal>=0 and proposal<len(env.candidate_actions) and bool(env.action_mask[proposal])
        score=proxy_score(env,ig,proposal,gate) if eligible else None
        execute=ig; forced=False; chosen=None
        if mode != 'F0' and mode.startswith('F') and eligible:
            key=action_key(env.candidate_actions[proposal])
            for i,r in enumerate(selected):
                if i in used: continue
                if r['action']==key:
                    execute=proposal; forced=True; chosen=r; used.add(i); break
        actions.append({'step':env.step_count,'ig_action':ig,'proposal_action':proposal,'executed_action':execute,
                        'proposal_legal':eligible,'non_equivalent':bool(eligible and score is not None),'score':score,
                        'forced_accept':forced,'planned_rank':(selected.index(chosen)+1 if chosen in selected else None),
                        'action':action_key(env.candidate_actions[proposal]) if eligible else None})
        env.step(int(execute))
    final=env.final_result(); return {'strategy':mode,'scenario_id':sc.scenario_id,'checkpoint_hash':ah,'max_steps':100,
        'J':final.get('final_J',final.get('J')),'feasible':bool(final.get('feasible')),'done':bool(env.done),
        'truncated':bool(final.get('truncated')),'repair_complete':bool(final.get('repair_complete')),
        'final_feasible_by_constraints':bool(final.get('final_feasible_by_constraints')),'steps':env.step_count,
        'planned_K':len(plan_rows),'actual_forced_accept_count':sum(a['forced_accept'] for a in actions),
        'proposal_count':sum(a['proposal_legal'] for a in actions),'runtime_seconds':time.perf_counter()-t0,
        'actions':actions,'formal_test_accessed':False}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--build-plan',action='store_true'); ap.add_argument('--strategies',default='F0,F5,F10'); args=ap.parse_args()
    actor,ah=load_v2()
    if ah!=ACTOR_HASH_EXPECTED: raise RuntimeError(f'actor hash mismatch: {ah}')
    scenes=scenario_map(); plan=build_plan(actor,scenes,ah) if args.build_plan or not PLAN.exists() else json.loads(PLAN.read_text(encoding='utf-8'))
    modes=[m.strip().upper() for m in args.strategies.split(',') if m.strip()]
    rows_by={'F0':[]}
    for mode in modes:
        if mode=='F0': continue
        if not (mode.startswith('F') and mode[1:].isdigit()): raise ValueError(f'bad strategy {mode}')
        quota=math.ceil(float(mode[1:])/100.0*plan['eligible_count']) if plan['eligible_count'] else 0
        rows_by[mode]=plan['rows'][:quota]
    existing={}
    if RESULTS.exists():
        for line in RESULTS.read_text(encoding='utf-8').splitlines():
            try:
                x=json.loads(line); existing[(x['strategy'],x['scenario_id'],x['checkpoint_hash'],x['max_steps'],plan['plan_sha256'])]=x
            except Exception: pass
    for mode in modes:
        selected=rows_by[mode]
        for i,sc in enumerate(scenes,1):
            key=(mode,sc.scenario_id,ah,100,plan['plan_sha256'])
            if key in existing: continue
            row=run_episode(sc,actor,ah,mode,selected)
            row.update({'plan_sha256':plan['plan_sha256'],'scene_index':i,'scene_count':12})
            with RESULTS.open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
            print(json.dumps({'mode':mode,'scene':i,'scenario':sc.scenario_id,'J':row['J'],'forced':row['actual_forced_accept_count'],'runtime':row['runtime_seconds']},ensure_ascii=False),flush=True)
    print(json.dumps({'records':sum(1 for _ in RESULTS.open(encoding='utf-8')),'N':plan['eligible_count'],'K5':plan['K5'],'K10':plan['K10'],'actor_hash':ah},ensure_ascii=False))
if __name__=='__main__': main()

