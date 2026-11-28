"""Resumable, JSONL-backed complete C36 development evaluation."""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE

OUT=Path(os.environ.get('P3_C37_EVAL_OUTPUT',str(ROOT/'results/p3_c37_context_copy_and_reward_safety'))); OUT.mkdir(parents=True,exist_ok=True)
CK_ROOT=Path(os.environ.get('P3_C37_EVAL_CHECKPOINT_ROOT',str(ROOT/'results/p3_c36_effective_alt_training')))
CK_SUFFIX=os.environ.get('P3_C37_EVAL_CHECKPOINT_SUFFIX','update_10')
MODELS=('A_legacy','B_rank_legacy','C_rank_relative_ig')

def load_done(path):
    done=set()
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                row=json.loads(line); done.add((row.get('checkpoint_sha'),row.get('scenario_id')))
            except Exception: pass
    return done

def run_one(policy, scenario, label, ck_sha, budget):
    env=pipe.make_env(scenario,max_steps=80); actions=[]; start=time.perf_counter(); error=None
    try:
        while not env.done and env.step_count<80:
            obs=build_greedy_residual_observation_from_env(env)
            decision=policy.forward_observation(obs,deterministic=True,forced_gate_id=INTERVENE if any(obs.residual_flat_action_mask) else None)
            flat=int(decision.flat_action_index); candidates=env.get_candidate_actions(); move=candidates[flat] if 0<=flat<len(candidates) else None
            op_id=int(decision.operator_id); cand_id=int(decision.candidate_id)
            actions.append({'step':env.step_count,'operator':decision.selected_operator_name,'candidate':cand_id,'target_machine':getattr(move,'target_machine',None),'selected_flat_action_index':flat,'greedy_flat_action_index':int(obs.greedy_flat_action_index),'operator_probability':float(decision.operator_probs[op_id]) if op_id < len(decision.operator_probs) else None,'candidate_probability':float(decision.candidate_probs[cand_id]) if cand_id < len(decision.candidate_probs) else None})
            env.step(flat)
        final=env.final_result()
    except Exception as exc:
        error={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc(limit=8)}; final={}
    elapsed=time.perf_counter()-start
    return {'checkpoint_sha':ck_sha,'scenario_id':scenario.scenario_id,'seed':735,'model':label,'reward_mode':('relative_ig_quality_reward_v2' if label.startswith('C_') else 'legacy'),'steps':env.step_count,'J':final.get('final_J',final.get('J')),'feasible':final.get('feasible'),'truncated':final.get('truncated'),'runtime_seconds':elapsed,'timeout':elapsed>budget,'actions':actions,'error':error,'formal_test_accessed':False}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--resume',action='store_true'); ap.add_argument('--episode-budget',type=float,default=120.0); args=ap.parse_args()
    manifest=pipe.DEV_MANIFEST; scenarios=pipe.load_scenarios(manifest); jsonl=OUT/'full_dev_results.jsonl'; errors=OUT/'full_dev_errors.jsonl'; done=load_done(jsonl) if args.resume else set()
    if not args.resume:
        jsonl.unlink(missing_ok=True); errors.unlink(missing_ok=True)
    summary=[]
    for label in MODELS:
        ck=CK_ROOT/f'{label}_{CK_SUFFIX}.pt'; payload=torch.load(ck,map_location='cpu',weights_only=False); p=pipe.make_policy(seed=735); p.load_state_dict(payload['policy_state_dict'],strict=True); ck_sha=pipe.parameter_hash(p)
        for scenario in scenarios:
            if (ck_sha,scenario.scenario_id) in done: continue
            row=run_one(p,scenario,label,ck_sha,args.episode_budget)
            with jsonl.open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n')
            if row['error']:
                with errors.open('a',encoding='utf-8') as f: f.write(json.dumps({'scenario_id':scenario.scenario_id,'model':label,**row['error']},ensure_ascii=False)+'\n')
            print(json.dumps({'model':label,'scenario_id':scenario.scenario_id,'J':row['J'],'feasible':row['feasible'],'steps':row['steps'],'timeout':row['timeout'],'error':bool(row['error'])},ensure_ascii=False),flush=True)
    rows=[json.loads(x) for x in jsonl.read_text(encoding='utf-8').splitlines() if x.strip()] if jsonl.exists() else []
    for label in MODELS:
        rs=[r for r in rows if r['model']==label]; summary.append({'model':label,'count':len(rs),'completed':sum(r.get('error') is None for r in rs),'feasible_rate':sum(r.get('feasible') is True for r in rs)/len(rs) if rs else None,'truncated_count':sum(r.get('truncated') is True for r in rs),'timeout_count':sum(r.get('timeout') is True for r in rs),'mean_J':sum(float(r['J']) for r in rs if r.get('J') is not None)/sum(r.get('J') is not None for r in rs) if any(r.get('J') is not None for r in rs) else None})
    (OUT/'full_dev_summary.json').write_text(json.dumps({'manifest':str(manifest),'scenario_count':len(scenarios),'rows':len(rows),'models':summary,'formal_test_accessed':False},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'rows':len(rows),'summary':summary},ensure_ascii=False))
if __name__=='__main__': main()

