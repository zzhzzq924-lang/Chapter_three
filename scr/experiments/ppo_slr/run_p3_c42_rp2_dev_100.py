"""Frozen ten-scene, 100-step C42-RP2 actor-only evaluation."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr';sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_action_space import INTERVENE
from greedy_residual_observation import build_greedy_residual_observation_from_env
from p3_c42_rp2_dataset import OUT, write_json
from p3_c42_rp2_selector import RelativeIGSelector
from run_p3_c41_relative_gate_evaluation import load_v2, normalize_labels, run_one
from run_p3_c42_mbpt_supervised_training import DEV_IDS
from run_p3_c42_rp1_mbpt_relative_ig import Selector as RP1Selector

MAX_STEPS=100
PROTOCOL_HASH=hashlib.sha256(b'C42-RP2|fixed10-MBPT|100|original-J|independent-feasibility').hexdigest()
RESULT=OUT/'dev_comparison_100.jsonl'
TRACE=OUT/'dev_step_traces_100.jsonl'


def state_hash(model):
    return RelativeIGSelector.state_dict_hash(model.state_dict())


def load_rp2():
    base,source=load_v2();ck=torch.load(OUT/'checkpoint_best.pt',map_location='cpu',weights_only=False)
    model=RelativeIGSelector(base,epsilon=float(ck['config']['epsilon']));model.load_state_dict(ck['selector_state_dict'],strict=True);model.eval()
    actual=state_hash(model)
    if actual!=ck['selector_state_dict_hash']:raise RuntimeError('RP2 state_dict hash mismatch after strict reload')
    return model,actual,source,ck


def load_c42():
    model,source=load_v2();ck=torch.load(ROOT/'results/p3_c42_mbpt_supervised/mbpt_operator_candidate_supervised.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['policy_state_dict'],strict=True);model.eval();return model,state_hash(model),source


def load_rp1():
    base,source=load_v2();ck=torch.load(ROOT/'results/p3_c42_rp1_mbpt/c42_rp1_selector.pt',map_location='cpu',weights_only=False)
    model=RP1Selector(base,int(ck['feature_dim']));model.load_state_dict(ck['selector_state_dict'],strict=True);model.eval();return model,state_hash(model),source


def run_rp2(sc,model,model_hash):
    env=pipe.make_env(sc,max_steps=MAX_STEPS);actions=[];started=time.perf_counter()
    while not env.done and env.step_count<MAX_STEPS:
        obs=build_greedy_residual_observation_from_env(env);decision=model.select_action(env,obs);flat=int(decision.flat_action_index)
        move=env.get_candidate_actions()[flat]
        actions.append({'step':env.step_count,'ig_action':int(obs.greedy_flat_action_index),'executed_action':flat,'is_ig':decision.is_ig,'reason':decision.reason,
                        'predicted_gain':decision.predicted_gain,'action_type':move.action_type,'target_machine':int(move.target_machine),'operation_id':move.operation_id,
                        'all_comparable_candidate_scores':decision.scored_candidates,'actual_gain_label':'unknown'})
        env.step(flat)
    final=env.final_result();sm,et,cl=normalize_labels(sc)
    return {'model':'C42_RP2','scenario_id':sc.scenario_id,'checkpoint_hash':model_hash,'protocol_hash':PROTOCOL_HASH,'max_steps':MAX_STEPS,
            'scenario_mode':sm,'event_type':et,'coupling_label':cl,'J':final.get('final_J',final.get('J')),'feasible':bool(final.get('feasible')),
            'final_feasible_by_constraints':bool(final.get('final_feasible_by_constraints')),'done':bool(env.done),'repair_complete':bool(final.get('repair_complete')),
            'truncated':bool(final.get('truncated')),'stop_reason':final.get('stop_reason'),'finalization_mode':final.get('finalization_mode'),'steps':env.step_count,
            'ig_count':sum(x['is_ig'] for x in actions),'non_equivalent_residual_count':sum(not x['is_ig'] for x in actions),
            'runtime_seconds':time.perf_counter()-started,'actions':actions,'formal_test_accessed':False}


def historical_row(sc,label,model,model_hash):
    mode='IG' if label=='IG' else 'actor_only';row=run_one(sc,mode,model,model_hash,MAX_STEPS,1e-6,'G0',None)
    row.update({'model':label,'checkpoint_hash':'ig' if label=='IG' else model_hash,'protocol_hash':PROTOCOL_HASH,'formal_test_accessed':False})
    return row


def summary(rows):
    ig={x['scenario_id']:x for x in rows if x['model']=='IG'};out={}
    for method in ['IG','V2_original','C42_supervised','C42_RP1','C42_RP2']:
        rr=[x for x in rows if x['model']==method];groups={}
        for name,predicate in [('all',lambda x:True),('coupled',lambda x:x.get('coupling_label')=='composite-coupled'),('independent',lambda x:x.get('coupling_label')=='composite-independent')]:
            g=[x for x in rr if predicate(x)];groups[name]={'count':len(g),'mean_J':sum(float(x['J']) for x in g)/len(g) if g else None,'feasible':sum(bool(x.get('final_feasible_by_constraints',x.get('feasible'))) for x in g),'truncated':sum(bool(x.get('truncated')) for x in g),'runtime_seconds':sum(float(x.get('runtime_seconds',0)) for x in g)}
        wins=ties=losses=0
        for x in rr:
            d=float(x['J'])-float(ig[x['scenario_id']]['J'])
            if d<-1e-6:wins+=1
            elif d>1e-6:losses+=1
            else:ties+=1
        out[method]={'groups':groups,'vs_ig':{'wins':wins,'ties':ties,'losses':losses}}
    return out


def main():
    rp2,rp2h,source,ck=load_rp2();v2,v2h=load_v2();c42,c42h,_=load_c42();rp1,rp1h,_=load_rp1()
    scenarios=pipe.load_scenarios(pipe.DEV_MANIFEST);chosen=[s for sid in DEV_IDS for s in scenarios if s.scenario_id==sid]
    if len(chosen)!=10:raise RuntimeError(f'fixed dev set mismatch: {len(chosen)}')
    rows=[];traces=[]
    for sc in chosen:
        for label,model,h in [('IG',v2,'ig'),('V2_original',v2,v2h),('C42_supervised',c42,c42h),('C42_RP1',rp1,rp1h)]:
            row=historical_row(sc,label,model,h);rows.append(row)
        row=run_rp2(sc,rp2,rp2h);rows.append(row);traces.append({'scenario_id':sc.scenario_id,'checkpoint_hash':rp2h,'protocol_hash':PROTOCOL_HASH,'actions':row['actions']})
    keys=[(x['model'],x['scenario_id'],x['checkpoint_hash'],x['protocol_hash'],x['max_steps']) for x in rows]
    if len(rows)!=50 or len(set(keys))!=50:raise RuntimeError('evaluation missing/duplicate keys')
    with RESULT.open('w',encoding='utf-8') as fh:
        for x in rows:fh.write(json.dumps(x,ensure_ascii=False)+'\n');fh.flush()
    with TRACE.open('w',encoding='utf-8') as fh:
        for x in traces:fh.write(json.dumps(x,ensure_ascii=False)+'\n');fh.flush()
    payload={'records':len(rows),'rp2_hash':rp2h,'source_actor_hash':source,'selected_epoch':ck['selected_epoch'],'protocol_hash':PROTOCOL_HASH,'methods':summary(rows),'formal_test_accessed':False}
    write_json(OUT/'dev_summary_100.json',payload);print(json.dumps(payload,ensure_ascii=False))

if __name__=='__main__':main()

