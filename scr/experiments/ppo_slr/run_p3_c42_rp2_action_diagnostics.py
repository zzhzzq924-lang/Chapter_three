"""Pre-registered bounded true-gain audit of RP2 executed residuals (max 2/scene)."""
import json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3];HERE=ROOT/'scr/experiments/ppo_slr';sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from p3_c42_rp2_dataset import OUT,write_json
from p3_c42_rp2_selector import RelativeIGSelector
from relative_ig_acceptance_gate import RelativeIGAcceptanceGate
from run_p3_c41_relative_gate_evaluation import load_v2
from run_p3_c42_mbpt_supervised_training import DEV_IDS

def main():
    base,source=load_v2();ck=torch.load(OUT/'checkpoint_best.pt',map_location='cpu',weights_only=False);model=RelativeIGSelector(base,epsilon=ck['config']['epsilon']);model.load_state_dict(ck['selector_state_dict'],strict=True);model.eval()
    scenarios=pipe.load_scenarios(pipe.DEV_MANIFEST);chosen=[s for sid in DEV_IDS for s in scenarios if s.scenario_id==sid];rows=[]
    for sc in chosen:
        env=pipe.make_env(sc,max_steps=100);audited=0
        while not env.done and env.step_count<100:
            obs=build_greedy_residual_observation_from_env(env);d=model.select_action(env,obs);flat=int(d.flat_action_index);ig=int(obs.greedy_flat_action_index)
            if flat!=ig and audited<2:
                gate=RelativeIGAcceptanceGate(max_steps=100,mode='G0',cache_size=0);ib=gate._run_branch(env,ig);rb=gate._run_branch(env,flat);comparable=bool(ib.get('explicit_valid') and rb.get('explicit_valid') and not ib.get('truncated') and not rb.get('truncated') and ib.get('J') is not None and rb.get('J') is not None);gain=None if not comparable else (float(ib['J'])-float(rb['J']))/(1+abs(float(ib['J'])))
                rows.append({'scenario_id':sc.scenario_id,'state_step':env.step_count,'ig_flat':ig,'residual_flat':flat,'predicted_gain':d.predicted_gain,'ig_branch':ib,'residual_branch':rb,'comparable':comparable,'true_gain_normalized':gain,'true_label':'unknown' if gain is None else ('positive' if gain>1e-6 else ('negative' if gain<-1e-6 else 'equal')),'checkpoint_hash':ck['selector_state_dict_hash']});audited+=1
            env.step(flat)
    out=OUT/'dev_executed_action_true_gain_audit.jsonl';out.write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in rows)+'\n',encoding='utf-8');summary={'budget':'max_2_executed_residuals_per_scenario','records':len(rows),'positive':sum(x['true_label']=='positive' for x in rows),'negative':sum(x['true_label']=='negative' for x in rows),'equal':sum(x['true_label']=='equal' for x in rows),'unknown':sum(x['true_label']=='unknown' for x in rows),'formal_test_accessed':False};write_json(OUT/'dev_executed_action_true_gain_summary.json',summary);print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()

