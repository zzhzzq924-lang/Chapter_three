import json,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3];HERE=ROOT/'scr/experiments/ppo_slr';sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from run_p3_c41_relative_gate_evaluation import load_v2,run_one,normalize_labels
from p3_c42_rp2_selector import RelativeIGSelector
from run_p3_c42_mbpt_supervised_training import DEV_IDS
OUT=ROOT/'results/p3_c43_mbpt_data_expansion';MAX_STEPS=100
def load_sel(name):
    base,_=load_v2();ck=torch.load(OUT/'checkpoints'/f'{name}_best.pt',map_location='cpu',weights_only=False);m=RelativeIGSelector(base,epsilon=1e-6);m.load_state_dict(ck['selector_state_dict'],strict=True);m.eval();return m,RelativeIGSelector.state_dict_hash(m.state_dict())
def run_sel(sc,m,name,h):
    e=pipe.make_env(sc,max_steps=MAX_STEPS);acts=[];t=time.perf_counter()
    while not e.done and e.step_count<MAX_STEPS:
        o=build_greedy_residual_observation_from_env(e);d=m.select_action(e,o);flat=int(d.flat_action_index);mv=e.get_candidate_actions()[flat];acts.append({'step':e.step_count,'ig_action':int(o.greedy_flat_action_index),'executed_action':flat,'is_ig':d.is_ig,'reason':d.reason,'predicted_gain':d.predicted_gain,'action_type':str(mv.action_type),'target_machine':int(mv.target_machine)});e.step(flat)
    f=e.final_result();sm,et,cl=normalize_labels(sc);return {'model':name,'scenario_id':sc.scenario_id,'checkpoint_hash':h,'max_steps':MAX_STEPS,'scenario_mode':sm,'event_type':et,'coupling_label':cl,'J':f.get('final_J',f.get('J')),'feasible':bool(f.get('feasible')),'final_feasible_by_constraints':bool(f.get('final_feasible_by_constraints')),'done':bool(e.done),'repair_complete':bool(f.get('repair_complete')),'truncated':bool(f.get('truncated')),'stop_reason':f.get('stop_reason'),'steps':e.step_count,'non_equivalent_residual_count':sum(not a['is_ig'] for a in acts),'runtime_seconds':time.perf_counter()-t,'actions':acts,'formal_test_accessed':False}
def main():
    models={k:load_sel(k) for k in ('D0','D1','D2')};v2,vh=load_v2();scs=pipe.load_scenarios(pipe.DEV_MANIFEST);chosen=[s for sid in DEV_IDS for s in scs if s.scenario_id==sid];rows=[]
    for sc in chosen:
        for label,model,h in [('IG',v2,'ig'),('V2_original',v2,vh)]:
            r=run_one(sc,'IG' if label=='IG' else 'actor_only',model,h,MAX_STEPS,1e-6,'G0',None);r.update({'model':label,'max_steps':MAX_STEPS,'formal_test_accessed':False});rows.append(r)
        for n,(m,h) in models.items():rows.append(run_sel(sc,m,n,h))
    (OUT/'dev_D0_D1_D2_100.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows),encoding='utf-8');summ={}
    for n in ['IG','V2_original','D0','D1','D2']:
        rr=[r for r in rows if r['model']==n];summ[n]={'count':len(rr),'mean_J':sum(float(r['J']) for r in rr)/len(rr),'feasible':sum(bool(r.get('final_feasible_by_constraints',r.get('feasible'))) for r in rr),'truncated':sum(bool(r.get('truncated')) for r in rr),'mean_runtime':sum(r['runtime_seconds'] for r in rr)/len(rr)}
    (OUT/'dev_D0_D1_D2_summary_100.json').write_text(json.dumps({'records':len(rows),'methods':summ,'formal_test_accessed':False},indent=2),encoding='utf-8');print(json.dumps({'records':len(rows),'methods':summ},ensure_ascii=False))
if __name__=='__main__':main()

