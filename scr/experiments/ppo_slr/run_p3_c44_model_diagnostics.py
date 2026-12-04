"""Frozen V2/D0/D2 prediction diagnostics on the C44 candidate plan."""
import json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3];HERE=ROOT/'scr/experiments/ppo_slr';sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from p3_c42_rp2_selector import RelativeIGSelector
from run_p3_c41_relative_gate_evaluation import load_v2
OUT=ROOT/'results/p3_c44_full_candidate_oracle'; RPOUT=ROOT/'results/p3_c43_rp1_mbpt_expansion'; SRC=ROOT/'results/p3_c43_mbpt_data_expansion/expanded_mbpt_manifest.json'
def loadm(name):
 b,_=load_v2();
 if name=='V2':return RelativeIGSelector(b,epsilon=1e-6),False
 ck=torch.load(RPOUT/'checkpoints'/f'{name}_best.pt',map_location='cpu',weights_only=False);m=RelativeIGSelector(b,epsilon=1e-6);m.load_state_dict(ck['selector_state_dict'],strict=True);m.eval();return m,True
def main():
 scs={s.scenario_id:s for s in pipe.load_scenarios(pipe.DEV_MANIFEST)};rows=[json.loads(x) for x in (OUT/'candidate_results.jsonl').read_text(encoding='utf8').splitlines() if x.strip()];out=[]
 for name in ('V2','D0','D2'):
  m,_=loadm(name);pred=[]
  for r in rows:
   e=pipe.make_env(scs[r['scenario_id']],max_steps=100)
   for a in r['prefix_actions']:
    if not e.done:e.step(int(a))
   if e.done:continue
   o=build_greedy_residual_observation_from_env(e); scored={int(x['flat']):x for x in m.score_candidates(o,env=e)};x=scored.get(int(r['flat']));
   if x is None:continue
   p=float(x['predicted_gain']); actual=float(r['delta_J']);pred.append({'model':name,'plan_key':r['plan_key'],'scenario_id':r['scenario_id'],'coupling_label':r['coupling_label'],'step':r['step'],'flat':r['flat'],'predicted_gain':p,'actual_delta_J':actual,'pred_positive':p>1e-6,'actual_positive':actual>1e-6,'regret_to_ig':max(0.0,-actual)})
  out.extend(pred)
 summary={}
 for name in ('V2','D0','D2'):
  rr=[x for x in out if x['model']==name];tp=sum(x['pred_positive'] and x['actual_positive'] for x in rr);fp=sum(x['pred_positive'] and not x['actual_positive'] for x in rr);fn=sum((not x['pred_positive']) and x['actual_positive'] for x in rr);summary[name]={'count':len(rr),'actual_positive':sum(x['actual_positive'] for x in rr),'pred_positive':sum(x['pred_positive'] for x in rr),'positive_recall':tp/max(1,tp+fn),'false_positive_rate':fp/max(1,fp+sum(not x['pred_positive'] and not x['actual_positive'] for x in rr))}
 (OUT/'model_diagnostics.json').write_text(json.dumps({'rows':out,'summary':summary,'formal_test_accessed':False},indent=2),encoding='utf8');print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()

