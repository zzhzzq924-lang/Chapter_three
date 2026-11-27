import json,sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from run_p3_c27_long_term_return import rows,load_model,evaluate,CONFIG,TRAIN,DEV,OUT
def main():
 cfg=json.loads(CONFIG.read_text(encoding='utf-8')); tr=rows(TRAIN); dev=rows(DEV); use=[r for r in dev if r.get('scenario_mode')!='PT-only']; out=[]
 for label in ['B_global_episode_advantage','C_global_advantage_terminal_gain']:
  p=load_model(tr,cfg); p.load_state_dict(torch.load(OUT/label/'policy_update_300.pt',map_location='cpu',weights_only=False)['policy_state_dict'],strict=True); p.eval(); out.extend(evaluate(p,label,use))
 baseline=json.loads((ROOT/'results/p3_c26_long_horizon_training/dev_results.json').read_text(encoding='utf-8')); out.extend([x for x in baseline if x['model']=='P3-C16_update_0']); (OUT/'dev_results_b_c_baseline.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'count':len(out),'formal_test_accessed':False}))
if __name__=='__main__': main()

