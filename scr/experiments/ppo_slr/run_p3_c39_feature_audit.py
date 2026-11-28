"""Audit frozen V1 operator feature sources on existing train-state pairs."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
def main():
 pairs,meta=pipe.collect_rank_pairs(pipe.load_scenarios(pipe.TRAIN_MANIFEST),max_events=150); names=pairs[0][0].operator_feature_names if pairs else []
 pos=[]; neg=[]
 for pair,m in zip(pairs,meta):
  obs,bop,bcan,hop,hcan,_=pair
  if m.get('best_action_type')=='ALT_MACHINE_INSERT' and m.get('worst_action_type')=='LOCAL_REINSERT': pos.append(obs.operator_features[bop])
  if m.get('best_action_type')=='LOCAL_REINSERT' and m.get('worst_action_type')=='ALT_MACHINE_INSERT': neg.append(obs.operator_features[hop])
 out={'operator_feature_names':names,'positive_alt_state_count':len(pos),'negative_alt_state_count':len(neg),'positive_alt_means':np.mean(np.asarray(pos),axis=0).tolist() if pos else [],'negative_alt_means':np.mean(np.asarray(neg),axis=0).tolist() if neg else [],'mean_abs_difference':np.mean(np.abs(np.mean(np.asarray(pos),axis=0)-np.mean(np.asarray(neg),axis=0))).item() if pos and neg else None,'feature_source_note':'These are frozen V1 per-operator features; candidate machine features are only passed to the Candidate scorer after Operator selection.','formal_test_accessed':False}
 p=ROOT/'results/p3_c39_operator_supervised'; p.mkdir(parents=True,exist_ok=True); (p/'operator_feature_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__': main()

