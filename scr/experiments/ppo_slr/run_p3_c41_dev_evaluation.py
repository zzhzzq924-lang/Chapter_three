"""C41 fixed MK07--MK08 development evaluation (Actor-only diagnostics)."""
import json,sys,time,argparse
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_hierarchical_policy_network_v2 import GreedyResidualHierarchicalPolicyNetworkV2
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
OUT=ROOT/'results/p3_c41_effective_learning'
def load_v2(path):
 tr=pipe.load_scenarios(pipe.TRAIN_MANIFEST); e=pipe.make_env(tr[0]); o=build_greedy_residual_observation_from_env(e); p=GreedyResidualHierarchicalPolicyNetworkV2(len(o.global_features),len(o.operator_features[0]),len(o.candidate_feature_names),len(o.gate_features),hidden_dim=64,seed=735,gate_accept_prior=.65); p.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['policy_state_dict']); return p
def ig_eval(sc):
 e=pipe.make_env(sc,max_steps=80); t=time.perf_counter(); actions=[]
 while not e.done and e.step_count<80:
  o=build_greedy_residual_observation_from_env(e); actions.append({'flat':int(o.greedy_flat_action_index),'ig':int(o.greedy_flat_action_index)}); e.step(int(o.greedy_flat_action_index))
 f=e.final_result(); return {'model':'IG','scenario_id':sc.scenario_id,'scenario_mode':sc.metadata.get('scenario_mode',''),'J':f.get('final_J',f.get('J')),'feasible':bool(f.get('feasible')),'truncated':bool(f.get('truncated')),'steps':e.step_count,'runtime_seconds':time.perf_counter()-t,'interventions':0,'actions':actions}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--limit',type=int,default=None); args=ap.parse_args()
 dev=pipe.load_scenarios(pipe.DEV_MANIFEST); dev=dev if args.limit is None else dev[:args.limit]; rows=[]
 rows += [ig_eval(s) for s in dev]
 for label,name in [('V1_corrected','B_V1_corrected.pt'),('V2_corrected','D_V2_corrected.pt')]:
  p = pipe.make_policy(735) if label.startswith('V1') else load_v2(OUT/name)
  if label.startswith('V1'):
   p.load_state_dict(torch.load(OUT/name,map_location='cpu',weights_only=False)['policy_state_dict'])
  part=pipe.evaluate(p,dev,label); rows += part
  (OUT/f'dev_{label}.json').write_text(json.dumps(part,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'dev_evaluation.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'formal_test_accessed':False,'rows':len(rows)},ensure_ascii=False))
if __name__=='__main__': main()

