"""Controlled 100-update A/B/C training with separate Operator/Candidate ranking."""
import argparse,json,time,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_ppo_trainer import GreedyResidualPPOTrainer
from greedy_residual_action_space import INTERVENE
OUT=ROOT/'results/p3_c38_operator_collapse'; OUT.mkdir(parents=True,exist_ok=True)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--updates',type=int,default=100); ap.add_argument('--rank-epochs',type=int,default=20); args=ap.parse_args()
 train=pipe.load_scenarios(pipe.TRAIN_MANIFEST); pairs,meta=pipe.collect_rank_pairs(train,max_events=150); (OUT/'rank_pairs_meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
 logs={}; prelogs={}
 for label,reward,rank in [('A_legacy','legacy',False),('B_rank_legacy','legacy',True),('C_rank_relative_ig','relative_ig_quality_reward_v2',True)]:
  p=pipe.make_policy(seed=735); torch.save({'policy_state_dict':p.state_dict(),'label':label,'update':0},OUT/f'{label}_update_0.pt')
  pre=[]
  if rank:
   pre=pipe.pretrain(p,pairs,args.rank_epochs); prelogs[label]=pre; torch.save({'policy_state_dict':p.state_dict(),'label':label,'stage':'rank_pretrained'},OUT/f'{label}_rank_pretrained.pt')
  trainer=GreedyResidualPPOTrainer(p,train,{'seed':735,'learning_rate':1e-4,'rollout_steps':6,'ppo_epochs':4,'clip_range':0.2,'value_coefficient':0.5,'entropy_coefficient':0.01,'gamma':0.99,'gae_lambda':0.95,'max_grad_norm':0.5,'max_episode_steps':80,'forced_gate_id':INTERVENE,'reward_mode':reward,'counterfactual_reward_scale':.25,'environment_factory':pipe.make_env,'rank_pairs':pairs if rank else [],'rank_metadata':meta if rank else [],'rank_loss_coefficient':.1 if rank else 0.0})
  rows=[]; start=time.perf_counter()
  for u in range(1,args.updates+1):
   out=trainer.run_update(u); rows.append(out['update_row'])
   if u in (10,50,args.updates): torch.save({'policy_state_dict':p.state_dict(),'label':label,'update':u,'reward_mode':reward,'rank_pair_count':len(pairs)},OUT/f'{label}_update_{u}.pt')
  logs[label]={'updates':args.updates,'elapsed_seconds':time.perf_counter()-start,'rows':rows,'rank_pair_count':len(pairs),'checkpoint_hash':pipe.parameter_hash(p)}
 (OUT/'training_logs_100.json').write_text(json.dumps(logs,ensure_ascii=False,indent=2,default=str),encoding='utf-8'); (OUT/'pretraining_logs_100.json').write_text(json.dumps(prelogs,ensure_ascii=False,indent=2,default=str),encoding='utf-8'); (OUT/'training_summary_100.json').write_text(json.dumps({'updates':args.updates,'train_parent_count':len(train),'rank_pair_count':len(pairs),'formal_test_accessed':False},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'updates':args.updates,'rank_pair_count':len(pairs),'train_parent_count':len(train)}))
if __name__=='__main__': main()

