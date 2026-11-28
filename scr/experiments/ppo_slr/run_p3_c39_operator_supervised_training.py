"""C39 two-stage real V1 Operator then Candidate supervised training."""
from __future__ import annotations
import json,random,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_rank_loss import compute_operator_value_rank_loss, compute_candidate_value_rank_loss, _masked_operator_logprob, _masked_candidate_logprob
OUT=ROOT/'results/p3_c39_operator_supervised'; OUT.mkdir(parents=True,exist_ok=True)
def freeze_except(p, prefix):
 for n,x in p.named_parameters(): x.requires_grad=n.startswith(prefix)
def margins(p,pairs,kind):
 vals=[]; correct=0
 for obs,bop,bcan,hop,hcan,w in pairs:
  if kind=='op':
   if bop==hop: continue
   a=float(_masked_operator_logprob(p,obs,bop,bcan).detach()); b=float(_masked_operator_logprob(p,obs,hop,hcan).detach())
  else:
   if bop!=hop or bcan==hcan: continue
   a=float(_masked_candidate_logprob(p,obs,bop,bcan).detach()); b=float(_masked_candidate_logprob(p,obs,hop,hcan).detach())
  vals.append(a-b); correct+=int(a>b)
 return {'count':len(vals),'accuracy':correct/len(vals) if vals else None,'mean_margin':sum(vals)/len(vals) if vals else None}
def chunks(xs,n):
 for i in range(0,len(xs),n): yield xs[i:i+n]
def main():
 train=pipe.load_scenarios(pipe.TRAIN_MANIFEST); pairs,meta=pipe.collect_rank_pairs(train,max_events=150)
 ids=sorted(set(m['scenario_id'] for m in meta)); rng=random.Random(735039); rng.shuffle(ids); cut=max(1,int(len(ids)*.8)); tr_ids=set(ids[:cut]); va_ids=set(ids[cut:]); tr=[p for p,m in zip(pairs,meta) if m['scenario_id'] in tr_ids]; va=[p for p,m in zip(pairs,meta) if m['scenario_id'] in va_ids]
 (OUT/'parent_train_split.json').write_text(json.dumps(sorted(tr_ids),ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'parent_validation_split.json').write_text(json.dumps(sorted(va_ids),ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'rank_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
 p=pipe.make_policy(seed=735); torch.save({'policy_state_dict':p.state_dict(),'stage':'update_0'},OUT/'operator_epoch_0.pt'); metrics={'before_operator_train':margins(p,tr,'op'),'before_operator_val':margins(p,va,'op'),'before_candidate_train':margins(p,tr,'candidate'),'before_candidate_val':margins(p,va,'candidate')}; logs=[]
 freeze_except(p,'operator_scorer'); opt=torch.optim.Adam([x for n,x in p.named_parameters() if x.requires_grad],lr=1e-4)
 for ep in range(1,21):
  order=list(range(len(tr))); rng.shuffle(order); losses=[]
  for ids_batch in chunks(order,32):
   batch=[tr[i] for i in ids_batch]; payload=compute_operator_value_rank_loss(p,batch)
   if payload['loss_tensor'] is None: continue
   opt.zero_grad(set_to_none=True); payload['loss_tensor'].backward(); opt.step(); losses.append(float(payload['loss_tensor'].detach()))
  logs.append({'stage':'operator','epoch':ep,'loss':sum(losses)/len(losses) if losses else None,'train':margins(p,tr,'op'),'validation':margins(p,va,'op')})
  if ep in (5,10,20): torch.save({'policy_state_dict':p.state_dict(),'stage':'operator','epoch':ep},OUT/f'operator_epoch_{ep}.pt')
 metrics.update({'after_operator_train':margins(p,tr,'op'),'after_operator_val':margins(p,va,'op')})
 freeze_except(p,'candidate_scorer'); opt=torch.optim.Adam([x for n,x in p.named_parameters() if x.requires_grad],lr=1e-4)
 for ep in range(1,11):
  order=list(range(len(tr))); rng.shuffle(order); losses=[]
  for ids_batch in chunks(order,32):
   payload=compute_candidate_value_rank_loss(p,[tr[i] for i in ids_batch])
   if payload['loss_tensor'] is None: continue
   opt.zero_grad(set_to_none=True); payload['loss_tensor'].backward(); opt.step(); losses.append(float(payload['loss_tensor'].detach()))
  logs.append({'stage':'candidate','epoch':ep,'loss':sum(losses)/len(losses) if losses else None,'train':margins(p,tr,'candidate'),'validation':margins(p,va,'candidate')})
  if ep in (5,10): torch.save({'policy_state_dict':p.state_dict(),'stage':'candidate','epoch':ep},OUT/f'candidate_epoch_{ep}.pt')
 metrics.update({'after_candidate_train':margins(p,tr,'candidate'),'after_candidate_val':margins(p,va,'candidate')}); (OUT/'supervised_metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'supervised_training_logs.json').write_text(json.dumps(logs,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({'pairs':len(pairs),'train_pairs':len(tr),'validation_pairs':len(va),'train_parents':len(tr_ids),'validation_parents':len(va_ids),'metrics':metrics},ensure_ascii=False))
if __name__=='__main__': main()

