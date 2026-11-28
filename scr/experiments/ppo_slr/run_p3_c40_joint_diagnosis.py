"""Four-way C40 V1/V2 x unbalanced/balanced supervised comparison."""
import json,random,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_hierarchical_policy_network_v2 import GreedyResidualHierarchicalPolicyNetworkV2
from greedy_residual_rank_loss import compute_operator_value_rank_loss,compute_candidate_value_rank_loss,_masked_operator_logprob,_masked_candidate_logprob
from operator_rank_sampler import CyclicGroupedRankSampler
OUT=ROOT/'results/p3_c40_joint_diagnosis'; OUT.mkdir(parents=True,exist_ok=True)
def metric(p,pairs,kind):
 vals=[]; ok=0
 for obs,bop,bcan,hop,hcan,w in pairs:
  if kind=='op' and bop==hop: continue
  if kind=='candidate' and (bop!=hop or bcan==hcan): continue
  a=float((_masked_operator_logprob(p,obs,bop,bcan) if kind=='op' else _masked_candidate_logprob(p,obs,bop,bcan)).detach()); b=float((_masked_operator_logprob(p,obs,hop,hcan) if kind=='op' else _masked_candidate_logprob(p,obs,hop,hcan)).detach()); vals.append(a-b); ok+=a>b
 return {'count':len(vals),'accuracy':ok/len(vals) if vals else None,'mean_margin':sum(vals)/len(vals) if vals else None}
def make_v2(seed=735):
 tr=pipe.load_scenarios(pipe.TRAIN_MANIFEST); e=pipe.make_env(tr[0]); from greedy_residual_observation import build_greedy_residual_observation_from_env; o=build_greedy_residual_observation_from_env(e); p=GreedyResidualHierarchicalPolicyNetworkV2(len(o.global_features),len(o.operator_features[0]),len(o.candidate_feature_names),len(o.gate_features),hidden_dim=64,seed=seed,gate_accept_prior=.65); old=pipe.make_policy(seed); state=old.state_dict(); p.load_state_dict({k:v for k,v in state.items() if k in p.state_dict() and p.state_dict()[k].shape==v.shape},strict=False); return p
def train(p,tr,va,meta,balanced,epochs=20):
 # Operator training must update the new V2 candidate-pooling path as well.
 # C40 mistakenly froze both new modules by only enabling "operator_scorer".
 is_v2 = isinstance(p, GreedyResidualHierarchicalPolicyNetworkV2)
 trainable_prefixes = ('operator_scorer',)
 if is_v2:
  trainable_prefixes += ('operator_candidate_encoder', 'operator_residual_head')
 for n,x in p.named_parameters():
  x.requires_grad = n.startswith(trainable_prefixes)
 initial_operator_parameters = {
  n: x.detach().clone() for n,x in p.named_parameters()
  if x.requires_grad
 }
 opt=torch.optim.Adam([x for x in p.parameters() if x.requires_grad],lr=1e-4); sampler=CyclicGroupedRankSampler(tr,meta,1000003) if balanced else None
 for _ in range(epochs):
  if sampler: batches=[sampler.next_batch(32)[0] for _ in range(max(1,(len(tr)+31)//32))]
  else:
   order=list(range(len(tr))); random.Random(735+_).shuffle(order); batches=[[tr[i] for i in order[j:j+32]] for j in range(0,len(order),32)]
  for batch in batches:
   q=compute_operator_value_rank_loss(p,batch); 
   if q['loss_tensor'] is None: continue
   opt.zero_grad(); q['loss_tensor'].backward(); opt.step()
 operator_parameter_changes = {
  n: float((x.detach()-initial_operator_parameters[n]).abs().max().item())
  for n,x in p.named_parameters() if n in initial_operator_parameters
 }
 if is_v2:
  for prefix in ('operator_candidate_encoder', 'operator_residual_head'):
   if not any(change > 0.0 for n,change in operator_parameter_changes.items()
              if n.startswith(prefix)):
    raise RuntimeError(f'V2 supervised Operator phase did not update {prefix}')
 for n,x in p.named_parameters(): x.requires_grad=n.startswith('candidate_scorer')
 opt=torch.optim.Adam([x for x in p.parameters() if x.requires_grad],lr=1e-4)
 for _ in range(10):
  order=list(range(len(tr))); random.Random(193+_).shuffle(order)
  for j in range(0,len(order),32):
   q=compute_candidate_value_rank_loss(p,[tr[i] for i in order[j:j+32]]);
   if q['loss_tensor'] is None: continue
   opt.zero_grad(); q['loss_tensor'].backward(); opt.step()
 return {'operator_train':metric(p,tr,'op'),'operator_validation':metric(p,va,'op'),'candidate_train':metric(p,tr,'candidate'),'candidate_validation':metric(p,va,'candidate'),'operator_trainable_prefixes':list(trainable_prefixes),'operator_parameter_max_abs_change':operator_parameter_changes}
def main():
 pairs,meta=pipe.collect_rank_pairs(pipe.load_scenarios(pipe.TRAIN_MANIFEST),max_events=150); ids=sorted(set(m['scenario_id'] for m in meta)); rng=random.Random(735039); rng.shuffle(ids); tr_ids=set(ids[:int(len(ids)*.8)]); tr=[p for p,m in zip(pairs,meta) if m['scenario_id'] in tr_ids]; tr_meta=[m for m in meta if m['scenario_id'] in tr_ids]; va=[p for p,m in zip(pairs,meta) if m['scenario_id'] not in tr_ids]; results={}
 for label,kind,balanced in [('A_V1_unbalanced','v1',False),('B_V1_balanced','v1',True),('C_V2_unbalanced','v2',False),('D_V2_balanced','v2',True)]:
  p=pipe.make_policy(735) if kind=='v1' else make_v2(735); before=metric(p,va,'op'); out=train(p,tr,va,tr_meta,balanced); out['operator_validation_before']=before; results[label]=out; torch.save({'policy_state_dict':p.state_dict(),'label':label},OUT/f'{label}.pt')
 (OUT/'four_way_metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8'); (OUT/'four_way_meta.json').write_text(json.dumps({'pairs':len(pairs),'train_pairs':len(tr),'validation_pairs':len(va),'formal_test_accessed':False},ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(results,ensure_ascii=False))
if __name__=='__main__': main()

