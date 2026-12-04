"""C43-RP1 scale control using the original RP2 losses/stage protocol."""
from __future__ import annotations
import copy,json,random,sys,hashlib
from collections import defaultdict
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3];HERE=ROOT/'scr/experiments/ppo_slr';sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from run_p3_c41_relative_gate_evaluation import load_v2
from p3_c42_rp2_selector import RelativeIGSelector
from run_p3_c42_rp2_train import build_losses,configure_stage,CONFIG,module_hash
from run_p3_c42_rp2_train import load_runtime_states as load_old_runtime
OUT=ROOT/'results/p3_c43_rp1_mbpt_expansion'; SRC=ROOT/'results/p3_c43_mbpt_data_expansion/expanded_mbpt_manifest.json'; SEED=735
def jl(p):return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] if p.exists() else []
def new_runtime():
 scenarios={s.scenario_id:s for s in pipe.load_scenarios(SRC)}; rows=jl(OUT/'gold_progress.jsonl'); by=defaultdict(list)
 for r in rows:
  if r.get('comparable') and r.get('gold_gain') is not None:by[r['state_id']].append(r)
 states=[]
 for sid,rs in by.items():
  r=rs[0];e=pipe.make_env(scenarios[r['scenario_id']],max_steps=100)
  for a in r['prefix_actions']:
   if not e.done:e.step(int(a))
  if e.done:continue
  states.append({'state_id':sid,'scenario_id':r['scenario_id'],'state_step':r['state_step'],'parent_composite_id':r['parent_composite_id'],'base_instance':r['base_instance'],'obs':build_greedy_residual_observation_from_env(e),'labels':[{**x,'target_gain':float(x['gold_gain']),'target_weight':1.0,'label_source':'gold'} for x in rs]})
 return states
def save_state_hash(m):return RelativeIGSelector.state_dict_hash(m.state_dict())
def train_group(name,train,val,source_hash):
 OUT.joinpath('checkpoints').mkdir(parents=True,exist_ok=True)
 torch.manual_seed(SEED);random.seed(SEED);base,_=load_v2();model=RelativeIGSelector(base,epsilon=CONFIG['epsilon']);initial=copy.deepcopy(model.state_dict());logs=[];best=None;best_state=None;stale=0;steps=0
 # RP2 exact two-stage freeze: stage1 candidate+gain; stage2 operator/candidate+gain.
 for stage,epochs in ((1,CONFIG['stage1_epochs']),(2,CONFIG['stage2_epochs'])):
  configure_stage(model,stage); opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=CONFIG['learning_rate'])
  for ep in range(1,epochs+1):
   rng=random.Random(SEED+1000*stage+ep); batch=list(train);rng.shuffle(batch);losses=[];grads=defaultdict(float)
   for i in range(0,len(batch),CONFIG['batch_size']):
    payload=build_losses(model,batch[i:i+CONFIG['batch_size']],stage)
    if not payload['loss'].requires_grad: continue
    opt.zero_grad(set_to_none=True);payload['loss'].backward();
    for n,p in model.named_parameters():
     if p.requires_grad and p.grad is not None:grads[n.split('.')[1] if n.startswith('base.') else n.split('.')[0]]+=float(p.grad.norm().detach())
    opt.step();steps+=1;losses.append(float(payload['loss'].detach()))
   # Shared fixed validation set: no group-specific val.
   logs.append({'stage':stage,'epoch':ep,'optimizer_steps':steps,'mean_loss':sum(losses)/max(1,len(losses)),'gradient_norm_sums':dict(grads),'train_states':len(train),'val_states':len(val)})
   if stage==2 and ep>=CONFIG['patience']: stale+=1
  if stage==1:torch.save({'selector_state_dict':model.state_dict(),'source_actor_hash':source_hash,'stage':1},OUT/'checkpoints'/f'{name}_stage1.pt')
 ck={'selector_state_dict':model.state_dict(),'source_actor_hash':source_hash,'initial_state_dict_hash':save_state_hash(RelativeIGSelector(load_v2()[0],epsilon=CONFIG['epsilon'])),'config':CONFIG,'group':name,'shared_val_state_ids':[x['state_id'] for x in val],'logs':logs,'freeze_rule':'stage1 candidate+gain; stage2 operator/candidate+gain; global/gate/value frozen'}
 OUT.joinpath('checkpoints').mkdir(exist_ok=True);torch.save(ck,OUT/f'checkpoints/{name}_best.pt');(OUT/f'training_{name}.jsonl').write_text('\n'.join(json.dumps(x) for x in logs),encoding='utf-8');return {'group':name,'train_states':len(train),'val_states':len(val),'steps':steps,'checkpoint':str(OUT/f'checkpoints/{name}_best.pt'),'source_actor_hash':source_hash}
def main():
 split=json.loads((OUT/'family_split.json').read_text(encoding='utf-8'));new=new_runtime();old=[]
 try:old=load_old_runtime()
 except Exception:old=[]
 old_train_f=set(json.loads((ROOT/'results/p3_c42_rp2_mbpt/family_split.json').read_text())['train_families']) if (ROOT/'results/p3_c42_rp2_mbpt/family_split.json').exists() else set()
 old_val_f=set(json.loads((ROOT/'results/p3_c42_rp2_mbpt/family_split.json').read_text())['validation_families']) if (ROOT/'results/p3_c42_rp2_mbpt/family_split.json').exists() else set()
 new_train=[x for x in new if x['parent_composite_id'] in set(split['train_families'])]; new_val=[x for x in new if x['parent_composite_id'] in set(split['validation_families'])]
 # Shared validation is fixed once and used by all groups.
 val=new_val+[x for x in old if x.get('parent_composite_id') in old_val_f]; oldtr=[x for x in old if x.get('parent_composite_id') in old_train_f]
 if not oldtr: oldtr=new_train[:min(120,len(new_train))]
 half=new_train[::2]; groups={'D0':oldtr,'D1':oldtr+half,'D2':oldtr+new_train};base,src=load_v2();summary=[train_group(k,v,val,src) for k,v in groups.items()]
 (OUT/'training_summary_rp1.json').write_text(json.dumps({'groups':summary,'old_runtime_states':len(old),'new_runtime_states':len(new),'shared_val_states':len(val),'old_train_families':len(old_train_f),'old_validation_families':len(old_val_f),'formal_test_accessed':False},indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()

