"""P3-C50: genuine composite RS adapter and masked dynamic-candidate DQN."""
from __future__ import annotations
import copy, hashlib, json, random, sys, time
from collections import deque
from pathlib import Path
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from run_p3_c11_v1_preservation import scenario
from fjsp_parser import load_fjsp_instance
from greedy_residual_observation import build_greedy_residual_observation_from_env

OUT=ROOT/'results/p3_c50_formal_comparison_150'; TRAIN_SRC=ROOT/'results/p3_c43_mbpt_data_expansion/expanded_mbpt_manifest.json'; MAX_STEPS=100
def scenario_from_row(r):
    inst=load_fjsp_instance(str(ROOT/'data'/f"{r['base_instance']}.txt")); return type('S',(),{'scenario_id':r['scenario_id'],'instance_name':r['base_instance'],'metadata':{'instance':inst,'original_schedule':copy.deepcopy(r['original_schedule']),'disturbance_event':copy.deepcopy(r['event']),'row':r}})()
def env_for(sc): return pipe.make_env(sc,max_steps=MAX_STEPS)
def op_key(operation_id):
    if isinstance(operation_id,(tuple,list)):
        s=''.join(str(x) for x in operation_id)
    else:
        s=str(operation_id)
    import re
    m=re.search(r'J\s*(\d+)\s*[-_]\s*O\s*(\d+)',s,re.I)
    if not m: m=re.search(r'(\d+)\D+(\d+)',s)
    if not m: raise ValueError(f'cannot parse operation id {operation_id!r}')
    return int(m.group(1)),int(m.group(2))
def state_feat(env):
    ev=env.disturbance_event or {}; mb=ev.get('mb_event',ev) or {}; pt=ev.get('pt_event',{}) or {}
    return [float(env.current_J or 0)/1000.0,float(env.step_count)/100.0,float(len(getattr(env.context,'remaining_keys',[])))/100.0,float(len(getattr(env.context,'scope_keys',[])))/100.0,float(len(getattr(env.context,'completed_keys',[])))/100.0,float(mb.get('machine_id',0))/10.0,float(mb.get('end_time',0)-mb.get('start_time',0))/100.0,float(pt.get('machine_id',0))/10.0,float(pt.get('rho',1.0))/2.0]
def action_feat(env,m):
    typ={'KEEP_RIGHT_SHIFT':0,'ALT_MACHINE_INSERT':1,'LOCAL_REINSERT':2,'STOP':3}.get(str(m.action_type),4)
    oid=m.operation_id
    if isinstance(oid,(tuple,list)): jid,opid=int(oid[0]),int(oid[1])
    else:
        txt=str(oid).replace('J','').replace('O','-'); parts=txt.split('-'); jid,opid=int(parts[0]),int(parts[-1])
    return [float(typ)/4.0,float(m.target_machine)/10.0,float(m.insertion_start)/200.0,float(m.insertion_end)/200.0,float(getattr(m,'proc_time',0))/20.0,float(jid)/20.0,float(opid)/10.0,float(getattr(m,'original_machine',m.target_machine))/10.0,float(env.step_count)/100.0,1.0]
def move_key(m):
    oid=m.operation_id
    if isinstance(oid,(tuple,list)): return (int(oid[0]),int(oid[1]))
    txt=str(oid).replace('J','').replace('O','-'); p=txt.split('-'); return (int(p[0]),int(p[-1]))
def vec(env,m): return state_feat(env)+action_feat(env,m)
class QNet(nn.Module):
    def __init__(self): super().__init__(); self.net=nn.Sequential(nn.Linear(19,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,x): return self.net(x).squeeze(-1)
def load_train_val():
    rows=json.loads(TRAIN_SRC.read_text(encoding='utf8'))['scenarios']; fam=[]; by={}
    for r in rows:
        f=r.get('parent_composite_id') or r['scenario_id'];
        if f not in by: by[f]=r; fam.append(f)
    train_f=set(fam[:56]); val_f=set(fam[56:70]); return [scenario_from_row(by[f]) for f in train_f],[scenario_from_row(by[f]) for f in val_f],{'train_families':sorted(train_f),'validation_families':sorted(val_f)}
def evaluate_dqn(net, scenarios):
    net.eval(); rows=[]
    with torch.no_grad():
      for sc in scenarios:
        env=env_for(sc); actions=[]; t=time.perf_counter(); failed=False
        while not env.done and env.step_count<MAX_STEPS:
            moves=env.get_candidate_actions(); mask=list(env.get_action_mask()); legal=[i for i,m in enumerate(mask) if m]
            if not legal: failed=True; break
            q=net(torch.tensor([vec(env,moves[i]) for i in legal],dtype=torch.float32)); i=legal[int(torch.argmax(q).item())]; actions.append({'step':env.step_count,'flat':i,'action_type':moves[i].action_type,'target_machine':int(moves[i].target_machine)}); env.step(i)
        f=env.final_result(); rows.append({'scenario_id':sc.scenario_id,'J':f.get('final_J',f.get('J')),'feasible':bool(f.get('final_feasible_by_constraints',f.get('feasible'))),'truncated':bool(f.get('truncated')),'steps':env.step_count,'failed_no_legal':failed,'runtime_seconds':time.perf_counter()-t,'actions':actions,'final_schedule':f.get('final_schedule'), **{k:f.get(k) for k in ('makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count')}})
    return rows
def train(seed,episodes=600):
    random.seed(50000+seed); torch.manual_seed(50000+seed); train_s,val_s,split=load_train_val(); q=QNet(); target=QNet(); target.load_state_dict(q.state_dict()); opt=torch.optim.Adam(q.parameters(),lr=3e-4); replay=deque(maxlen=50000); logs=[]; updates=0; best=None; best_j=1e99
    for ep in range(1,episodes+1):
        sc=random.choice(train_s); env=env_for(sc); eps=max(.05,1.0-(ep-1)*.95/max(1,episodes-1)); ep_reward=0.0; transitions=0
        while not env.done and env.step_count<MAX_STEPS:
            moves=env.get_candidate_actions(); legal=[i for i,x in enumerate(env.get_action_mask()) if x]
            if not legal: break
            sfeat=state_feat(env); qv=q(torch.tensor([vec(env,moves[i]) for i in legal],dtype=torch.float32)); rem=set(tuple(k) for k in getattr(env.context,'remaining_keys',[])); progressing=[i for i in legal if move_key(moves[i]) in rem and str(moves[i].action_type)!='STOP']; i=random.choice(progressing or legal) if random.random()<eps else legal[int(torch.argmax(qv).item())]
            prev=float(env.current_J or 0.0); _,rew,done,info=env.step(i); rew=float(prev-float(env.current_J or prev));
            if done: rew += 1.0 if bool(info.get('feasible',False)) else -1.0
            next_moves=env.get_candidate_actions() if not env.done else []; next_legal=[j for j,x in enumerate(env.get_action_mask()) if x] if not env.done else []
            next_vecs=[state_feat(env)+action_feat(env,m) for j,m in enumerate(next_moves) if j in next_legal] if not env.done else []
            replay.append((sfeat+action_feat(env,moves[i]),rew,next_vecs,done)); ep_reward+=rew; transitions+=1
            if len(replay)>=64:
                batch=random.sample(replay,64); pred=[]; y=[]
                for sf,rw,nvecs,dn in batch:
                    pred.append(q(torch.tensor(sf,dtype=torch.float32)))
                    if dn or not nvecs: y.append(torch.tensor(rw))
                    else: y.append(torch.tensor(rw)+.99*torch.max(target(torch.tensor(nvecs,dtype=torch.float32))).detach())
                loss=((torch.stack(pred)-torch.stack(y))**2).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(q.parameters(),5.0); opt.step(); updates+=1
                if updates%250==0: target.load_state_dict(q.state_dict())
        if ep%50==0 or ep==episodes:
            vr=evaluate_dqn(q,val_s); feasible=sum(x['feasible'] for x in vr)/len(vr); mean=sum(float(x['J']) for x in vr)/len(vr); logs.append({'episode':ep,'epsilon':eps,'episode_reward':ep_reward,'transitions':transitions,'updates':updates,'validation_feasible_rate':feasible,'validation_mean_J':mean});
            if feasible>=(best or {}).get('feasible',-1) and mean<best_j: best={'feasible':feasible,'mean_J':mean,'state_dict':copy.deepcopy(q.state_dict()),'episode':ep}; best_j=mean
    if best is None: best={'feasible':0.0,'mean_J':None,'state_dict':q.state_dict(),'episode':episodes}
    q.load_state_dict(best['state_dict']); ck=OUT/f'masked_dqn_seed_{seed}_best.pt'; torch.save({'state_dict':q.state_dict(),'seed':seed,'episode':best['episode'],'updates':updates,'split':split},ck); meta={'seed':seed,'episodes':episodes,'updates':updates,'checkpoint':str(ck),'sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),'logs':logs,'split':split}; (OUT/f'masked_dqn_seed_{seed}_training.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=str),encoding='utf8'); return q,meta
def rs_episode(sc):
    env=env_for(sc); orig={(int(o['job_id']),int(o['op_id'])):o for o in env.original_schedule}; actions=[]; t=time.perf_counter(); failed=False
    while not env.done and env.step_count<MAX_STEPS:
        moves=env.get_candidate_actions(); legal=[]
        for i,m in enumerate(moves):
            if not env.get_action_mask()[i]: continue
            k=op_key(m.operation_id); old=orig.get(k,{})
            if str(m.action_type)=='KEEP_RIGHT_SHIFT' and int(m.target_machine)==int(old.get('machine_id',-1)): legal.append(i)
        if not legal: failed=True; break
        i=min(legal,key=lambda j:(int(moves[j].insertion_start),int(moves[j].insertion_end),j)); actions.append({'step':env.step_count,'flat':i,'action_type':moves[i].action_type,'target_machine':int(moves[i].target_machine)}); env.step(i)
    f=env.final_result(); return {'J':f.get('final_J',f.get('J')),'feasible':bool(f.get('final_feasible_by_constraints',f.get('feasible'))),'truncated':bool(f.get('truncated')),'steps':env.step_count,'failed_no_legal':failed,'runtime_seconds':time.perf_counter()-t,'actions':actions,'final_schedule':f.get('final_schedule'), **{k:f.get(k) for k in ('makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count')}}
if __name__=='__main__':
    import argparse; ap=argparse.ArgumentParser(); ap.add_argument('--episodes',type=int,default=600); ap.add_argument('--seed',type=int,default=None); a=ap.parse_args();
    if a.seed is not None: print(json.dumps(train(a.seed,a.episodes)[1],ensure_ascii=False,default=str))
    else:
      out=[train(s,a.episodes)[1] for s in (0,1,2)]; print(json.dumps(out,ensure_ascii=False,default=str))

