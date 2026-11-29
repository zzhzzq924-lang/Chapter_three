"""C43-RP1: multi-stage MB+PT state collection and 100-step gold replay."""
from __future__ import annotations
import copy,hashlib,json,random,sys,time
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr';sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from relative_ig_acceptance_gate import RelativeIGAcceptanceGate
from p3_c42_rp2_dataset import enumerate_legal_rows
from run_p3_c41_relative_gate_evaluation import load_v2
SRC=ROOT/'results/p3_c43_mbpt_data_expansion/expanded_mbpt_manifest.json'; OUT=ROOT/'results/p3_c43_rp1_mbpt_expansion'; SEED=735; PROTO='C43-RP1|100|IG-fixed-continuation|gold-v1'
def writejl(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8') as f:
  for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n');f.flush()
def readjl(p):return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] if p.exists() else []
def writej(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def fam(sc):return str(sc.metadata.get('row',{}).get('parent_composite_id'))
def mk(sc):return str(sc.metadata.get('row',{}).get('base_instance')).lower()
def make_env(sc,prefix):
 e=pipe.make_env(sc,max_steps=100)
 for a in prefix:
  if e.done: raise RuntimeError('prefix reaches done')
  e.step(int(a))
 return e
def collect():
 scenarios=pipe.load_scenarios(SRC); policy,src_hash=load_v2(); states=[]; candidates=[]; seen=set(); audit=Counter()
 for si,sc in enumerate(scenarios,1):
  # Real IG prefixes at steps 1..4 (never record step zero).
  e=pipe.make_env(sc,max_steps=100); prefix=[]; ig_states=[]
  while not e.done and len(ig_states)<4:
   o=build_greedy_residual_observation_from_env(e); ig=int(o.greedy_flat_action_index); prefix.append(ig); e.step(ig)
   if e.done: break
   ig_states.append((list(prefix),'ig_reference'))
  # Two residual-deviation states reached by an actual V2 proposal and then IG.
  residual_states=[]; e=pipe.make_env(sc,max_steps=100); prefix=[]
  for _ in range(4):
   if e.done:break
   o=build_greedy_residual_observation_from_env(e); rows=enumerate_legal_rows(e,o,check_equivalence=True); ig=int(o.greedy_flat_action_index)
   d=policy.forward_observation(o,deterministic=True,forced_gate_id=1); flat=int(d.flat_action_index)
   if flat!=ig and any(int(r['flat'])==flat for r in rows):
    p2=prefix+[flat]; e2=make_env(sc,p2)
    if not e2.done:
     residual_states.append((p2,'v2_residual_deviation'))
     o2=build_greedy_residual_observation_from_env(e2); p3=p2+[int(o2.greedy_flat_action_index)]
     e3=make_env(sc,p3)
     if not e3.done: residual_states.append((p3,'v2_residual_deviation'))
     if len(residual_states)>=2: break
   prefix.append(ig);e.step(ig)
  paths=ig_states+residual_states
  for prefix,traj in paths:
   env=make_env(sc,prefix); o=build_greedy_residual_observation_from_env(env); step=env.step_count
   if step<=0 or env.done: continue
   fprint=RelativeIGAcceptanceGate._state_fingerprint(env); sid=f'{sc.scenario_id}::step{step}::{fprint[:16]}'
   if fprint in seen:continue
   seen.add(fprint); rows=enumerate_legal_rows(env,o,check_equivalence=True)
   st={'state_id':sid,'scenario_id':sc.scenario_id,'parent_composite_id':fam(sc),'base_instance':mk(sc),'step':step,'state_step':step,'fingerprint':fprint,'prefix_actions':prefix,'trajectory_type':traj,'ig_flat':int(o.greedy_flat_action_index),'candidate_count':len(rows),'policy_hash':src_hash,'protocol_hash':PROTO}
   states.append(st); audit['states']+=1; audit[f'states_{mk(sc)}']+=1
   for r in rows:
    candidates.append({**r,'state_id':sid,'scenario_id':sc.scenario_id,'parent_composite_id':fam(sc),'base_instance':mk(sc),'step':step,'state_step':step,'fingerprint':fprint,'prefix_actions':prefix,'trajectory_type':traj,'ig_flat':int(o.greedy_flat_action_index),'policy_hash':src_hash,'protocol_hash':PROTO,'label_source':'unscored_legal'})
   audit['candidates']+=len(rows)
  if si%12==0: writej(OUT/'collection_heartbeat.json',{'scenarios_done':si,'states':len(states),'candidates':len(candidates)})
 split_fams=sorted({x['parent_composite_id'] for x in states}); by=defaultdict(list)
 for f in split_fams:by[f.split('_')[1]].append(f)
 train=[];val=[];rng=random.Random(SEED)
 for k,fs in sorted(by.items()):
  fs=sorted(fs);rng.shuffle(fs);val+=fs[:3];train+=fs[3:]
 split={'seed':SEED,'train_families':sorted(train),'validation_families':sorted(val),'intersection':sorted(set(train)&set(val))}
 writejl(OUT/'state_manifest.jsonl',states);writejl(OUT/'candidate_legal_manifest.jsonl',candidates);writej(OUT/'family_split.json',split);writej(OUT/'collection_audit.json',dict(audit,source_actor_hash=src_hash,formal_test_accessed=False));return scenarios,states,candidates,split
def make_plan(scenarios,states,candidates,split):
 # Fixed deterministic 120/MK plan, stratified by trajectory/operator and excluding equivalent IG.
 by=defaultdict(list)
 for x in candidates:
  if not x.get('equivalent_to_ig',False):by[x['base_instance']].append(x)
 plan=[];version='C43-RP1-plan-v1'
 for mkv in sorted(by):
  rows=sorted(by[mkv],key=lambda x:(x['trajectory_type'],x['state_step'],x['parent_composite_id'],x['state_id'],x['operator'],x['candidate'],x['flat']))
  # round-robin states to avoid one prefix dominating
  seen_state=defaultdict(list)
  for r in rows:seen_state[r['state_id']].append(r)
  selected=[]
  while len(selected)<120 and seen_state:
   for sid in list(sorted(seen_state)):
    if seen_state[sid]:selected.append(seen_state[sid].pop(0))
    if not seen_state[sid]:seen_state.pop(sid,None)
    if len(selected)>=120:break
  for r in selected:
   raw=f"{r['fingerprint']}|{r['action_key']}|{PROTO}|{version}";gid=hashlib.sha256(raw.encode()).hexdigest()[:20]
   plan.append({**r,'gold_id':gid,'split':'train' if r['parent_composite_id'] in split['train_families'] else 'validation','plan_version':version})
 assert len({x['gold_id'] for x in plan})==len(plan)
 plan_hash=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
 for x in plan:x['plan_sha256']=plan_hash
 writejl(OUT/'gold_plan.jsonl',plan);writej(OUT/'gold_plan_audit.json',{'planned':len(plan),'by_mk':dict(Counter(x['base_instance'] for x in plan)),'plan_sha256':plan_hash,'formal_test_accessed':False});return plan,plan_hash
def run_gold(scenarios,plan,plan_hash):
 scmap={s.scenario_id:s for s in scenarios};gate=RelativeIGAcceptanceGate(max_steps=100,mode='G0',cache_size=512);existing={x['gold_id']:x for x in readjl(OUT/'gold_progress.jsonl')};out=list(existing.values())
 for i,item in enumerate(plan):
  if item['gold_id'] in existing:continue
  try:
   env=make_env(scmap[item['scenario_id']],item['prefix_actions']);o=build_greedy_residual_observation_from_env(env);assert int(o.greedy_flat_action_index)==int(item['ig_flat']);rows=enumerate_legal_rows(env,o,check_equivalence=True);matches=[r for r in rows if int(r['flat'])==int(item['flat'])];assert matches and not matches[0].get('equivalent_to_ig',False)
   ib=gate._run_branch(env,int(item['ig_flat']));rb=gate._run_branch(env,int(item['flat']));valid=bool(ib.get('explicit_valid') and rb.get('explicit_valid') and not ib.get('truncated') and not rb.get('truncated') and ib.get('J') is not None and rb.get('J') is not None);gain=None if not valid else (float(ib['J'])-float(rb['J']))/(1+abs(float(ib['J'])))
   rec={**item,'attempted':True,'comparable':valid,'gold_gain':gain,'ig_branch':ib,'candidate_branch':rb,'error':None}
  except Exception as ex:rec={**item,'attempted':True,'comparable':False,'gold_gain':None,'ig_branch':None,'candidate_branch':None,'error':repr(ex)}
  out.append(rec);writejl(OUT/'gold_progress.jsonl',out)
  if (i+1)%60==0:writej(OUT/'gold_heartbeat.json',{'processed':i+1,'planned':len(plan),'comparable':sum(x.get('comparable',False) for x in out),'remaining':len(plan)-i-1})
 writej(OUT/'gold_audit.json',{'planned':len(plan),'attempted':sum(x.get('attempted',False) for x in out),'comparable':sum(x.get('comparable',False) for x in out),'positive':sum(x.get('gold_gain') is not None and x['gold_gain']>1e-6 for x in out),'negative':sum(x.get('gold_gain') is not None and x['gold_gain']<-1e-6 for x in out),'equal':sum(x.get('gold_gain') is not None and abs(x['gold_gain'])<=1e-6 for x in out),'remaining':len(plan)-len(out),'plan_sha256':plan_hash,'formal_test_accessed':False})
 return out
def main():
 OUT.mkdir(parents=True,exist_ok=True); scenarios,states,cands,split=collect();plan,ph=make_plan(scenarios,states,cands,split);gold=run_gold(scenarios,plan,ph);print(json.dumps({'states':len(states),'candidates':len(cands),'plan':len(plan),'gold':len(gold),'split':split},ensure_ascii=False))
if __name__=='__main__':main()

