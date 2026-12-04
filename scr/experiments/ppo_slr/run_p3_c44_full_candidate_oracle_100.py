"""C44 full legal-candidate audit on the frozen ten MB+PT dev scenes."""
from __future__ import annotations
import hashlib,json,sys,time,traceback
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];HERE=ROOT/'scr/experiments/ppo_slr';sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from relative_ig_acceptance_gate import RelativeIGAcceptanceGate
from p3_c42_rp2_dataset import enumerate_legal_rows
from run_p3_c42_mbpt_supervised_training import DEV_IDS
OUT=ROOT/'results/p3_c44_full_candidate_oracle';PROTO='C44|100|full-IG-trajectory|candidate-oracle-v1';MAX=100
def jl(p):return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] if p.exists() else []
def writejl(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8') as f:
  for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n');f.flush()
def writej(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def make_env(sc,prefix):
 e=pipe.make_env(sc,max_steps=MAX)
 for a in prefix:
  if e.done:raise RuntimeError('prefix reached done')
  e.step(int(a))
 return e
def collect():
 scs=pipe.load_scenarios(pipe.DEV_MANIFEST);chosen=[s for sid in DEV_IDS for s in scs if s.scenario_id==sid]
 assert len(chosen)==10 and all('mk09' not in s.scenario_id.lower() and 'mk10' not in s.scenario_id.lower() for s in chosen)
 states=[];cands=[];seen=set();audit=Counter()
 for sc in chosen:
  e=pipe.make_env(sc,max_steps=MAX);prefix=[]
  while not e.done and e.step_count<MAX:
   o=build_greedy_residual_observation_from_env(e);rows=enumerate_legal_rows(e,o,check_equivalence=True);fp=RelativeIGAcceptanceGate._state_fingerprint(e);sid=f'{sc.scenario_id}::step{e.step_count}::{fp[:16]}'
   if fp not in seen:
    seen.add(fp);st={'state_id':sid,'scenario_id':sc.scenario_id,'coupling_label':sc.metadata.get('row',{}).get('coupling_label'),'parent_composite_id':sc.metadata.get('row',{}).get('parent_composite_id'),'base_instance':sc.metadata.get('row',{}).get('base_instance'),'step':e.step_count,'fingerprint':fp,'prefix_actions':list(prefix),'ig_flat':int(o.greedy_flat_action_index),'candidate_raw_count':len(e.get_candidate_actions()),'legal_row_count':len(rows),'protocol_hash':PROTO};states.append(st);audit['states']+=1
    
    for r in rows:
     move=e.get_candidate_actions()[int(r['flat'])]; key='|'.join(map(str,(move.action_type,move.operation_id,int(move.target_machine),int(move.insertion_start),int(move.insertion_end))))
     rec={**r,'state_id':sid,'scenario_id':sc.scenario_id,'coupling_label':st['coupling_label'],'parent_composite_id':st['parent_composite_id'],'base_instance':st['base_instance'],'step':e.step_count,'fingerprint':fp,'prefix_actions':list(prefix),'ig_flat':int(o.greedy_flat_action_index),'action_key':key,'protocol_hash':PROTO}
     cands.append(rec);audit['candidate_rows']+=1
   prefix.append(int(o.greedy_flat_action_index));e.step(int(o.greedy_flat_action_index))
  audit[f'states_{sc.scenario_id}']=sum(1 for x in states if x['scenario_id']==sc.scenario_id)
  writej(OUT/'collection_heartbeat.json',{'scenario_id':sc.scenario_id,'states':len(states),'candidates':len(cands)})
 # Unique non-equivalent semantic plan.
 plan=[];keys=set();equiv=0
 for x in cands:
  if x.get('equivalent_to_ig'):equiv+=1;continue
  k=(x['scenario_id'],x['fingerprint'],x['action_key'],PROTO)
  if k in keys:continue
  keys.add(k);plan.append({**x,'plan_key':hashlib.sha256('|'.join(map(str,k)).encode()).hexdigest()})
 plan_hash=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
 for x in plan:x['plan_sha256']=plan_hash
 writejl(OUT/'state_manifest.jsonl',states);writejl(OUT/'all_candidate_rows.jsonl',cands);writejl(OUT/'candidate_plan.jsonl',plan)
 writej(OUT/'collection_audit.json',dict(audit,unique_non_equivalent=len(plan),equivalent_rows=equiv,plan_sha256=plan_hash,formal_test_accessed=False));return chosen,states,plan,plan_hash
def run_gold(chosen,plan,plan_hash):
 scmap={s.scenario_id:s for s in chosen};gate=RelativeIGAcceptanceGate(max_steps=MAX,mode='G0',cache_size=2048);existing={x['plan_key']:x for x in jl(OUT/'candidate_results.jsonl')};out=list(existing.values());igcache={}
 for i,item in enumerate(plan):
  if item['plan_key'] in existing:continue
  try:
   env=make_env(scmap[item['scenario_id']],item['prefix_actions']);o=build_greedy_residual_observation_from_env(env);assert RelativeIGAcceptanceGate._state_fingerprint(env)==item['fingerprint'];assert int(o.greedy_flat_action_index)==int(item['ig_flat']);rows=enumerate_legal_rows(env,o,check_equivalence=True);match=[r for r in rows if int(r['flat'])==int(item['flat'])];assert match and not match[0].get('equivalent_to_ig',False)
   fp=item['fingerprint'];ib=igcache.get(fp)
   if ib is None:ib=gate._run_branch(env,int(item['ig_flat']));igcache[fp]=ib
   rb=gate._run_branch(env,int(item['flat']));valid=bool(ib.get('explicit_valid') and rb.get('explicit_valid') and not ib.get('truncated') and not rb.get('truncated') and ib.get('J') is not None and rb.get('J') is not None);gain=None if not valid else float(ib['J'])-float(rb['J'])
   rec={**item,'attempted':True,'comparable':valid,'ig_branch':ib,'candidate_branch':rb,'delta_J':gain,'normalized_gain':None if gain is None else gain/(1+abs(float(ib['J']))),'error':None}
  except Exception as ex:rec={**item,'attempted':True,'comparable':False,'ig_branch':None,'candidate_branch':None,'delta_J':None,'normalized_gain':None,'error':repr(ex),'traceback':traceback.format_exc()}
  out.append(rec);writejl(OUT/'candidate_results.jsonl',out)
  if (i+1)%25==0:writej(OUT/'gold_heartbeat.json',{'processed':i+1,'planned':len(plan),'comparable':sum(x.get('comparable',False) for x in out),'remaining':len(plan)-i-1})
 summ=Counter();by=defaultdict(list)
 for x in out:
  k=x.get('coupling_label');by[k].append(x)
  if x.get('comparable'):summ['comparable']+=1;summ['positive']+=x['delta_J']>1e-6;summ['equal']+=abs(x['delta_J'])<=1e-6;summ['negative']+=x['delta_J']<-1e-6
 writej(OUT/'candidate_audit.json',{'planned':len(plan),'attempted':len(out),'comparable':summ['comparable'],'positive':summ['positive'],'equal':summ['equal'],'negative':summ['negative'],'remaining':len(plan)-len(out),'by_coupling':{k:{'planned':len(v),'comparable':sum(x.get('comparable',False) for x in v),'positive':sum(x.get('comparable') and x['delta_J']>1e-6 for x in v),'equal':sum(x.get('comparable') and abs(x['delta_J'])<=1e-6 for x in v),'negative':sum(x.get('comparable') and x['delta_J']<-1e-6 for x in v)} for k,v in by.items()},'plan_sha256':plan_hash,'formal_test_accessed':False});return out
def main():
 OUT.mkdir(parents=True,exist_ok=True);chosen,states,plan,ph=collect();out=run_gold(chosen,plan,ph);print(json.dumps({'states':len(states),'plan':len(plan),'results':len(out)},ensure_ascii=False))
if __name__=='__main__':main()

