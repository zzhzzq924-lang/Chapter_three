"""P3-C43 expanded-state/proxy/gold data construction (MK01--MK06 only)."""
from __future__ import annotations
import copy,json,hashlib,random,sys,time
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];HERE=ROOT/'scr/experiments/ppo_slr';sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from relative_ig_acceptance_gate import RelativeIGAcceptanceGate
from greedy_candidate_oracle import evaluate_candidate
from run_p3_c41_relative_gate_evaluation import load_v2
from p3_c42_rp2_dataset import enumerate_legal_rows, action_key

OUT=ROOT/'results/p3_c43_mbpt_data_expansion';MAN=OUT/'expanded_mbpt_manifest.json';SEED=202643;EPS=1e-6
def fp(env):return RelativeIGAcceptanceGate._state_fingerprint(env)
def fam(sc):return str(sc.metadata.get('row',{}).get('parent_composite_id'))
def mk(sc):
    row=sc.metadata.get('row',{}) if hasattr(sc,'metadata') else {}
    return str(row.get('base_instance') or sc.scenario_id.split('_')[1]).lower()
def writej(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def writejl(path,rows):
    with path.open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def readjl(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

def make_env(sc,prefix,max_steps=100):
    e=pipe.make_env(sc,max_steps=max_steps)
    for a in prefix:
        if e.done:break
        e.step(int(a))
    return e

def collect_states():
    scenarios=pipe.load_scenarios(MAN);_,source_hash=load_v2();states=[];seen=set();audit=Counter()
    for sc in scenarios:
        # Four deterministic IG states plus two states reached after the first
        # available original-V2 residual proposal.
        paths=[([], 'ig_reference')]
        e0=pipe.make_env(sc,max_steps=100);ig_actions=[]
        while not e0.done and len(ig_actions)<5:
            o=build_greedy_residual_observation_from_env(e0);ig_actions.append(int(o.greedy_flat_action_index));e0.step(int(o.greedy_flat_action_index))
        for k in range(min(4,len(ig_actions))):paths.append((ig_actions[:k],'ig_reference'))
        e=pipe.make_env(sc,max_steps=100)
        residual_prefix=None
        for step in range(4):
            if e.done:break
            o=build_greedy_residual_observation_from_env(e);ig=int(o.greedy_flat_action_index)
            rows=enumerate_legal_rows(e,o,check_equivalence=True)
            # deterministic first V2 residual, only if it is non-equivalent
            if residual_prefix is None and rows:
                base,_=load_v2();d=base.forward_observation(o,deterministic=True,forced_gate_id=1);flat=int(d.flat_action_index)
                if flat!=ig and any(r['flat']==flat for r in rows):residual_prefix=([flat],'v2_residual_deviation')
            e.step(ig)
        if residual_prefix:paths.extend([residual_prefix,(residual_prefix[0]+ig_actions[:1],'v2_residual_deviation')])
        for prefix,trajectory in paths:
            env=make_env(sc,prefix);o=build_greedy_residual_observation_from_env(env)
            if env.done:continue
            fingerprint=fp(env);state_id=f"{sc.scenario_id}::s{env.step_count}::{fingerprint[:10]}"
            if fingerprint in seen:continue
            seen.add(fingerprint)
            try:rows=enumerate_legal_rows(env,o,check_equivalence=True)
            except Exception as ex:audit['mapping_error']+=1;continue
            label_rows=[];moves=env.get_candidate_actions();ig=int(o.greedy_flat_action_index);ig_metrics,_,ig_err=evaluate_candidate(env.context,moves[ig],env.objective_weights)
            ig_j=None if ig_err or ig_metrics is None else float(ig_metrics.get('J'))
            for r in rows:
                metric,_,err=evaluate_candidate(env.context,moves[r['flat']],env.objective_weights);pj=None if err or metric is None else float(metric.get('J'))
                pg=None if pj is None or ig_j is None else (ig_j-pj)/(1+abs(ig_j))
                label_rows.append({**r,'state_id':state_id,'scenario_id':sc.scenario_id,'parent_composite_id':fam(sc),'base_instance':mk(sc),'state_step':env.step_count,'fingerprint':fingerprint,'trajectory_type':trajectory,'prefix_actions':prefix,'ig_flat':ig,'ig_proxy_J':ig_j,'proxy_J':pj,'proxy_gain':pg,'label_source':'proxy' if pg is not None else 'unknown'})
            states.append({'state_id':state_id,'scenario_id':sc.scenario_id,'parent_composite_id':fam(sc),'base_instance':mk(sc),'state_step':env.step_count,'fingerprint':fingerprint,'trajectory_type':trajectory,'prefix_actions':prefix,'ig_flat':ig,'candidate_count':len(rows),'proxy_positive_count':sum(1 for x in label_rows if x.get('proxy_gain') is not None and x['proxy_gain']>EPS)})
            audit['states']+=1;audit['candidates']+=len(label_rows)
    return states,label_rows_all if False else None,audit

def split_families(states):
    fams=sorted({x['parent_composite_id'] for x in states});by=defaultdict(list)
    for f in fams:by[f.split('_')[1] if '_' in f else f].append(f)
    rng=random.Random(SEED);train=[];val=[]
    for mkv,fs in sorted(by.items()):
        fs=sorted(fs);rng.shuffle(fs);val.extend(fs[:3]);train.extend(fs[3:12])
    return {'seed':SEED,'train_families':sorted(train),'validation_families':sorted(val),'intersection':sorted(set(train)&set(val))}

def main():
    random.seed(SEED); scenarios=pipe.load_scenarios(MAN);base_policy,source_hash=load_v2();states=[];candidates=[];seen=set();audit=Counter()
    # Reuse completed proxy pass when present; only remap its base-instance
    # field from the immutable expanded manifest before planning gold labels.
    existing_s=OUT/'expanded_state_manifest.jsonl'; existing_c=OUT/'expanded_candidate_labels.jsonl'
    if existing_s.exists() and existing_c.exists():
        states=readjl(existing_s); candidates=readjl(existing_c)
        smap={s.scenario_id:str(s.metadata.get('row',{}).get('base_instance')).lower() for s in scenarios}
        for r in states+candidates:
            if r.get('scenario_id') in smap:r['base_instance']=smap[r['scenario_id']]
        writejl(existing_s,states);writejl(existing_c,candidates)
    else:
        existing_s=None
    if existing_s is None:
        pass
    '''
    for sc in scenarios:
        e=pipe.make_env(sc,max_steps=100);ig_prefix=[];deviation=None
        checkpoints=[]
        while not e.done and len(checkpoints)<6:
            o=build_greedy_residual_observation_from_env(e);rows=enumerate_legal_rows(e,o,check_equivalence=True);checkpoints.append((list(ig_prefix),'ig_reference'))
            if deviation is None and rows:
                d=base_policy.forward_observation(o,deterministic=True,forced_gate_id=1);f=int(d.flat_action_index)
                if f!=int(o.greedy_flat_action_index) and any(x['flat']==f for x in rows):deviation=(ig_prefix+[f],'v2_residual_deviation')
            ig_prefix.append(int(o.greedy_flat_action_index));e.step(int(o.greedy_flat_action_index))
        if deviation:checkpoints.extend([deviation,(deviation[0]+ig_prefix[:1],'v2_residual_deviation')])
        # One deterministic state per scene for the fixed-budget gold pass;
        # the manifest still records trajectory construction metadata.
        for prefix,traj in checkpoints[:1]:
            env=make_env(sc,prefix);o=build_greedy_residual_observation_from_env(env)
            if env.done:continue
            fingerprint=fp(env)
            if fingerprint in seen:continue
            seen.add(fingerprint);sid=f"{sc.scenario_id}::s{env.step_count}::{fingerprint[:10]}";ig=int(o.greedy_flat_action_index);moves=env.get_candidate_actions();rows=enumerate_legal_rows(env,o,check_equivalence=True);im,_,ie=evaluate_candidate(env.context,moves[ig],env.objective_weights);ij=None if ie or im is None else float(im.get('J'))
            states.append({'state_id':sid,'scenario_id':sc.scenario_id,'parent_composite_id':fam(sc),'base_instance':mk(sc),'state_step':env.step_count,'fingerprint':fingerprint,'trajectory_type':traj,'prefix_actions':prefix,'ig_flat':ig,'candidate_count':len(rows)})
            # Proxy evaluation is expensive. Keep IG, one representative row
            # per operator, and a deterministic round-robin of remaining
            # non-equivalent candidates; gold planning later selects 120/MK.
            chosen=[];seen_ops=set()
            for r in rows:
                if r.get('equivalent_to_ig'): continue
                if r.get('operator') not in seen_ops:
                    chosen.append(r);seen_ops.add(r.get('operator'))
            for r in rows:
                if r.get('equivalent_to_ig') or r in chosen: continue
                if len(chosen)>=4: break
                chosen.append(r)
            for r in chosen:
                mm,_,err=evaluate_candidate(env.context,moves[r['flat']],env.objective_weights);pj=None if err or mm is None else float(mm.get('J'));pg=None if pj is None or ij is None else (ij-pj)/(1+abs(ij));candidates.append({**r,'state_id':sid,'scenario_id':sc.scenario_id,'parent_composite_id':fam(sc),'base_instance':mk(sc),'state_step':env.step_count,'fingerprint':fingerprint,'trajectory_type':traj,'prefix_actions':prefix,'ig_flat':ig,'ig_proxy_J':ij,'proxy_J':pj,'proxy_gain':pg,'label_source':'proxy' if pg is not None else 'unknown'});audit['candidates']+=1
            audit['states']+=1
    '''
    # Ensure the fixed gold plan has 120 candidate states per MK.  When the
    # proxy pass was intentionally thinned, recover additional legal rows
    # from the same immutable states without using proxy outcomes to select.
    if len(candidates) < 720:
        scmap={s.scenario_id:s for s in scenarios};known={(x['state_id'],x['flat']) for x in candidates}
        for st in states:
            env=make_env(scmap[st['scenario_id']],st['prefix_actions']);o=build_greedy_residual_observation_from_env(env)
            for r in enumerate_legal_rows(env,o,check_equivalence=True):
                key=(st['state_id'],r['flat'])
                if r.get('equivalent_to_ig') or key in known: continue
                candidates.append({**r,'state_id':st['state_id'],'scenario_id':st['scenario_id'],'parent_composite_id':st['parent_composite_id'],'base_instance':st['base_instance'],'state_step':st['state_step'],'fingerprint':st['fingerprint'],'trajectory_type':st['trajectory_type'],'prefix_actions':st['prefix_actions'],'ig_flat':st['ig_flat'],'ig_proxy_J':None,'proxy_J':None,'proxy_gain':None,'label_source':'unscored_legal'})
                known.add(key)
    split=split_families(states);writejl(OUT/'expanded_state_manifest.jsonl',states);writejl(OUT/'expanded_candidate_labels.jsonl',candidates);writej(OUT/'expanded_family_split.json',split);writej(OUT/'expanded_dataset_audit.json',{'source_actor_hash':source_hash,'states':len(states),'candidates':len(candidates),'states_by_mk':dict(Counter(x['base_instance'] for x in states)),'candidate_proxy_signs':dict(Counter('positive' if (x.get('proxy_gain') or 0)>EPS else ('negative' if (x.get('proxy_gain') or 0)<-EPS else 'equal') for x in candidates if x.get('proxy_gain') is not None)),'formal_test_accessed':False})
    # Fixed plan: exactly 120 rows per MK where available, before any gold outcome.
    grouped=defaultdict(list)
    for x in candidates:
        if not x.get('equivalent_to_ig'):grouped[x['base_instance']].append(x)
    plan=[]
    for mkv in sorted(grouped):
        rows=sorted(grouped[mkv],key=lambda x:(x['parent_composite_id'],x['state_id'],x['operator'],x['candidate'],x['flat']))
        plan.extend([{**x,'gold_id':f'g{len(plan):04d}','split':'train' if x['parent_composite_id'] in split['train_families'] else 'validation'} for x in rows[:120]])
    writejl(OUT/'expanded_gold_plan.jsonl',plan)
    gate=RelativeIGAcceptanceGate(max_steps=100,mode='G0',cache_size=512);scmap={s.scenario_id:s for s in scenarios};gold=[]
    for i,item in enumerate(plan):
        env=make_env(scmap[item['scenario_id']],item['prefix_actions']);ib=gate._run_branch(env,int(item['ig_flat']));rb=gate._run_branch(env,int(item['flat']));valid=bool(ib.get('explicit_valid') and rb.get('explicit_valid') and not ib.get('truncated') and not rb.get('truncated') and ib.get('J') is not None and rb.get('J') is not None);gain=None if not valid else (float(ib['J'])-float(rb['J']))/(1+abs(float(ib['J'])));gold.append({'gold_id':item['gold_id'],'state_id':item['state_id'],'scenario_id':item['scenario_id'],'parent_composite_id':item['parent_composite_id'],'base_instance':item['base_instance'],'split':item['split'],'flat':item['flat'],'action_key':item['action_key'],'proxy_gain':item['proxy_gain'],'ig_branch':ib,'candidate_branch':rb,'gold_gain':gain,'comparable':valid})
        if (i+1)%120==0:writejl(OUT/f'gold_batch_{(i+1)//120:02d}.jsonl',gold[i-119:i+1])
    writejl(OUT/'expanded_gold_branches.jsonl',gold);writej(OUT/'expanded_gold_audit.json',{'planned':len(plan),'comparable':sum(x['comparable'] for x in gold),'positive':sum(x.get('gold_gain') is not None and x['gold_gain']>EPS for x in gold),'negative':sum(x.get('gold_gain') is not None and x['gold_gain']<-EPS for x in gold),'equal':sum(x.get('gold_gain') is not None and abs(x['gold_gain'])<=EPS for x in gold),'formal_test_accessed':False});print(json.dumps({'states':len(states),'candidates':len(candidates),'plan':len(plan),'gold':len(gold),'split':split},ensure_ascii=False))
if __name__=='__main__':main()

