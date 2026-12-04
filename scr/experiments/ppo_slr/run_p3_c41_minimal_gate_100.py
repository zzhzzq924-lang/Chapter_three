"""P3-C41 minimal closed loop: family calibration then six fixed dev scenarios."""
import argparse, hashlib, json, math, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from greedy_residual_action_space import INTERVENE
from relative_ig_acceptance_gate import RelativeIGAcceptanceGate
from run_p3_c41_relative_gate_evaluation import load_v2, normalize_labels, run_one

OUT=ROOT/'results/p3_c41_effective_learning'; OUT.mkdir(parents=True,exist_ok=True)
CAL=OUT/'minimal_gate_calibration_100.jsonl'; FINAL=OUT/'minimal_gate_100_final.jsonl'

def family_of(sc):
    return str(sc.metadata.get('row',{}).get('parent_composite_id') or sc.scenario_id)
def kind(sc):
    sid=sc.scenario_id
    row=sc.metadata.get('row',{})
    if row.get('scenario_mode') in {'PT-only','PT_only'} or row.get('event_type')=='processing_time_extension': return 'PT'
    if row.get('scenario_mode') in {'MB-only','MB_only'} or row.get('event_type')=='machine_breakdown': return 'MB'
    if sid.endswith('_MB_only'): return 'MB'
    if sid.endswith('_PT_only'): return 'PT'
    return 'COMPOSITE'
def split_families(scenarios):
    fam_kind={}; fam_kinds={}; fam_base={}
    for s in scenarios:
        f=family_of(s); fam_kinds.setdefault(f,set()).add(kind(s)); fam_base.setdefault(f,str(s.metadata.get('row',{}).get('base_instance',s.scenario_id.split('_')[0])))
    for f,ks in fam_kinds.items(): fam_kind[f]=('PT' if 'PT' in ks else ('MB' if 'MB' in ks else 'COMPOSITE'))
    fams=sorted(fam_kind); import random; rng=random.Random(735039); rng.shuffle(fams)
    train=set(fams[:max(1,int(len(fams)*.8))]); val=set(fams)-train
    def strat(pool,n):
        # deterministic category/base-instance round robin; never fill from MK01 only
        chosen=[]; used_bases=set()
        for k in ('MB','PT','COMPOSITE'):
            candidates=[f for f in pool if fam_kind[f]==k]
            for f in candidates:
                if fam_base[f] not in used_bases:
                    chosen.append(f); used_bases.add(fam_base[f]); break
        for f in pool:
            if len(chosen)>=n: break
            if f not in chosen: chosen.append(f)
        return chosen[:n]
    return strat(sorted(train),12),strat(sorted(val),4),fam_kind
def representative_scenarios(scenarios,families):
    by={}
    for s in scenarios:
        f=family_of(s)
        if f in families: by.setdefault(f,[]).append(s)
    out=[]
    for f,v in sorted(by.items()):
        preferred='PT_only' if any(kind(x)=='PT' for x in v) else ('MB_only' if any(kind(x)=='MB' for x in v) else None)
        cand=[x for x in v if preferred and preferred in x.scenario_id] or v
        out.append(sorted(cand,key=lambda x:x.scenario_id)[0])
    return out
def actor_proposals(sc,actor,ah,max_states=3):
    env=pipe.make_env(sc,max_steps=100); gate=RelativeIGAcceptanceGate(max_steps=100,mode='G0')
    rows=[]
    while not env.done and env.step_count<100 and len(rows)<max_states:
        obs=build_greedy_residual_observation_from_env(env); ig=int(obs.greedy_flat_action_index)
        out=actor.forward_observation(obs,deterministic=True,forced_gate_id=INTERVENE if any(obs.residual_flat_action_mask) else None)
        proposal=int(out.flat_action_index)
        if proposal!=ig:
            d=gate.decide(env,ig,proposal)
            rows.append({'scenario_id':sc.scenario_id,'family_id':family_of(sc),'kind':kind(sc),'state_step':env.step_count,'ig_action':ig,'residual_action':proposal,'ig_branch':d.get('ig_branch'),'residual_branch':d.get('residual_branch'),'predicted_gain':d.get('predicted_gain'),'gain_normalized':d.get('gain_normalized'),'reason':d.get('reason'),'actor_hash':ah})
            env.step(int(d['executed_action']))
        else: env.step(ig)
    return rows
def calibrate(actor,ah,scenarios):
    tr,val,fk=split_families(scenarios); selected=representative_scenarios(scenarios,tr+val)
    all_rows=[]
    for s in selected: all_rows.extend(actor_proposals(s,actor,ah,3))
    CAL.write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in all_rows)+'\n',encoding='utf-8')
    train_set=set(tr); positives=[]; counts={'train':{},'validation':{}}
    for r in all_rows:
        group='train' if r['family_id'] in train_set else 'validation'; counts[group][r['kind']]=counts[group].get(r['kind'],0)+1
        ib,rb=r.get('ig_branch') or {},r.get('residual_branch') or {}
        if ib.get('explicit_valid') and rb.get('explicit_valid') and not ib.get('truncated') and not rb.get('truncated') and r.get('gain_normalized') is not None and r['gain_normalized']>1e-6 and group=='train': positives.append(float(r['gain_normalized']))
    positives.sort(); d={'actor_hash':ah,'family_seed':735039,'train_families':tr,'validation_families':val,'sample_count':len(all_rows),'positive_normal_train_count':len(positives),'counts_by_group_kind':counts,'threshold_status':'reliable' if len(positives)>=20 else 'insufficient'}
    if len(positives)>=20:
        d['threshold_top10']=positives[int(math.floor(.90*(len(positives)-1)))]; d['threshold_top5']=positives[int(math.floor(.95*(len(positives)-1)))]
    else: d['selected_gate']='G1'; d['epsilon']=1e-6
    (OUT/'minimal_gate_calibration_100_summary.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8'); return d
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run-final',action='store_true'); args=ap.parse_args(); actor,ah=load_v2(); scenarios=pipe.load_scenarios(pipe.TRAIN_MANIFEST)
    cal=calibrate(actor,ah,scenarios); print(json.dumps(cal,ensure_ascii=False))
    if not args.run_final:return
    dev=pipe.load_scenarios(pipe.DEV_MANIFEST); ids=['mk07_td467_m2_d2_rho1.25_s20261149_MB_PT','mk08_td47_m1_d2_rho1.25_s20261153_MB_PT','mk07_td21_m1_d2_rho1.25_s20269510','mk07_td467_m2_d2_rho1.25_s20261149_MB_only','mk07_td467_m2_d2_rho1.25_s20261149_PT_only','mk08_td47_m1_d2_rho1.25_s20261153_PT_only']; chosen=[s for sid in ids for s in dev if s.scenario_id==sid]
    if len(chosen)!=6: raise RuntimeError(f'fixed scenario selection returned {len(chosen)}')
    existing={}
    if FINAL.exists():
        for line in FINAL.read_text(encoding='utf-8').splitlines():
            try:
                x=json.loads(line); existing[(x.get('model'),x.get('scenario_id'),x.get('checkpoint_hash'),x.get('gate_mode'),x.get('max_steps'))]=x
            except Exception: pass
    mode=cal.get('selected_gate','G2' if cal.get('threshold_status')=='reliable' else 'G1'); threshold=cal.get('threshold_top10') if mode=='G2' else None
    for m in ('IG','actor_only','gated'):
        for s in chosen:
            key=(m,s.scenario_id,ah if m!='IG' else 'ig',mode,100)
            if key in existing: continue
            row=run_one(s,m,actor,ah,100,1e-6,mode,threshold); row['calibration_file']=str(OUT/'minimal_gate_calibration_100_summary.json'); row['selected_gate']=mode
            with FINAL.open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
    print(json.dumps({'records':sum(1 for _ in FINAL.open(encoding='utf-8')),'selected_gate':mode,'actor_hash':ah},ensure_ascii=False))
if __name__=='__main__': main()

