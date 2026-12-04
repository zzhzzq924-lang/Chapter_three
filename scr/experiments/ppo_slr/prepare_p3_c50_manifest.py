"""Create the fixed P3-C50 150-parent MB+PT manifest without algorithm scoring."""
from __future__ import annotations
import copy, hashlib, json, math, random, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from composite_disturbance import classify_composite_event
from run_p3_c11_v1_preservation import scenario

OUT=ROOT/'results/p3_c50_formal_comparison_150'; OUT.mkdir(parents=True,exist_ok=True); SEED=202651
def key(o): return (int(o['job_id']),int(o['op_id']))
def mk_event(op,detect,mb,rho,dur):
    p=int(op['proc_time']); actual=max(int(math.ceil(p*float(rho))),p+1)
    return {'type':'composite_mb_pt','detect_time':float(detect),
      'mb_event':{'type':'machine_breakdown','machine_id':int(mb),'start_time':int(detect),'end_time':int(detect+dur)},
      'pt_event':{'type':'processing_time_extension','source_operation_key':[int(op['job_id']),int(op['op_id'])],'machine_id':int(op['machine_id']),'detect_time':float(detect),'planned_start_time':int(op['start_time']),'planned_proc_time':p,'planned_end_time':int(op['end_time']),'rho':float(rho),'actual_proc_time':actual,'actual_end_time':int(op['start_time'])+actual,'overrun_duration':actual-p,'start_time':int(op['start_time']),'end_time':int(op['start_time'])+actual},
      'machine_id':int(mb),'start_time':int(detect),'end_time':int(detect+dur)}
def main():
    rng=random.Random(SEED)
    source=ROOT/'results/p3_c43_mbpt_data_expansion/expanded_mbpt_manifest.json'
    base_rows=json.loads(source.read_text(encoding='utf8'))['scenarios']
    pilot=json.loads((ROOT/'results/p3_c4_training_preparation_20261125/expanded_pilot_scenarios.json').read_text(encoding='utf8'))
    base_rows += [r for r in pilot if str(r.get('base_instance','')).lower() in {f'mk{i:02d}' for i in range(7,11)} and str(r.get('scenario_mode','')).upper()=='MB+PT']
    first={}
    for r in base_rows: first.setdefault(str(r['base_instance']).lower(),r)
    # Use one immutable initial schedule per MK and deterministic anchor
    # enumeration.  No J, solver result, or model output is consulted.
    scenarios=[]; parents=[]; used=set()
    for mk in range(1,11):
        base=f'mk{mk:02d}'; rows=[r for r in base_rows if str(r['base_instance']).lower()==base]
        template=rows[0] if rows else first[base]; ops=template['original_schedule']; machines=sorted({int(o['machine_id']) for o in ops})
        candidates=[]
        for oi,op in enumerate(ops):
            if len(candidates)>=30: break
            st,en=int(op['start_time']),int(op['end_time'])
            if en-st<2: continue
            for detect in (st+1, st+(en-st)//2):
                if len(candidates)>=30: break
                if not st<detect<en: continue
                for mb in machines:
                    if len(candidates)>=30: break
                    if mb==int(op['machine_id']): continue
                    for rho,dur in ((1.25,2),(1.5,4),(2.0,6),(1.25,4),(1.5,6)):
                        if len(candidates)>=30: break
                        ev=mk_event(op,detect,mb,rho,dur); anchor=(base,detect,mb,key(op),int(op['machine_id']),rho,dur)
                        if anchor in used: continue
                        try: cls=classify_composite_event(ops,ev)
                        except Exception: continue
                        if not cls.get('adjustable_operations'): continue
                        used.add(anchor); candidates.append((anchor,op,ev,cls))
        # fixed structural stratification: first 12 coupled then 3 independent
        coupled=[x for x in candidates if len(x[3].get('adjustable_operations',[]))>1]
        independent=[x for x in candidates if len(x[3].get('adjustable_operations',[]))<=1]
        chosen=(coupled[:12]+independent[:3])
        if len(chosen)<15: chosen=candidates[:15]
        if len(chosen)<15: raise RuntimeError(f'{base}: only {len(chosen)} physical anchors')
        for idx,(anchor,op,ev,cls) in enumerate(chosen[:15]):
            pid=f'p3c50_{base}_{idx:02d}_{hashlib.sha1(json.dumps(anchor).encode()).hexdigest()[:10]}'
            label='composite-coupled' if len(cls.get('adjustable_operations',[]))>1 else 'composite-independent'
            row={'scenario_id':f'{pid}_MB_PT','base_instance':base,'seed':SEED+len(scenarios),'event_type':'MB+PT','scenario_mode':'MB+PT','coupling_label':label,'parent_composite_id':pid,'original_schedule':copy.deepcopy(ops),'event':ev,'source_operation_key':ev['pt_event']['source_operation_key'],'rho':ev['pt_event']['rho'],'mb_duration':dur,'physical_valid':True,'algorithm_validity_status':'frozen_pre_evaluation','classification_summary':{'adjustable_count':len(cls.get('adjustable_operations',[])),'affected_count':len(cls.get('affected_operations',[]))},'generation_anchor':list(anchor)}
            scenarios.append(row); parents.append({'parent_composite_id':pid,'base_instance':base,'anchor':list(anchor),'coupling_label':label})
    payload={'schema':'p3_c50_formal_mbpt_manifest_v1','seed':SEED,'scenario_count':len(scenarios),'parents':parents,'scenarios':scenarios,'target_per_mk':15,'formal_test_accessed':False,'source_manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    (OUT/'formal_manifest_150.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    (OUT/'formal_manifest_150.sha256').write_text(hashlib.sha256((OUT/'formal_manifest_150.json').read_bytes()).hexdigest(),encoding='utf8')
    print(json.dumps({'scenario_count':len(scenarios),'per_mk':{f'mk{i:02d}':sum(r['base_instance']==f'mk{i:02d}' for r in scenarios) for i in range(1,11)},'sha256':hashlib.sha256((OUT/'formal_manifest_150.json').read_bytes()).hexdigest()},ensure_ascii=False))
if __name__=='__main__': main()

