"""Freeze 20 deterministic MB+PT scenarios for each pinned Hurink instance."""
from __future__ import annotations
import copy, hashlib, json, math, random, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from hurink_rdata_adapter import INSTANCE_NAMES, load_and_validate, build_checked_initial_schedule, source_sha256, DATA_DIR
from composite_disturbance import create_composite_mb_pt_event, classify_composite_event

OUT=ROOT/'results'/'p3_c53_hurink12_mbpt'; OUT.mkdir(parents=True,exist_ok=True); SEED=202653
UPSTREAM='ac4c3402312bfbeafcf4472d78be567d4e6b46ab'

def make_event(op, detect, mb_machine, rho, mb_duration):
    p=int(op['proc_time']); actual=max(int(math.ceil(p*rho)),p+1)
    pt={'type':'processing_time_extension','source_operation_key':[int(op['job_id']),int(op['op_id'])],
        'machine_id':int(op['machine_id']),'detect_time':float(detect),'planned_start_time':int(op['start_time']),
        'planned_proc_time':p,'planned_end_time':int(op['end_time']),'rho':float(rho),
        'actual_proc_time':actual,'actual_end_time':int(op['start_time'])+actual,
        'overrun_duration':actual-p,'start_time':int(op['start_time']),'end_time':int(op['start_time'])+actual}
    mb={'type':'machine_breakdown','machine_id':int(mb_machine),'start_time':int(detect),'end_time':int(detect+mb_duration)}
    return create_composite_mb_pt_event(mb,pt,float(detect))

def main():
    rng=random.Random(SEED); scenarios=[]; attempts=[]; source_reports=[]; seen=set()
    for name in INSTANCE_NAMES:
        inst,report=load_and_validate(name); source_reports.append({**report,'source_sha256':source_sha256(name)})
        original=build_checked_initial_schedule(inst); machines=list(range(1,int(inst['num_machines'])+1))
        candidates=[]
        for op in original:
            st,en=int(op['start_time']),int(op['end_time']); p=max(1,en-st)
            if en-st < 2: continue
            for frac in (.25,.5,.75):
                detect=st+max(1,min(en-st-1,int(round((en-st)*frac))))
                for mb in machines:
                    if mb==int(op['machine_id']): continue
                    for severity,(rho,frac_dur) in enumerate(((1.25,.25),(1.5,.5)),1):
                        dur=max(2,int(math.ceil(p*frac_dur)))
                        anchor=(name,tuple((int(op['job_id']),int(op['op_id']))),detect,mb,rho,dur)
                        if anchor in seen: continue
                        seen.add(anchor)
                        try:
                            event=make_event(op,detect,mb,rho,dur)
                            cls=classify_composite_event(original,event)
                            ok=bool(cls.get('adjustable_operations'))
                            reason='' if ok else 'empty_adjustable_scope'
                        except Exception as exc:
                            event=None; cls=None; ok=False; reason=type(exc).__name__+': '+str(exc)
                        attempts.append({'instance':name,'anchor':list(anchor[1:]),'severity':'light' if severity==1 else 'heavy','valid':ok,'reason':reason})
                        if ok:
                            candidates.append((severity,anchor,op,event,cls))
        for severity,label in ((1,'light'),(2,'heavy')):
            selected=[x for x in candidates if x[0]==severity]
            # Preserve the original C53 frozen-generation protocol: choose a
            # deterministic seeded sample rather than the first candidates.
            rng.shuffle(selected)
            selected=selected[:10]
            for idx,(_,anchor,op,event,cls) in enumerate(selected):
                sid=f"p3c53_{name.lower()}_{label}_{idx+1:02d}_{hashlib.sha1(json.dumps(anchor,sort_keys=True).encode()).hexdigest()[:10]}"
                scenarios.append({'scenario_id':sid,'base_instance':name,'severity':label,'seed':SEED+len(scenarios),
                    'source_commit':UPSTREAM,'scenario_mode':'MB+PT','coupling_label':'composite-coupled' if len(cls.get('adjustable_operations',[]))>1 else 'composite-independent',
                    'original_schedule':copy.deepcopy(original),'event':dict(event),'classification_summary':cls.get('classification_summary',{}),
                    'source_operation_key':event['pt_event']['source_operation_key'],'physical_valid':True,'algorithm_validity_status':'frozen_pre_evaluation','generation_anchor':list(anchor)})
    counts={n:sum(1 for s in scenarios if s['base_instance']==n) for n in INSTANCE_NAMES}
    payload={'schema':'p3_c53_hurink12_mbpt_manifest_v1','seed':SEED,'source_repository':'SchedulingLab/fjsp-instances','source_path':'hurink/rdata','source_commit':UPSTREAM,'license':'MIT (SchedulingLab, 2022)','scenario_count':len(scenarios),'target_per_instance':20,'severity_target':{'light':10,'heavy':10},'instances':list(INSTANCE_NAMES),'instance_reports':source_reports,'generation_attempts':attempts,'scenarios':scenarios,'counts_per_instance':counts,'formal_test_accessed':False,'algorithm_results_used_for_generation':False}
    (OUT/'hurink12_manifest.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    digest=hashlib.sha256((OUT/'hurink12_manifest.json').read_bytes()).hexdigest(); (OUT/'hurink12_manifest.sha256').write_text(digest,encoding='utf-8')
    (OUT/'source_manifest.json').write_text(json.dumps({'repository':'SchedulingLab/fjsp-instances','commit':UPSTREAM,'path':'hurink/rdata','license':'MIT','files':source_reports},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'scenario_count':len(scenarios),'counts_per_instance':counts,'attempts':len(attempts),'sha256':digest},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
