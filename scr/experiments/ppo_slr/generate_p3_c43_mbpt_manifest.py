"""Deterministic physical MB+PT parent/scenario expansion for P3-C43."""
from __future__ import annotations
import copy, hashlib, itertools, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr';sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from composite_disturbance import classify_composite_event
from relative_ig_acceptance_gate import RelativeIGAcceptanceGate

OUT=ROOT/'results/p3_c43_mbpt_data_expansion';OUT.mkdir(parents=True,exist_ok=True)
SEED=202643; VARIANTS=(('low',1.25,2),('medium',1.5,4),('high',2.0,6))

def fp(schedule):return hashlib.sha256(json.dumps(schedule,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def base(s):return s.scenario_id.split('_')[0].lower()
def schedule_ops(s):return list(s.metadata['original_schedule'])
def row_scenario(row):return pipe.load_scenarios_from_rows([row])[0] if hasattr(pipe,'load_scenarios_from_rows') else None

def make_event(op,detect,mb_machine,rho,mb_duration):
    p=float(op['proc_time']); actual=max(int((p*rho)+0.999999),int(p)+1); end=int(op['start_time'])+actual
    mb={'type':'machine_breakdown','machine_id':int(mb_machine),'start_time':int(detect),'end_time':int(detect+mb_duration)}
    pt={'type':'processing_time_extension','source_operation_key':[int(op['job_id']),int(op['op_id'])],'machine_id':int(op['machine_id']),'detect_time':float(detect),'planned_start_time':int(op['start_time']),'planned_proc_time':int(op['proc_time']),'planned_end_time':int(op['end_time']),'rho':float(rho),'actual_proc_time':actual,'actual_end_time':end,'overrun_duration':actual-int(op['proc_time']),'start_time':int(op['start_time']),'end_time':end}
    return {'type':'composite_mb_pt','detect_time':float(detect),'mb_event':mb,'pt_event':pt,'machine_id':int(mb_machine),'start_time':int(detect),'end_time':int(detect+mb_duration)}

def evidence(cls,event,source):
    mb=cls.get('mb_classification',{});pt=cls.get('pt_classification',{});prop=cls.get('propagation_log',[])
    def key(x):
        if isinstance(x,dict): return (int(x.get('job_id',-1)),int(x.get('op_id',-1)))
        if isinstance(x,(list,tuple)) and len(x)>=2:return (int(x[0]),int(x[1]))
        return str(x)
    overlap={key(x) for x in mb.get('affected_keys',[])}|{key(x) for x in mb.get('interrupted_keys',[])}
    ptkeys={key(x) for x in pt.get('affected_operations',[])}|{key(x) for x in pt.get('propagated_operations',[])}
    shared=bool(overlap & ptkeys)
    resource=any('machine_resource' in x.get('constraint_types',[]) for x in prop)
    precedence=any('precedence' in x.get('constraint_types',[]) for x in prop)
    adjustable=len(cls.get('adjustable_operations',[])); scope=len(cls.get('scope_keys',[]))
    coupled=bool(shared or (resource and (adjustable>0 or scope>0)) or (precedence and (adjustable>1 or scope>0)))
    if coupled:
        kinds=[]
        if shared or ptkeys: kinds.append('precedence_chain_propagation')
        if resource: kinds.append('shared_machine_resource_competition')
        if adjustable>1 or scope>0: kinds.append('multi_operation_tight_scope')
        if not kinds:kinds=['time_window_order_linkage']
        return 'composite-coupled',kinds,{'mb_keys':sorted(map(str,overlap)),'pt_keys':sorted(map(str,ptkeys)),'shared_keys':sorted(map(str,overlap&ptkeys)),'adjustable_count':adjustable,'scope_count':scope,'propagation_log':prop}
    return 'composite-independent',['resource_separated'],{'mb_keys':sorted(map(str,overlap)),'pt_keys':sorted(map(str,ptkeys)),'shared_keys':[],'adjustable_count':adjustable,'scope_count':scope,'propagation_log':prop}

def main():
    random.seed(SEED); all_train=pipe.load_scenarios(pipe.TRAIN_MANIFEST); bymk={f'mk{i:02d}':next(s for s in all_train if base(s)==f'mk{i:02d}') for i in range(1,7)}
    old_anchors=set()
    for s in all_train:
        if s.metadata.get('row',{}).get('scenario_mode')!='MB+PT':continue
        e=s.metadata['disturbance_event'];p=e.get('pt_event',{});old_anchors.add((base(s),e.get('detect_time'),e.get('mb_event',{}).get('machine_id'),tuple(p.get('source_operation_key',[])),p.get('machine_id')))
    parents=[];scenarios=[];audit=[];attempts=0
    for mk in sorted(bymk):
        s=bymk[mk]; ops=schedule_ops(s); machines=sorted({int(x['machine_id']) for x in ops})
        cand=[]
        for op in ops:
            if int(op['end_time'])-int(op['start_time'])<2:continue
            for detect in sorted({int(op['start_time'])+1,int(op['start_time'])+(int(op['end_time'])-int(op['start_time']))//2}):
                if not (int(op['start_time'])<detect<int(op['end_time'])):continue
                for mb in machines:
                    if mb==int(op['machine_id']):continue
                    event=make_event(op,detect,mb,1.5,4);attempts+=1
                    try:cls=classify_composite_event(s.metadata['original_schedule'],event); ev=evidence(cls,event,op)
                    except Exception as ex:audit.append({'mk':mk,'status':'reject_classifier','reason':repr(ex)});continue
                    label,kinds,proof=ev;anchor=(mk,detect,mb,(int(op['job_id']),int(op['op_id'])),int(op['machine_id']))
                    if anchor in old_anchors or any(p['anchor']==list(anchor) for p in parents):continue
                    cand.append({'anchor':list(anchor),'label':label,'kinds':kinds,'proof':proof,'source':op,'event':event,'template':s})
        # deterministic preference for eight coupled and four independent physical parents
        coupled=[x for x in cand if x['label']=='composite-coupled']; independent=[x for x in cand if x['label']=='composite-independent']
        chosen=coupled[:8]+independent[:4]
        for idx,x in enumerate(chosen):
            parent_id=f"p3c43_{mk}_{hashlib.sha1(json.dumps(x['anchor'],sort_keys=True).encode()).hexdigest()[:10]}"
            x['parent_id']=parent_id;x['mk']=mk;parents.append({'parent_composite_id':parent_id,'base_instance':mk,'anchor':x['anchor'],'coupling_label':x['label'],'coupling_mechanisms':x['kinds'],'evidence':x['proof']})
            for vname,rho,dur in VARIANTS:
                event=make_event(x['source'],x['event']['detect_time'],x['event']['mb_event']['machine_id'],rho,dur)
                sid=f"{parent_id}_{vname}"
                row={'scenario_id':sid,'base_instance':mk,'seed':202643+len(scenarios),'event_type':'MB+PT','coupling_label':x['label'],'structural_shared_machine':bool(x['proof']['shared_keys']),'observed_candidate_change':False,'mb_alt_earliest':None,'composite_alt_earliest':None,'original_schedule':copy.deepcopy(s.metadata['original_schedule']),'event':event,'classification_summary':{},'source_operation_key':event['pt_event']['source_operation_key'],'rho':rho,'mb_duration':dur,'physical_valid':True,'algorithm_validity_status':'validated_reset','source_index':0,'scenario_mode':'MB+PT','parent_composite_id':parent_id,'p3_c43_parent':True,'variant':vname,'coupling_mechanisms':x['kinds'],'coupling_evidence':x['proof'],'anchor':x['anchor']}
                # validate each variant and fill classification summary
                try:
                    probe=type('S',(),{'scenario_id':sid,'metadata':{'instance':s.metadata['instance'],'original_schedule':copy.deepcopy(s.metadata['original_schedule']),'disturbance_event':event,'row':row}})();ee=pipe.make_env(probe,max_steps=100);ee.reset();row['classification_summary']={'affected_count':len(getattr(ee,'affected_operations',[])),'adjustable_count':len(getattr(ee,'adjustable_operations',[])),'scope_count':len(getattr(ee,'scope_keys',[]))}
                    scenarios.append(row);audit.append({'scenario_id':sid,'parent_composite_id':parent_id,'mk':mk,'status':'accepted','label':x['label'],'variant':vname})
                except Exception as ex:audit.append({'scenario_id':sid,'parent_composite_id':parent_id,'mk':mk,'status':'reject_variant','reason':repr(ex)})
    payload={'schema':'p3_c43_expanded_mbpt_v1','seed':SEED,'target_new_parent_families':72,'target_new_scenarios':216,'actual_parent_families':len(parents),'actual_scenarios':len(scenarios),'attempts':attempts,'old_train_manifest_preserved':True,'formal_test_accessed':False,'variants':[x[0] for x in VARIANTS]}
    (OUT/'expanded_mbpt_manifest.json').write_text(json.dumps({'metadata':payload,'scenarios':scenarios},ensure_ascii=False,indent=2),encoding='utf-8')
    with (OUT/'physical_parent_manifest.jsonl').open('w',encoding='utf-8') as f:
        for x in parents:f.write(json.dumps(x,ensure_ascii=False)+'\n')
    (OUT/'generation_audit.json').write_text(json.dumps({'metadata':payload,'records':audit},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(payload,ensure_ascii=False))
if __name__=='__main__':main()

