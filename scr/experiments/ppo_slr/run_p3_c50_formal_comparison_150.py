"""P3-C50 formal 4-method evaluation on the frozen 150-event manifest."""
from __future__ import annotations
import copy, hashlib, json, os, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from fjsp_parser import load_fjsp_instance
from run_p3_c50_baselines import scenario_from_row, rs_episode, QNet, env_for, evaluate_dqn, OUT
import run_p3_c49_formal_comparison_100 as c49
import torch
MAN=OUT/'formal_manifest_150.json'; RESULTS=OUT/'formal_results_600.jsonl'; MAX_STEPS=100
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_rows(): return json.loads(MAN.read_text(encoding='utf8'))['scenarios']
def ig_row(sc):
    t=time.perf_counter(); x=c49.run_ig(sc); return {'method':'IG','scenario_id':sc.scenario_id,'base_instance':sc.metadata['row'].get('base_instance'),'parent_composite_id':sc.metadata['row'].get('parent_composite_id'),'coupling_label':sc.metadata['row'].get('coupling_label'),'J':x[1].get('J'),'feasible':bool(x[1].get('feasible')),'truncated':bool(x[1].get('truncated')),'steps':x[1].get('steps'),'runtime_seconds':time.perf_counter()-t,'actions':x[1].get('actions'),'final_schedule':x[1].get('schedule'),'formal_test_accessed':True}
def rs_row(sc):
    x=rs_episode(sc); return {'method':'RS_MBPT','scenario_id':sc.scenario_id,'base_instance':sc.metadata['row'].get('base_instance'),'parent_composite_id':sc.metadata['row'].get('parent_composite_id'),'coupling_label':sc.metadata['row'].get('coupling_label'),'J':x.get('J'),'feasible':x.get('feasible'),'truncated':x.get('truncated'),'steps':x.get('steps'),'runtime_seconds':x.get('runtime_seconds'),'actions':x.get('actions'),'final_schedule':x.get('final_schedule'),'failed_no_legal':x.get('failed_no_legal'),'formal_test_accessed':True, **{k:x.get(k) for k in ('makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count')}}
def dqn_row(sc,net):
    x=evaluate_dqn(net,[sc])[0]; return {'method':'Masked_DQN','scenario_id':sc.scenario_id,'base_instance':sc.metadata['row'].get('base_instance'),'parent_composite_id':sc.metadata['row'].get('parent_composite_id'),'coupling_label':sc.metadata['row'].get('coupling_label'),**x,'formal_test_accessed':True}
def c48_row(sc,net):
    x=c49.run_c48(sc,net); x['method']='GR_HM_PPO_C48_RP1'; return x
def main():
    import argparse; ap=argparse.ArgumentParser(); ap.add_argument('--methods',default='IG,RS,DQN,C48'); ap.add_argument('--resume',action='store_true'); ap.add_argument('--dqn-checkpoint',default=None); a=ap.parse_args()
    rows=load_rows(); scenarios=[scenario_from_row(r) for r in rows]; methods=[m.strip().upper() for m in a.methods.split(',')]; done=set()
    if a.resume and RESULTS.exists():
        for line in RESULTS.read_text(encoding='utf8').splitlines():
            try:
                z=json.loads(line); done.add((z.get('method'),z.get('scenario_id')))
            except Exception: pass
    dqn=None
    if 'DQN' in methods:
        ck=Path(a.dqn_checkpoint) if a.dqn_checkpoint else OUT/'masked_dqn_seed_0_best.pt'; dqn=QNet(); dqn.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict']); dqn.eval()
    c48_model=c49.load_model() if 'C48' in methods else None
    with RESULTS.open('a',encoding='utf8') as fh:
      for m in methods:
        keym={'IG':'IG','RS':'RS_MBPT','DQN':'Masked_DQN','C48':'GR_HM_PPO_C48_RP1'}.get(m,m)
        for idx,sc in enumerate(scenarios,1):
            if (keym,sc.scenario_id) in done: continue
            try:
                row=ig_row(sc) if m=='IG' else rs_row(sc) if m=='RS' else dqn_row(sc,dqn) if m=='DQN' else c48_row(sc,c48_model)
            except Exception as ex: row={'method':keym,'scenario_id':sc.scenario_id,'status':'ERROR','error':repr(ex),'traceback':traceback.format_exc(),'formal_test_accessed':True}
            fh.write(json.dumps(row,ensure_ascii=False,default=str)+'\n'); fh.flush(); os.fsync(fh.fileno()); done.add((keym,sc.scenario_id)); (OUT/'formal_heartbeat.json').write_text(json.dumps({'completed':len(done),'expected':len(methods)*len(scenarios),'method':keym,'scenario_id':sc.scenario_id},ensure_ascii=False),encoding='utf8')
    allrows=[json.loads(x) for x in RESULTS.read_text(encoding='utf8').splitlines() if x.strip()]; summaries=[]
    for m in sorted(set(x.get('method') for x in allrows)):
        rs=[x for x in allrows if x.get('method')==m and x.get('J') is not None]; summaries.append({'method':m,'n':len(rs),'mean_J':sum(float(x['J']) for x in rs)/len(rs) if rs else None,'feasible':sum(bool(x.get('feasible')) for x in rs),'truncated':sum(bool(x.get('truncated')) for x in rs)})
    (OUT/'formal_summary.json').write_text(json.dumps({'manifest_sha256':sha(MAN),'scenario_count':len(scenarios),'expected_records':len(methods)*len(scenarios),'actual_records':len(allrows),'summaries':summaries,'formal_test_accessed':True},ensure_ascii=False,indent=2),encoding='utf8'); print(json.dumps(summaries,ensure_ascii=False))
if __name__=='__main__': main()

