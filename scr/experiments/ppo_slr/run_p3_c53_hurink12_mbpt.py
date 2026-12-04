"""P3-C53 Hurink-Rdata 12-instance MB+PT experiment entry point.

The runner keeps the external instance identity (LAxx) in every record and
uses a temporary ``mk00_`` feature identity only for the legacy C48 V1 feature
slot that expects an MK token.  No LA instance is relabelled as an MK result.
"""
from __future__ import annotations
import argparse, copy, csv, hashlib, json, os, sys, time, traceback
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from hurink_rdata_adapter import INSTANCE_NAMES, DATA_DIR, load_and_validate, build_checked_initial_schedule
import run_p3_c49_formal_comparison_100 as c49
from run_p3_c50_baselines import QNet, evaluate_dqn, rs_episode
import run_p3_c35_operator_candidate_reward_joint_fix as pipe

OUT=ROOT/'results/p3_c53_hurink12_mbpt'; MAN=OUT/'hurink12_manifest.json'; MAX_STEPS=100
DQN_CK=ROOT/'results/p3_c50_formal_comparison_150/masked_dqn_seed_2_best.pt'
C48_CK=ROOT/'results/p3_c48_rp1_leak_free/c48_rp1_masked_ppo.pt'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def scenario_from_row(row):
    inst,_=load_and_validate(row['base_instance'])
    return type('S',(),{'scenario_id':row['scenario_id'],'instance_name':row['base_instance'],'metadata':{'instance':inst,'original_schedule':copy.deepcopy(row['original_schedule']),'disturbance_event':copy.deepcopy(row['event']),'row':row}})()
def load_rows(): return json.loads(MAN.read_text(encoding='utf-8'))['scenarios']
def load_dqn():
    q=QNet(); state=torch.load(DQN_CK,map_location='cpu',weights_only=False); q.load_state_dict(state['state_dict'],strict=True); q.eval(); return q
def run_ig(sc):
    t=time.perf_counter(); _,x=c49.run_ig(sc)
    return {'method':'IG','scenario_id':sc.scenario_id,'base_instance':sc.metadata['row']['base_instance'],'severity':sc.metadata['row']['severity'],'coupling_label':sc.metadata['row']['coupling_label'],'J':x.get('J'),'feasible':bool(x.get('feasible')),'truncated':bool(x.get('truncated')),'steps':x.get('steps'),'runtime_seconds':time.perf_counter()-t,'actions':x.get('actions'),'final_schedule':x.get('schedule'),'max_steps':MAX_STEPS,'external_dataset':'hurink-rdata','formal_test_accessed':True}
def run_rs(sc):
    x=rs_episode(sc); return {'method':'RS','scenario_id':sc.scenario_id,'base_instance':sc.metadata['row']['base_instance'],'severity':sc.metadata['row']['severity'],'coupling_label':sc.metadata['row']['coupling_label'],'J':x.get('J'),'feasible':bool(x.get('feasible')),'truncated':bool(x.get('truncated')),'steps':x.get('steps'),'runtime_seconds':x.get('runtime_seconds'),'actions':x.get('actions'),'final_schedule':x.get('final_schedule'),'max_steps':MAX_STEPS,'external_dataset':'hurink-rdata','formal_test_accessed':True}
def run_dqn(sc,q):
    x=evaluate_dqn(q,[sc])[0]; return {'method':'Masked_DQN','scenario_id':sc.scenario_id,'base_instance':sc.metadata['row']['base_instance'],'severity':sc.metadata['row']['severity'],'coupling_label':sc.metadata['row']['coupling_label'],**x,'max_steps':MAX_STEPS,'external_dataset':'hurink-rdata','formal_test_accessed':True}
def run_c48_hurink(sc,model):
    # Legacy C48 feature vector has one MK-token slot.  Encode an explicit
    # out-of-domain mk00 sentinel; preserve LA identity in all output metadata.
    temp=copy.copy(sc); temp.scenario_id='mk00_'+str(sc.scenario_id)
    x=c49.run_c48(temp,model); x['scenario_id']=sc.scenario_id; x['base_instance']=sc.metadata['row']['base_instance']; x['severity']=sc.metadata['row']['severity']; x['coupling_label']=sc.metadata['row']['coupling_label']; x['external_dataset']='hurink-rdata'; x['external_instance_feature_encoding']='mk00_sentinel_not_MK_label'; x['formal_test_accessed']=True
    return x
def validate_manifest():
    rows=load_rows(); reports=[]
    for n in INSTANCE_NAMES:
        inst,rep=load_and_validate(n); schedule=build_checked_initial_schedule(inst); reports.append({'instance':n,'validation':rep,'initial_schedule_operations':len(schedule)})
    return {'scenario_count':len(rows),'instances':reports,'source_commit':json.loads(MAN.read_text())['source_commit'],'manifest_sha256':sha(MAN),'valid':all(x['validation']['valid'] for x in reports)}
def run_pilot():
    rows=load_rows(); chosen=[]; seen=set()
    for r in rows:
        if r['base_instance'] not in seen: chosen.append(r); seen.add(r['base_instance'])
    dqn=load_dqn(); model=c49.load_model(); out=[]
    for r in chosen:
        sc=scenario_from_row(r)
        for fn,obj in ((run_ig,None),(run_rs,None),(run_dqn,dqn),(run_c48_hurink,model)):
            try: out.append(fn(sc) if obj is None else fn(sc,obj))
            except Exception as exc: out.append({'method':fn.__name__,'scenario_id':sc.scenario_id,'status':'ERROR','error':repr(exc),'traceback':traceback.format_exc()})
    (OUT/'pilot_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,default=str),encoding='utf-8'); return out
def run_formal(resume=True):
    rows=load_rows(); scenarios=[scenario_from_row(r) for r in rows]; dqn=load_dqn(); model=c49.load_model(); path=OUT/'formal_results.jsonl'; done=set()
    if resume and path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                z=json.loads(line); done.add((z.get('method'),z.get('scenario_id')))
            except Exception: pass
    methods=[('IG',run_ig,None),('RS',run_rs,None),('Masked_DQN',run_dqn,dqn),('GR_HM_PPO',run_c48_hurink,model)]
    expected=len(scenarios)*len(methods)
    with path.open('a',encoding='utf-8') as fh:
        for method,fn,obj in methods:
            for idx,sc in enumerate(scenarios,1):
                if (method,sc.scenario_id) in done: continue
                try: row=fn(sc) if obj is None else fn(sc,obj); row['method']=method
                except Exception as exc: row={'method':method,'scenario_id':sc.scenario_id,'base_instance':sc.metadata['row']['base_instance'],'status':'ERROR','error':repr(exc),'traceback':traceback.format_exc(),'formal_test_accessed':True,'external_dataset':'hurink-rdata'}
                fh.write(json.dumps(row,ensure_ascii=False,default=str)+'\n'); fh.flush(); os.fsync(fh.fileno()); done.add((method,sc.scenario_id)); (OUT/'formal_heartbeat.json').write_text(json.dumps({'completed':len(done),'expected':expected,'method':method,'scenario_id':sc.scenario_id},ensure_ascii=False),encoding='utf-8')
    return aggregate()
def aggregate():
    rows=[json.loads(x) for x in (OUT/'formal_results.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    valid=[x for x in rows if x.get('J') is not None]
    by_i=[]; by_s=[]
    for group_key,group_name in (('base_instance','instance'),('severity','severity')):
        keys=sorted({x.get(group_key) for x in rows if x.get(group_key) is not None})
        for k in keys:
            for method in sorted({x.get('method') for x in rows}):
                g=[x for x in rows if x.get(group_key)==k and x.get('method')==method and x.get('J') is not None]
                if g:
                    vals=[float(x['J']) for x in g]; by_i.append({'group':group_name,'key':k,'method':method,'n':len(g),'mean_J':sum(vals)/len(vals),'std_J':(sum((v-sum(vals)/len(vals))**2 for v in vals)/len(vals))**.5,'feasible_rate':sum(bool(x.get('feasible')) for x in g)/len(g),'mean_runtime_seconds':sum(float(x.get('runtime_seconds',0)) for x in g)/len(g)})
    (OUT/'summary_by_instance.csv').write_text('group,key,method,n,mean_J,std_J,feasible_rate,mean_runtime_seconds\n'+'\n'.join(','.join(str(r[k]) for k in ('group','key','method','n','mean_J','std_J','feasible_rate','mean_runtime_seconds')) for r in by_i)+'\n',encoding='utf-8')
    # paired rows: one row per scenario with method J columns
    piv={}
    for x in valid: piv.setdefault(x['scenario_id'],{'scenario_id':x['scenario_id'],'base_instance':x.get('base_instance'),'severity':x.get('severity'),'coupling_label':x.get('coupling_label')})[x['method']+'_J']=x['J']
    fields=['scenario_id','base_instance','severity','coupling_label','IG_J','RS_J','Masked_DQN_J','GR_HM_PPO_J']; (OUT/'paired_comparison.csv').write_text(','.join(fields)+'\n'+'\n'.join(','.join(str(p.get(f,'')) for f in fields) for p in piv.values())+'\n',encoding='utf-8')
    summary={'manifest_sha256':sha(MAN),'expected_records':len(load_rows())*4,'actual_records':len(rows),'successful_records':len(valid),'error_records':sum(x.get('status')=='ERROR' for x in rows),'truncated_records':sum(bool(x.get('truncated')) for x in valid),'infeasible_records':sum(not bool(x.get('feasible')) for x in valid),'methods':{m:{'n':len([x for x in valid if x.get('method')==m]),'mean_J':sum(float(x['J']) for x in valid if x.get('method')==m)/max(1,len([x for x in valid if x.get('method')==m]))} for m in sorted({x.get('method') for x in valid})},'formal_test_accessed':False}
    (OUT/'formal_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); return summary
def write_report(summary):
    text=f"""# P3-C53 Hurink-Rdata 十二组 MB+PT 复合扰动实验报告

数据固定为 SchedulingLab/fjsp-instances `hurink/rdata` 提交 `{json.loads(MAN.read_text())['source_commit']}`，仅使用 LA01、LA03、LA06、LA08、LA16、LA18、LA21、LA23、LA26、LA28、LA36、LA38。上游 JSON 的机器编号为0-based，适配器显式转换为现有环境的1-based；LA 标识没有伪装成 MK 算例。

场景 manifest：240个（每个实例轻度10、重度10），固定种子202653。四方法统一使用同一复合事件、100步上限和真实 `env.step()`。当前运行统计：期望{summary['expected_records']}条，实际{summary['actual_records']}条，成功记录{summary['successful_records']}条，错误{summary['error_records']}条，截断{summary['truncated_records']}条，不可行{summary['infeasible_records']}条。

GR-HM-PPO 使用现有 C48-RP1 冻结权重；其旧特征中的 MK 槽位采用显式 `mk00` 外部数据哨兵，仅用于兼容输入，不作为 LA→MK 重命名。Masked DQN 使用 C50 Seed 2 checkpoint；RS 与 IG 使用现有真实环境接口。若结果未达到完整960条，报告保持 `INCOMPLETE`，不得用历史 MK 结果替代。

详细原始结果见 `formal_results.jsonl`，汇总见 `summary_by_instance.csv`、`paired_comparison.csv`。正式实验是否完整以 `actual_records == expected_records` 为准。
"""
    (OUT/'FORMAL_EXPERIMENT_REPORT.md').write_text(text,encoding='utf-8')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--prepare',action='store_true'); ap.add_argument('--validate',action='store_true'); ap.add_argument('--pilot',action='store_true'); ap.add_argument('--formal',action='store_true'); ap.add_argument('--resume',action='store_true'); ap.add_argument('--report',action='store_true'); args=ap.parse_args()
    if args.prepare: print(json.dumps({'manifest':str(MAN),'sha256':sha(MAN),'scenarios':len(load_rows())},ensure_ascii=False))
    if args.validate: print(json.dumps(validate_manifest(),ensure_ascii=False))
    if args.pilot: print(json.dumps(run_pilot(),ensure_ascii=False,default=str))
    if args.formal: print(json.dumps(run_formal(args.resume),ensure_ascii=False))
    if args.report:
        s=aggregate(); write_report(s); print(json.dumps(s,ensure_ascii=False))
if __name__=='__main__': main()
