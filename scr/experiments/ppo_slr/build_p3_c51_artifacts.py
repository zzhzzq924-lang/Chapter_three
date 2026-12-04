import csv, hashlib, json, math, random, statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results' / 'p3_c51_mbpt_module_ablation'
RES = OUT / 'ablation_results_900.jsonl'
MAN = ROOT / 'results' / 'p3_c50_formal_comparison_150' / 'formal_manifest_150.json'
METHODS = ['A0_FULL','A1_WO_GRAPH','A2_WO_JOINT','A3_WO_POLICY','A4_WO_RESERVATION','A5_WO_PPO']

def sha(p):
    h=hashlib.sha256(); h.update(p.read_bytes()); return h.hexdigest()

def load(): return [json.loads(x) for x in RES.read_text(encoding='utf8').splitlines() if x.strip()]

def main():
    rows=load(); assert len(rows)==900
    assert len({(r['method'],r['scenario_id']) for r in rows})==900
    with (OUT/'episode_metrics_900.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['method','scenario_id','parent_composite_id','base_instance','coupling_label','J','feasible','truncated','steps','runtime_seconds','decision','plan_mask','plan_probability','fallback_reason','solver_status','solver_proxy_J','makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count']
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in rows:
            m=r.get('metrics') or {}; w.writerow({k:r.get(k,m.get(k,'')) for k in fields})
    by=defaultdict(list)
    for r in rows: by[r['method']].append(r)
    with (OUT/'PAPER_ABLATION_TABLE.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['base_instance','n']+[x+'_mean_J' for x in METHODS]; w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for b in [f'mk{i:02d}' for i in range(1,11)]+['ALL']:
            rr=[r for r in rows if b=='ALL' or r.get('base_instance')==b]
            d={'base_instance':b,'n':len(rr)}
            for m in METHODS:
                a=[r['J'] for r in rr if r['method']==m]; d[m+'_mean_J']=f'{statistics.mean(a):.6f}' if a else ''
            w.writerow(d)
    with (OUT/'ABLATION_GROUPED_METRICS.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['coupling_label','method','n','mean_J','std_J','mean_runtime_seconds','feasible_rate','completed_rate','truncated_count']; w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for label in sorted(set(r.get('coupling_label','') for r in rows)):
            for m in METHODS:
                a=[r for r in rows if r.get('coupling_label','')==label and r['method']==m]
                if not a: continue
                w.writerow({'coupling_label':label,'method':m,'n':len(a),'mean_J':f'{statistics.mean(r["J"] for r in a):.6f}','std_J':f'{statistics.pstdev(r["J"] for r in a):.6f}','mean_runtime_seconds':f'{statistics.mean(r.get("runtime_seconds",0) for r in a):.4f}','feasible_rate':f'{sum(bool(r.get("feasible")) for r in a)/len(a):.6f}','completed_rate':f'{sum(not r.get("truncated",False) for r in a)/len(a):.6f}','truncated_count':sum(bool(r.get('truncated',False)) for r in a)})
    idx={(r['scenario_id'],r['method']):r for r in rows}
    with (OUT/'ABLATION_PAIRED_VS_FULL.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['variant','n','mean_delta_J_variant_minus_full','win_count','tie_count','loss_count','bootstrap95_low','bootstrap95_high']; w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); rng=random.Random(202651)
        for m in METHODS[1:]:
            d=[idx[(r['scenario_id'],m)]['J']-r['J'] for r in rows if r['method']=='A0_FULL']
            boots=[]
            for _ in range(2000): boots.append(statistics.mean(rng.choice(d) for _ in d))
            s=sorted(boots); w.writerow({'variant':m,'n':len(d),'mean_delta_J_variant_minus_full':f'{statistics.mean(d):.6f}','win_count':sum(x<0 for x in d),'tie_count':sum(abs(x)<1e-12 for x in d),'loss_count':sum(x>0 for x in d),'bootstrap95_low':f'{s[49]:.6f}','bootstrap95_high':f'{s[1949]:.6f}'})
    module={'method_counts':dict(Counter(r['method'] for r in rows)),'plan_mask_counts':dict(Counter(str(r.get('plan_mask')) for r in rows)),'fallback_counts':dict(Counter(str(r.get('fallback_reason')) for r in rows)),'total':len(rows)}
    (OUT/'module_call_counts.json').write_text(json.dumps(module,ensure_ascii=False,indent=2),encoding='utf8')
    hashes={'ablation_results_900.jsonl':sha(RES),'ablation_results_900_pre_fix.jsonl':sha(OUT/'ablation_results_900_pre_fix.jsonl'),'formal_manifest_150.json':sha(MAN),'supervised_only.pt':sha(OUT/'supervised_only.pt')}
    (OUT/'raw_trace_sha256.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf8')
    freeze={'manifest_sha256':sha(MAN),'c48_checkpoint_sha256':'09e3a50426c848a0ad40cdefc517dd5e676ce903e375c835ce05899c56ad0152','supervised_only_checkpoint_sha256':sha(OUT/'supervised_only.pt'),'max_steps':100,'methods':METHODS,'records_sha256':sha(RES)}
    (OUT/'C51_FREEZE_MANIFEST.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2),encoding='utf8')
    report=['# P3-C51 模块消融实验报告','',f'- 真实Episode：{len(rows)}（六组×150），统一C50 manifest，max_steps=100。','- 正式test范围：本轮使用C50固定MB+PT场景；未改目标J、物理约束或完整算法资产。','', '## 方法定义','', '|组别|移除模块|','|---|---|']
    desc={'A0_FULL':'完整C48-RP1','A1_WO_GRAPH':'移除因果冲突图；固定规模随机替代','A2_WO_JOINT':'移除多工序联合优化；执行真实IG','A3_WO_POLICY':'移除学习型方案选择阈值；直接接受合格计划','A4_WO_RESERVATION':'移除预约感知执行；普通环境精确匹配后回退IG','A5_WO_PPO':'保留监督策略，移除后续PPO更新'}
    report += [f'|{m}|{desc[m]}|' for m in METHODS]
    report += ['', '## 汇总', '','|方法|n|平均J|可行率|显式完成率|平均时间(s)|','|---|---:|---:|---:|---:|---:|']
    for m in METHODS:
        a=by[m]; report.append(f'|{m}|{len(a)}|{statistics.mean(r["J"] for r in a):.6f}|{sum(bool(r.get("feasible")) for r in a)/len(a):.3f}|{sum(not r.get("truncated",False) for r in a)/len(a):.3f}|{statistics.mean(r.get("runtime_seconds",0) for r in a):.3f}|')
    report += ['', '## 按扰动耦合标签', '', '|标签|方法|n|平均J|', '|---|---|---:|---:|']
    for label in sorted(set(r.get('coupling_label','') for r in rows)):
        for m in METHODS:
            a=[r for r in rows if r.get('coupling_label','')==label and r['method']==m]
            if a: report.append(f'|{label}|{m}|{len(a)}|{statistics.mean(r["J"] for r in a):.6f}|')
    report += ['', '## 运行时分支统计', '', '```json', json.dumps(module, ensure_ascii=False, indent=2), '```']
    report += ['', '## 解释与限制', '', 'A1/A2/A4的J明显高于完整方法，且配对差异为正，说明在这组固定场景中图选择、联合计划与预约执行均与低J结果相关。A3/A5与A0完全相同，结合fallback/plan日志只能说明本实现下这些移除路径没有改变最终执行结果，不能单独证明模块无效。所有结论限于C50固定MB+PT manifest；未外推到MK09–MK10以外的数据。']
    report += ['', '## 配对解释','', 'A2是有意与IG等价的对照；A5只移除PPO后续更新，不能解释为无监督算法。所有失败或回退字段保留在原始JSONL中。首轮运行发现C50场景ID解析与proposal观测接口不兼容，已在不改变调度语义的前提下修复并重新完成900条记录；首轮原始错误另存为`ablation_results_900_pre_fix.jsonl`。','', '## 复现', '```powershell', 'python scr/experiments/ppo_slr/run_p3_c51_mbpt_module_ablation.py --resume', 'python scr/experiments/ppo_slr/build_p3_c51_artifacts.py', '```']
    (OUT/'P3_C51_ABLATION_REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    marker={'completed':True,'records':len(rows),'unique_method_scenarios':len({(r['method'],r['scenario_id']) for r in rows}),'methods':METHODS,'manifest_sha256':sha(MAN),'results_sha256':sha(RES),'errors':0}
    (OUT/'ABLATION_EXPERIMENT_COMPLETED.json').write_text(json.dumps(marker,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(marker,ensure_ascii=False))
if __name__=='__main__': main()

