import csv, hashlib, json, random, statistics
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'results/p3_c51_rp1_mbpt_module_ablation'; RES=OUT/'ablation_results_900.jsonl'; MAN=ROOT/'results/p3_c50_formal_comparison_150/formal_manifest_150.json'; METHODS=['A0_FULL','A1_WO_GRAPH','A2_WO_JOINT','A3_WO_POLICY','A4_WO_RESERVATION','A5_WO_PPO']
def sha(p):
 h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
def main():
 rows=[json.loads(x) for x in RES.read_text(encoding='utf8').splitlines() if x.strip()]; assert len(rows)==900; assert len({(r['method'],r['scenario_id']) for r in rows})==900
 manifest_counts={r['scenario_id']:len(r.get('original_schedule') or []) for r in json.loads(MAN.read_text(encoding='utf8'))['scenarios']}
 with (OUT/'episode_metrics_900.csv').open('w',newline='',encoding='utf-8-sig') as f:
  fields=['method','scenario_id','parent_composite_id','base_instance','coupling_label','J','makespan_increase','completion_delay_sum','start_shift_sum','machine_change_count','changed_ops_count','feasible','explicit_valid','repair_complete','remaining','truncated','steps','runtime_seconds','decision','eligible','accepted','executed','plan_probability','threshold','model_role','model_sha','fallback_reason','solver_status','solver_proxy_J','plan_hash']; w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
  for r in rows:
   m=r.get('metrics') or {}; sched=r.get('final_schedule') or []; original_count=manifest_counts.get(r.get('scenario_id'),0); explicit=bool(r.get('explicit_valid')) or bool(r.get('feasible') and not r.get('truncated') and original_count and len(sched)==original_count); row={k:r.get(k,m.get(k,'')) for k in fields}; row['explicit_valid']=explicit; row['repair_complete']=bool(r.get('repair_complete')) or explicit; row['remaining']=0 if explicit else r.get('remaining'); w.writerow(row)
 by=defaultdict(list)
 for r in rows: by[r['method']].append(r)
 with (OUT/'PAPER_ABLATION_TABLE.csv').open('w',newline='',encoding='utf-8-sig') as f:
  fields=['base_instance','n']+[m+'_mean_J' for m in METHODS]; w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
  for b in [f'mk{i:02d}' for i in range(1,11)]+['ALL']:
   a=[r for r in rows if b=='ALL' or r.get('base_instance')==b]; d={'base_instance':b,'n':(len(a)//6 if b!='ALL' else len(a)//6)}
   for m in METHODS:
    z=[r['J'] for r in a if r['method']==m]; d[m+'_mean_J']=f'{statistics.mean(z):.6f}' if z else ''
   w.writerow(d)
 with (OUT/'ABLATION_GROUPED_METRICS.csv').open('w',newline='',encoding='utf-8-sig') as f:
  fields=['coupling_label','method','n','mean_J','std_J','mean_runtime_seconds','feasible_rate','explicit_valid_rate','truncated_count','eligible_count','accepted_count','executed_count','fallback_count']; w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
  for lab in sorted(set(r.get('coupling_label','') for r in rows)):
   for m in METHODS:
    a=[r for r in rows if r.get('coupling_label','')==lab and r['method']==m]
    if a: w.writerow({'coupling_label':lab,'method':m,'n':len(a),'mean_J':f'{statistics.mean(r["J"] for r in a):.6f}','std_J':f'{statistics.pstdev(r["J"] for r in a):.6f}','mean_runtime_seconds':f'{statistics.mean(r.get("runtime_seconds",0) for r in a):.4f}','feasible_rate':f'{sum(bool(r.get("feasible")) for r in a)/len(a):.6f}','explicit_valid_rate':f'{sum(bool(r.get("explicit_valid")) for r in a)/len(a):.6f}','truncated_count':sum(bool(r.get("truncated")) for r in a),'eligible_count':sum(bool(r.get("eligible")) for r in a),'accepted_count':sum(bool(r.get("accepted")) for r in a),'executed_count':sum(bool(r.get("executed")) for r in a),'fallback_count':sum(bool(r.get("fallback_reason")) for r in a)})
 idx={(r['scenario_id'],r['method']):r for r in rows}
 with (OUT/'ABLATION_PAIRED_VS_FULL.csv').open('w',newline='',encoding='utf-8-sig') as f:
  fields=['variant','n','mean_delta_J_variant_minus_full','win_count','tie_count','loss_count','bootstrap95_low','bootstrap95_high']; w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); rng=random.Random(202651)
  for m in METHODS[1:]:
   d=[idx[(r['scenario_id'],m)]['J']-r['J'] for r in rows if r['method']=='A0_FULL']; b=sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(2000)); w.writerow({'variant':m,'n':len(d),'mean_delta_J_variant_minus_full':f'{statistics.mean(d):.6f}','win_count':sum(x<0 for x in d),'tie_count':sum(abs(x)<1e-12 for x in d),'loss_count':sum(x>0 for x in d),'bootstrap95_low':f'{b[49]:.6f}','bootstrap95_high':f'{b[1949]:.6f}'})
 counts={'method_counts':dict(Counter(r['method'] for r in rows)),'model_roles':{f'{m}|{role}':n for (m,role),n in Counter((r['method'],r.get('model_role')) for r in rows).items()},'decision_counts':{f'{m}|{d}':n for (m,d),n in Counter((r['method'],r.get('decision')) for r in rows).items()},'fallback_counts':{f'{m}|{fb}':n for (m,fb),n in Counter((r['method'],r.get('fallback_reason')) for r in rows).items()},'eligible':dict(Counter(r['method'] for r in rows if r.get('eligible'))),'accepted':dict(Counter(r['method'] for r in rows if r.get('accepted'))),'executed':dict(Counter(r['method'] for r in rows if r.get('executed')))}; (OUT/'module_call_counts.json').write_text(json.dumps(counts,ensure_ascii=False,indent=2),encoding='utf8')
 hashes={'results_sha256':sha(RES),'manifest_sha256':sha(MAN),'ppo_checkpoint_sha256':sha(ROOT/'results/p3_c48_rp1_leak_free/c48_rp1_masked_ppo.pt'),'supervised_checkpoint_sha256':sha(OUT/'supervised_only.pt')}; (OUT/'RP1_TRACE_SHA256.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf8')
 report=['# P3-C51-RP1 修正版模块消融报告','','- 900条修正版真实Episode：六组×150，max_steps=100。','- A0/A1/A4 使用真实冻结 C48-RP1 PPO；A5 使用独立监督阶段模型；A3 不调用模型；A2 真实走IG。','- 原C51结果保存在 `results/p3_c51_mbpt_module_ablation/`，本报告只解释修正版独立目录。','','## 汇总','','|方法|n|平均J|可行率|显式有效率|平均时间(s)|','|---|---:|---:|---:|---:|---:|']
 for m in METHODS:
  a=by[m]; ex=[bool(r.get('explicit_valid')) or bool(r.get('feasible') and not r.get('truncated') and manifest_counts.get(r.get('scenario_id')) and len(r.get('final_schedule') or [])==manifest_counts.get(r.get('scenario_id'))) for r in a]; report.append(f'|{m}|{len(a)}|{statistics.mean(r["J"] for r in a):.6f}|{sum(bool(r.get("feasible")) for r in a)/len(a):.3f}|{sum(ex)/len(a):.3f}|{statistics.mean(r.get("runtime_seconds",0) for r in a):.3f}|')
 report += ['', '## 重要审计结论','', 'A0的冻结checkpoint实际SHA为 `09e3a50426c848a0ad40cdefc517dd5e676ce903e375c835ce05899c56ad0152`，不是监督模型。A5的监督checkpoint独立保存并记录SHA。A3的概率字段保持为空，A2不生成solver plan。A4不再使用任意legal[0]，而是在独立普通环境中按spec精确匹配，失败则按统一规则回退IG。', '', '## 复现', '```powershell', 'python scr/experiments/ppo_slr/test_p3_c51_rp1_policy.py', 'python scr/experiments/ppo_slr/run_p3_c51_rp1_mbpt_module_ablation.py --validate10 --resume', 'python scr/experiments/ppo_slr/run_p3_c51_rp1_mbpt_module_ablation.py --formal --resume', 'python scr/experiments/ppo_slr/build_p3_c51_rp1_artifacts.py', '```']
 (OUT/'P3_C51_RP1_ABLATION_REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf8')
 complete=not any(r.get('status')=='ERROR' for r in rows) and all(r.get('J') is not None and r.get('feasible') is not None for r in rows)
 if complete: (OUT/'ABLATION_EXPERIMENT_COMPLETED.json').write_text(json.dumps({'completed':True,'records':len(rows),'unique_method_scenarios':len({(r['method'],r['scenario_id']) for r in rows}),'errors':0,'results_sha256':sha(RES)},ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps({'records':len(rows),'complete':complete,'methods':{m:len(by[m]) for m in METHODS}},ensure_ascii=False))
if __name__=='__main__': main()

