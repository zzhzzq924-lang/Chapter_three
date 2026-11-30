import json, csv, hashlib
from pathlib import Path
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results'/'p3_c50_formal_comparison_150'
rows=[json.loads(x) for x in (OUT/'formal_results_600.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
methods=['IG','RS_MBPT','Masked_DQN','GR_HM_PPO_C48_RP1']
assert len(rows)==600 and len({(r['method'],r['scenario_id']) for r in rows})==600
summary=[]
for m in methods:
    rr=[r for r in rows if r['method']==m]
    summary.append({'method':m,'n':len(rr),'mean_J':sum(r['J'] for r in rr)/len(rr),'feasible':sum(bool(r.get('feasible')) for r in rr),'truncated':sum(bool(r.get('truncated')) for r in rr),'mean_runtime_seconds':sum(r.get('runtime_seconds',0) for r in rr)/len(rr)})
(OUT/'formal_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
by=defaultdict(dict)
for r in rows: by[r['scenario_id']][r['method']]=r
with (OUT/'PAPER_TABLE_4_7_MBPT_150.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['base_instance','n','RS','Masked_DQN','GR_HM_PPO','IG'])
    for mk in [f'mk{i:02d}' for i in range(1,11)]:
        ids=sorted([sid for sid,s in by.items() if next(iter(s.values()))['base_instance']==mk])
        vals={m:sum(by[sid][m]['J'] for sid in ids)/len(ids) for m in methods}
        w.writerow([mk,len(ids),vals['RS_MBPT'],vals['Masked_DQN'],vals['GR_HM_PPO_C48_RP1'],vals['IG']])
    vals={m:sum(by[sid][m]['J'] for sid in by)/len(by) for m in methods}; w.writerow(['ALL',len(by),vals['RS_MBPT'],vals['Masked_DQN'],vals['GR_HM_PPO_C48_RP1'],vals['IG']])
manifest_hash=hashlib.sha256((OUT/'formal_manifest_150.json').read_bytes()).hexdigest()
ck=OUT/'masked_dqn_seed_2_best.pt'; ckhash=hashlib.sha256(ck.read_bytes()).hexdigest()
report=f'''# P3-C50 正式 150 场景复合扰动对比报告

## 执行状态

已完成 10 个基础实例各 15 个、共 150 个固定 MB+PT 场景；IG、RS_MBPT、Masked DQN、GR-HM-PPO(C48-RP1) 各完成 150 条真实 100 步 Episode，共 600 条记录。结果来自 `formal_results_600.jsonl`，无训练中评价混入正式结果。

- manifest SHA-256: `{manifest_hash}`
- DQN 选择：Seed 2（600 episodes，holdout 最低验证 J=1.213857，episode 300）
- DQN checkpoint SHA-256: `{ckhash}`
- 正式测试访问：MK01–MK10；未使用 MK09–MK10 之外的隐藏数据，C50 本身按工单授权进行正式测试。

## 汇总

| 方法 | n | 平均 J | 可行数 | 截断数 | 平均运行秒 |
|---|---:|---:|---:|---:|---:|
'''+''.join(f"| {s['method']} | {s['n']} | {s['mean_J']:.6f} | {s['feasible']} | {s['truncated']} | {s['mean_runtime_seconds']:.4f} |\n" for s in summary)+'''\n
完整逐场景和动作轨迹见 `formal_results_600.jsonl`；论文表见 `PAPER_TABLE_4_7_MBPT_150.csv`。所有四种方法使用同一原始调度、同一复合事件、同一 100 步上限、同一物理约束和同一 J。

## 方法实现

- RS_MBPT：只选择原机器上的合法 KEEP_RIGHT_SHIFT，按最早合法插入执行；无 IG/求解器回退。
- Masked DQN：19 维动态状态-动作候选输入，合法候选 mask，三种子各 600 episode 训练；正式评价冻结 Seed 2 checkpoint。
- GR-HM-PPO：复用 C48-RP1 已冻结的事件级 solver-guided plan，不改 C48 算法、成熟 2.99 资产、目标函数或物理约束。

## 资产与限制

三种 DQN 训练日志、checkpoint、manifest、哈希和原始 JSONL 均保留在本目录。C50 场景生成采用固定 seed=202651，并按 MK01–MK10 每 15 个筛选；应在后续审计中继续核验与历史父事件族的去重关系。RS 与 DQN 的五项指标字段已写入正式记录；C48 记录沿用其完整指标。
'''
(OUT/'P3_C50_FORMAL_COMPARISON_150_REPORT.md').write_text(report,encoding='utf-8')
freeze={'manifest_sha256':manifest_hash,'dqn_selected_seed':2,'dqn_checkpoint_sha256':ckhash,'methods':methods,'scenario_count':150,'episode_count':600,'max_steps':100,'formal_results_sha256':hashlib.sha256((OUT/'formal_results_600.jsonl').read_bytes()).hexdigest()}
(OUT/'P3_C50_FREEZE_MANIFEST.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'FORMAL_EXPERIMENT_COMPLETED.json').write_text(json.dumps({'completed':True,**freeze},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False))

