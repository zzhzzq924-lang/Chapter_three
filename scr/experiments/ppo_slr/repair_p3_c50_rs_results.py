import json, shutil
from pathlib import Path
OUT=Path(__file__).resolve().parents[3]/'results'/'p3_c50_formal_comparison_150'
p=OUT/'formal_results_600.jsonl'; b=OUT/'formal_results_600_pre_rs_fix.jsonl'; shutil.copy2(p,b)
rows=[json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
keep=[r for r in rows if r.get('method')!='RS_MBPT']
p.write_text('\n'.join(json.dumps(r,ensure_ascii=False,default=str) for r in keep)+'\n',encoding='utf-8')
print('removed',len(rows)-len(keep),'RS error rows; backup',b)

