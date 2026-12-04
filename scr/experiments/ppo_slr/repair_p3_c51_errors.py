import json, shutil
from pathlib import Path
OUT=Path(__file__).resolve().parents[3]/'results'/'p3_c51_mbpt_module_ablation'
p=OUT/'ablation_results_900.jsonl'; shutil.copy2(p,OUT/'ablation_results_900_pre_fix.jsonl')
rows=[json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
keep=[r for r in rows if r.get('method')=='A2_WO_JOINT' or r.get('status')!='ERROR']
p.write_text('\n'.join(json.dumps(r,ensure_ascii=False,default=str) for r in keep)+'\n',encoding='utf8'); print('kept',len(keep),'removed',len(rows)-len(keep))

