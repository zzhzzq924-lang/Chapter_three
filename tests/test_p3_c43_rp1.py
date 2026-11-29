import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/p3_c43_rp1_mbpt_expansion'
def test_multistage_and_family_split():
 rows=[json.loads(x) for x in (OUT/'state_manifest.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
 assert 800<=len(rows)<=1300 and all(int(x['state_step'])>0 for x in rows)
 s=json.loads((OUT/'family_split.json').read_text(encoding='utf-8'));assert not set(s['train_families'])&set(s['validation_families'])
def test_gold_plan_complete_unique():
 p=[json.loads(x) for x in (OUT/'gold_plan.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()];g=json.loads((OUT/'gold_audit.json').read_text(encoding='utf-8'))
 assert len(p)==720 and len({x['gold_id'] for x in p})==720 and g['attempted']==g['planned']==g['comparable']==720
 assert {x['base_instance'] for x in p}=={'mk01','mk02','mk03','mk04','mk05','mk06'}
def test_shared_eval_and_checkpoints():
 t=json.loads((OUT/'training_summary_rp1.json').read_text(encoding='utf-8'));assert len({x['val_states'] for x in t['groups']})==1
 for n in ('D0','D1','D2'): assert (OUT/'checkpoints'/f'{n}_best.pt').exists()
 d=json.loads((OUT/'dev_rp1_summary_100.json').read_text(encoding='utf-8'));assert d['records']==50 and d['formal_test_accessed'] is False

