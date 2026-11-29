import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/p3_c45_mbpt_joint_search'
def test_twenty_records_and_no_formal_test():
 rows=[json.loads(x) for x in (OUT/'episode_results.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
 assert len(rows)==20 and {x['model'] for x in rows}=={'IG','C45_JOINT'}
 assert all(x['formal_test_accessed'] is False for x in rows)
def test_joint_records_feasible():
 rows=[json.loads(x) for x in (OUT/'episode_results.jsonl').read_text(encoding='utf8').splitlines() if x.strip() and json.loads(x)['model']=='C45_JOINT']
 assert all(x['feasible'] and not x['truncated'] for x in rows)

