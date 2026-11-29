import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/p3_c44_full_candidate_oracle'
def test_full_trajectory_and_plan():
 s=[json.loads(x) for x in (OUT/'state_manifest.jsonl').read_text(encoding='utf8').splitlines() if x.strip()];p=[json.loads(x) for x in (OUT/'candidate_plan.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
 assert len(s)==227 and any(int(x['step'])==0 for x in s) and len(p)==81
 assert len({x['plan_key'] for x in p})==len(p)
def test_all_candidate_results_and_density():
 a=json.loads((OUT/'candidate_audit.json').read_text(encoding='utf8'));assert a['planned']==a['attempted']==a['comparable']==81 and a['remaining']==0
 assert a['positive']==4 and a['by_coupling']['composite-coupled']['positive']==0
def test_no_formal_test():
 for p in (OUT/'candidate_audit.json',OUT/'collection_audit.json'):
  assert json.loads(p.read_text(encoding='utf8'))['formal_test_accessed'] is False

