import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/p3_c43_mbpt_data_expansion'
def test_manifest_counts_and_no_formal_test():
    m=json.loads((OUT/'expanded_mbpt_manifest.json').read_text(encoding='utf-8')); meta=m['metadata']
    assert meta['actual_parent_families']==72 and meta['actual_scenarios']==216
    assert meta['formal_test_accessed'] is False
    assert all('mk09' not in x['scenario_id'].lower() and 'mk10' not in x['scenario_id'].lower() for x in m['scenarios'])
def test_family_split():
    s=json.loads((OUT/'expanded_family_split.json').read_text(encoding='utf-8'))
    assert not set(s['train_families']) & set(s['validation_families'])
    assert len(s['train_families'])==54 and len(s['validation_families'])==18
def test_gold_and_checkpoints():
    a=json.loads((OUT/'expanded_gold_audit.json').read_text(encoding='utf-8'))
    assert a['planned']==a['comparable'] and a['planned']>=100
    for n in ('D0','D1','D2'): assert (OUT/'checkpoints'/f'{n}_best.pt').exists()

