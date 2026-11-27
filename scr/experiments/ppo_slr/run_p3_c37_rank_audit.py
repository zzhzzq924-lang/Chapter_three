"""Audit existing C36 ranking metadata without recollecting candidates."""
import json, collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
def main():
    p=ROOT/'results/p3_c36_effective_alt_training/rank_pairs_meta.json'; rows=json.loads(p.read_text(encoding='utf-8'))
    labels=collections.Counter((r.get('best_label'),r.get('worst_label')) for r in rows)
    parents=collections.Counter(r['scenario_id'] for r in rows)
    mk=collections.Counter(r['scenario_id'].split('_')[0] for r in rows)
    best=collections.Counter(r.get('best_label') for r in rows); worst=collections.Counter(r.get('worst_label') for r in rows)
    beneficial_parents=sorted(k for k,v in parents.items() if any(r['scenario_id']==k and r.get('best_label')=='beneficial' for r in rows))
    result={'pair_count':len(rows),'label_pair_counts':{'%s|%s'%k:v for k,v in labels.items()},'best_label_counts':dict(best),'worst_label_counts':dict(worst),'parent_event_count':len(parents),'parent_pair_counts':dict(parents),'mk_counts':dict(mk),'beneficial_parent_count':len(beneficial_parents),'beneficial_parent_ids':beneficial_parents,'operator_attribution_available':False,'operator_attribution_reason':'rank_pairs_meta.json stores labels and phase but not best/worst operator IDs; no candidate recollection was performed. ALT/LOCAL-specific counts therefore remain an explicit artifact gap.','formal_test_accessed':False}
    out=ROOT/'results/p3_c37_context_copy_and_reward_safety'; out.mkdir(parents=True,exist_ok=True); (out/'rank_quality_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__': main()

