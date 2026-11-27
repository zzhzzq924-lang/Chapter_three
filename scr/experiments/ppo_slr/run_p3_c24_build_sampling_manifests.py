"""Build reproducible A/B event-level sampling manifests without dev leakage."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; src=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/manifests_v2/p3_c16_train_150_manifest.json'; out=ROOT/'results/p3_c24_training_coverage'; out.mkdir(parents=True,exist_ok=True)
rows=json.loads(src.read_text(encoding='utf-8'))['scenarios'];
def mode(r): return r.get('scenario_mode','unknown')
def make(name, scheme):
 out_rows=[]
 for i,r in enumerate(rows):
  m=mode(r); w=1.0
  if scheme=='B': w={'MB-only':1.0,'MB+PT':1.25,'PT-only':0.75}.get(m,1.0)
  out_rows.append({'event_index':i,'scenario_id':r['scenario_id'],'base_instance':r.get('base_instance'),'scenario_mode':m,'parent_event_id':r.get('event_id',r['scenario_id']),'sampling_weight':w,'weight_basis':'fixed_train_mode_stratum_only','beneficial_alt_evidence':False,'dev_label_used':False})
 payload={'schema':'p3_c24_event_sampling_manifest_v1','scheme':name,'source_manifest':str(src),'event_count':len(out_rows),'formal_test_accessed':False,'max_repair_steps':80,'beneficial_alt_evidence_available':False,'sampling_enabled_for_training':False,'rows':out_rows}
 (out/f'p3_c24_{name}_sampling_manifest.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
make('A_original','A'); make('B_stratified_alt_coverage','B')

