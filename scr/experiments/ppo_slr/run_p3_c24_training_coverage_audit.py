"""Read-only MK01-MK06 event/operator coverage audit for P3-C24."""
from __future__ import annotations
import json, sys, time
from collections import Counter
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from greedy_residual_observation import build_greedy_residual_observation_from_env
from run_p3_c11_v1_preservation import env, scenario
from run_p3_c14_mature_restoration import load_complete_policy, sha256_file
DEV=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/manifests_v2/p3_c16_train_150_manifest.json'; CONFIG=ROOT/'configs/gr_hm_ppo_complete_training_matrix.json'; ACTOR=ROOT/'results/p3_c16_150_event_full_gr_hm_ppo/actor_training_600/seed_0/checkpoints/policy_update_600.pt'; OUT=ROOT/'results/p3_c24_training_coverage'
CAP=80
def main():
 rows=json.loads(DEV.read_text(encoding='utf-8'))['scenarios']; OUT.mkdir(parents=True,exist_ok=True); done=OUT/'event_rows.jsonl'; done.unlink(missing_ok=True)
 probe=build_greedy_residual_observation_from_env(env(scenario(rows[0]),max_repair_steps=CAP)); p,*_=load_complete_policy(0,probe,json.loads(CONFIG.read_text(encoding='utf-8'))); p.load_state_dict(torch.load(ACTOR,map_location='cpu',weights_only=False)['policy_state_dict'],strict=True); p.eval(); started=time.perf_counter()
 for n,row in enumerate(rows,1):
  e=env(scenario(row),max_repair_steps=CAP); states=0; counts=Counter(); actor_counts=Counter(); alt_probs=[]; trace=[]
  while not e.done and e.step_count<CAP:
   o=build_greedy_residual_observation_from_env(e); acts=e.get_candidate_actions(); mask=e.get_action_mask(); types=[str(getattr(a,'action_type','')) for a in acts]; counts.update(types); valid=[i for i,v in enumerate(mask) if int(v)]; d=p.forward_observation(o,deterministic=True,forced_gate_id=1 if any(o.residual_flat_action_mask) else None); ai=int(d.flat_action_index); actor_counts[str(getattr(acts[ai],'action_type','')) if 0<=ai<len(acts) else 'illegal']+=1; alt_probs.append(float(d.operator_probs[1]) if len(d.operator_probs)>1 else 0.0); trace.append({'step':e.step_count,'candidate_types':types,'legal_count':len(valid),'actor_action_type':str(getattr(acts[ai],'action_type','')) if 0<=ai<len(acts) else 'illegal','alt_operator_prob':alt_probs[-1]}); e.step(int(o.greedy_flat_action_index)); states+=1
  f=e.final_result(); rec={'scenario_id':row['scenario_id'],'scenario_mode':row.get('scenario_mode'),'base_instance':row.get('base_instance'),'states':states,'generated':dict(counts),'actor_selected':dict(actor_counts),'mean_alt_operator_prob':sum(alt_probs)/max(len(alt_probs),1),'max_alt_operator_prob':max(alt_probs) if alt_probs else 0.0,'truncated':bool(f.get('truncated')),'feasible':bool(f.get('feasible')),'final_J':f.get('final_J'),'event_hash':row.get('event_hash',''),'trace':trace}; done.open('a',encoding='utf-8').write(json.dumps(rec,ensure_ascii=False)+'\n'); print(f"[p3-c24] {n}/{len(rows)} {row['scenario_id']}",flush=True)
 records=[json.loads(x) for x in done.read_text(encoding='utf-8').splitlines() if x.strip()]; summary={'schema':'p3_c24_training_coverage_v1','formal_test_accessed':False,'max_repair_steps':CAP,'actor_sha256':sha256_file(ACTOR),'events':len(records),'states':sum(x['states'] for x in records),'generated':dict(Counter(k for x in records for k,v in x['generated'].items() for _ in range(v))),'actor_selected':dict(Counter(k for x in records for k,v in x['actor_selected'].items() for _ in range(v))),'events_with_alt':sum('ALT_MACHINE_INSERT' in x['generated'] for x in records),'events_with_mbpt':sum(x['scenario_mode']=='MB+PT' for x in records),'truncated_events':sum(x['truncated'] for x in records),'feasible_rate':sum(x['feasible'] for x in records)/max(len(records),1),'elapsed_seconds':time.perf_counter()-started}; (OUT/'coverage_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()

