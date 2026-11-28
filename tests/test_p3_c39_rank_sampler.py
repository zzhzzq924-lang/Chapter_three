import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'scr/experiments/ppo_slr'))
from operator_rank_sampler import CyclicGroupedRankSampler
def _data():
 pairs=[]; meta=[]
 for i in range(60):
  typ=('ALT_MACHINE_INSERT','LOCAL_REINSERT') if i%3==0 else (('LOCAL_REINSERT','ALT_MACHINE_INSERT') if i%3==1 else ('ALT_MACHINE_INSERT','ALT_MACHINE_INSERT'))
  pairs.append((None,0,0,1 if typ[0]!=typ[1] else 0,1,1.0)); meta.append({'scenario_id':f'mk{1+i%6}_e{i%20}','best_action_type':typ[0],'worst_action_type':typ[1],'best_J':0.0,'worst_J':1.0,'best_candidate_id':0,'worst_candidate_id':1})
 return pairs,meta
def test_sampler_rotates_and_reproduces():
 p,m=_data(); a=CyclicGroupedRankSampler(p,m,1000003); b=CyclicGroupedRankSampler(p,m,1000003); seq=[]
 for _ in range(100): seq.append(a.next_batch(32)[1]['sample_ids'])
 seq2=[b.next_batch(32)[1]['sample_ids'] for _ in range(100)]
 assert seq==seq2; assert len({tuple(x) for x in seq})>1; assert sum(a.sample_counts.values())>0

