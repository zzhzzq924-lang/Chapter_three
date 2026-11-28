"""C39 cyclic, grouped and parent-aware Operator/Candidate rank sampler."""
from __future__ import annotations
import random
from collections import Counter

class CyclicGroupedRankSampler:
    def __init__(self, pairs, metadata, seed, batch_size=32):
        self.pairs=list(pairs); self.metadata=list(metadata); self.batch_size=int(batch_size); self.rng=random.Random(int(seed)); self.sample_counts=Counter(); self.parent_sample_counts=Counter()
        self.pools={'positive_alt':[],'negative_alt':[],'candidate_alt':[],'other':[]}
        for i,m in enumerate(self.metadata):
            if float(m.get('best_J',1e9)) >= float(m.get('worst_J',1e9))-1e-9: continue
            best,worst=m.get('best_action_type'),m.get('worst_action_type')
            if best=='ALT_MACHINE_INSERT' and worst=='LOCAL_REINSERT': self.pools['positive_alt'].append(i)
            elif best=='LOCAL_REINSERT' and worst=='ALT_MACHINE_INSERT': self.pools['negative_alt'].append(i)
            elif best=='ALT_MACHINE_INSERT' and worst=='ALT_MACHINE_INSERT' and m.get('best_candidate_id')!=m.get('worst_candidate_id'): self.pools['candidate_alt'].append(i)
            else: self.pools['other'].append(i)
        self.cursors={k:0 for k in self.pools}; self.orders={k:list(v) for k,v in self.pools.items()}
        for v in self.orders.values(): self.rng.shuffle(v)
        self.update_index=0

    def _take(self, name, quota, used_parents):
        out=[]; order=self.orders[name]
        if not order or quota<=0: return out
        tries=0
        while len(out)<quota and tries<max(len(order)*2, quota*2):
            idx=order[self.cursors[name] % len(order)]; self.cursors[name]=(self.cursors[name]+1)%len(order); tries+=1
            parent=self.metadata[idx].get('scenario_id')
            if parent in used_parents and len(order)>len(out)+1: continue
            out.append(idx); used_parents.add(parent); self.sample_counts[idx]+=1; self.parent_sample_counts[parent]+=1
        return out

    def next_batch(self, batch_size=None):
        n=min(int(batch_size or self.batch_size),len(self.pairs)); used=set(); indices=[]
        quotas=[('positive_alt',12),('negative_alt',12),('candidate_alt',8)]
        for name,q in quotas: indices.extend(self._take(name,min(q,n-len(indices)),used))
        if len(indices)<n:
            for name in ('positive_alt','negative_alt','candidate_alt','other'):
                while len(indices)<n and self.orders[name]:
                    idx=self.orders[name][self.cursors[name]%len(self.orders[name])]; self.cursors[name]=(self.cursors[name]+1)%len(self.orders[name])
                    if idx not in indices: indices.append(idx); self.sample_counts[idx]+=1; self.parent_sample_counts[self.metadata[idx].get('scenario_id')]+=1
        self.update_index+=1
        return [self.pairs[i] for i in indices[:n]], {'update':self.update_index,'sample_ids':indices[:n],'parent_ids':[self.metadata[i].get('scenario_id') for i in indices[:n]],'positive_alt_count':sum(i in self.pools['positive_alt'] for i in indices),'negative_alt_count':sum(i in self.pools['negative_alt'] for i in indices),'candidate_alt_count':sum(i in self.pools['candidate_alt'] for i in indices),'unique_parent_count':len(set(self.metadata[i].get('scenario_id') for i in indices))}

