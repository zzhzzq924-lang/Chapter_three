"""V2 operator scorer with legal-candidate masked mean/max pooling."""
from __future__ import annotations
import torch
from torch import nn
from greedy_residual_hierarchical_policy_network import GreedyResidualHierarchicalPolicyNetwork

class GreedyResidualHierarchicalPolicyNetworkV2(GreedyResidualHierarchicalPolicyNetwork):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.operator_candidate_encoder=nn.Sequential(nn.Linear(self.candidate_feature_dim,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU())
        self.operator_residual_head=nn.Sequential(nn.Linear(self.hidden_dim+ self.operator_feature_dim + 64,64),nn.ReLU(),nn.Linear(64,1))
        nn.init.zeros_(self.operator_residual_head[-1].weight); nn.init.zeros_(self.operator_residual_head[-1].bias)
    def _compute_operator_logits(self, global_embedding, operator_features, observation, residual_operator_mask):
        base=super()._compute_operator_logits(global_embedding,operator_features,observation,residual_operator_mask)
        pooled=[]
        for oid in range(operator_features.shape[0]):
            rows=observation.candidate_features_by_operator.get(oid,[]); mask=observation.residual_candidate_masks_by_operator.get(oid,[])
            if not rows or not any(mask): pooled.append(torch.zeros(64,device=global_embedding.device)); continue
            x=torch.tensor(rows,dtype=torch.float32,device=global_embedding.device); x=self._align_candidate_features(x); x=self.operator_candidate_encoder(x); m=torch.tensor(mask,dtype=torch.bool,device=x.device); x=x[m]
            pooled.append(torch.cat([x.mean(0),x.max(0).values],dim=0))
        pooled=torch.stack(pooled); g=global_embedding.unsqueeze(0).expand(operator_features.shape[0],-1); inp=torch.cat([g,operator_features,pooled],dim=1)
        return base + self.operator_residual_head(inp).squeeze(-1)

