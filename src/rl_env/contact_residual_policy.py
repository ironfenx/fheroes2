"""Learn contact corrections from observations while preserving the foundation.

No exchange values, teacher labels or scenario flags enter inference. The
residual only changes SKIP/ATTACK scores when a stationary attack is legal;
MOVE and every non-contact score retain the frozen foundation's values.
"""
import torch
from torch import nn

from supervised_policy import SupervisedCandidateNetworks, SupervisedCandidatePolicy


class ContactResidualNetworks(SupervisedCandidateNetworks):
    def __init__(self):
        super().__init__()
        self.contact_scorer=nn.Sequential(nn.Linear(185,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

    @staticmethod
    def contact_rows(rows):
        contact=((rows[:,:,3]>0)&(rows[:,:,8]==0)).any(1)
        return contact[:,None]&((rows[:,:,1]>0)|(rows[:,:,3]>0))

    def score_candidates(self,context,rows):
        latent=self.context_net(context)[:,None,:].expand(-1,rows.shape[1],-1)
        present=rows[:,:,0]>0
        scores=rows.new_zeros(rows.shape[:2])
        scores[present]=self.scorer(torch.cat([latent[present],rows[present]],1)).squeeze(-1)
        selected=self.contact_rows(rows)
        if selected.any():
            inputs=torch.cat([context[:,None,:].expand(-1,rows.shape[1],-1)[selected],rows[selected]],1)
            scores[selected]=scores[selected]+self.contact_scorer(inputs).squeeze(-1)
        return scores

    def forward(self,obs):
        context,rows=self.features(obs)
        return self.score_candidates(context,rows),self.critic(context)


class ContactResidualPolicy(SupervisedCandidatePolicy):
    network_class=ContactResidualNetworks

    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        nn.init.zeros_(self.mlp_extractor.contact_scorer[-1].weight)
        nn.init.zeros_(self.mlp_extractor.contact_scorer[-1].bias)
        for name,p in self.named_parameters():
            p.requires_grad_(name.startswith('mlp_extractor.contact_scorer.'))


def migrate(model):
    if type(model.policy) is not SupervisedCandidatePolicy:
        raise ValueError('Expected an unmodified supervised foundation')
    original=model.policy
    args=original._get_constructor_parameters(); args['lr_schedule']=model.lr_schedule
    policy=ContactResidualPolicy(**args).to(model.device)
    missing,unexpected=policy.load_state_dict(original.state_dict(),strict=False)
    assert not unexpected and missing and all(n.startswith('mlp_extractor.contact_scorer.') for n in missing)
    model.policy=policy; model.policy_class=ContactResidualPolicy


def cached_logits(policy,data,index):
    rows=data['rows'][index]
    scores=policy.mlp_extractor.score_candidates(data['context'][index],rows)
    valid=torch.arange(rows.shape[1],device=rows.device)[None,:]<data['count'][index,None]
    return scores.masked_fill(~valid,-1e8)
