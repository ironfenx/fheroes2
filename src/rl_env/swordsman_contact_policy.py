"""Learned contact actor, initialized from the source; all legal actions remain."""
import copy
import math

import torch

from supervised_policy import SupervisedCandidateNetworks,SupervisedCandidatePolicy


class SwordsmanContactNetworks(SupervisedCandidateNetworks):
    def __init__(self):
        super().__init__()
        self.contact_context=copy.deepcopy(self.context_net)
        self.contact_scorer=copy.deepcopy(self.scorer)

    @staticmethod
    def scope(context,rows):
        # Observable narrow two-stack swordsman mechanics, no scene/dummy flag.
        eligible=torch.ones(len(context),dtype=torch.bool,device=context.device)
        for offset in (0,60):
            for index,value in ((8,math.log1p(25)/math.log1p(10000)),(17,4/30),(19,7/100),(20,9/100)):
                eligible &= (context[:,offset+index]-value).abs()<1e-6
            eligible &= (context[:,[offset+12,offset+14,offset+15]].abs()<1e-6).all(1)  # narrow, walking, melee
        eligible &= (context[:,4]-context[:,64]).abs()<1e-6
        eligible &= (context[:,101]-1/40).abs()<1e-6
        eligible &= (context[:,102]-1/40).abs()<1e-6
        contact=((rows[:,:,3]>0)&(rows[:,:,8]==0)&(rows[:,:,0]>0)).any(1)
        return eligible&contact

    def score(self,context,rows):
        def actor(ctx_net,scorer,c,r):
            latent=ctx_net(c)[:,None,:].expand(-1,r.shape[1],-1)
            present=r[:,:,0]>0
            result=r.new_zeros(r.shape[:2])
            result[present]=scorer(torch.cat([latent[present],r[present]],dim=1)).squeeze(-1)
            return result
        scores=actor(self.context_net,self.scorer,context,rows)
        selected=self.scope(context,rows)
        if selected.any():
            contact_scores=actor(self.contact_context,self.contact_scorer,context,rows)
            scores=torch.where(selected[:,None],contact_scores,scores)
        return scores

    def forward(self,obs):
        context,rows=self.features(obs)
        return self.score(context,rows),self.critic(context)


class SwordsmanContactPolicy(SupervisedCandidatePolicy):
    network_class=SwordsmanContactNetworks

    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        for n,p in self.named_parameters():
            p.requires_grad_('contact_context' in n or 'contact_scorer' in n or 'critic' in n or n.startswith('value_net.'))
        self.optimizer=self.optimizer_class([p for p in self.parameters() if p.requires_grad],
            lr=lr_schedule(1),**self.optimizer_kwargs)


def migrate(model):
    assert type(model.policy) is SupervisedCandidatePolicy
    original=model.policy
    args=original._get_constructor_parameters(); args['lr_schedule']=model.lr_schedule
    policy=SwordsmanContactPolicy(**args).to(model.device)
    missing,unexpected=policy.load_state_dict(original.state_dict(),strict=False)
    assert not unexpected and missing and all('contact_' in n for n in missing)
    policy.mlp_extractor.contact_context.load_state_dict(original.mlp_extractor.context_net.state_dict())
    policy.mlp_extractor.contact_scorer.load_state_dict(original.mlp_extractor.scorer.state_dict())
    model.policy=policy; model.policy_class=SwordsmanContactPolicy
