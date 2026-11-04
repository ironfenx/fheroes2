"""Optional PPO scorer bypass; zero output preserves the inherited policy."""
import copy

import torch
from torch import nn

from candidate_policy import CandidateActorCriticPolicy, CandidateNetworks


class ResidualCandidateNetworks(CandidateNetworks):
    def __init__(self):
        super().__init__()
        self.score_residual = nn.Sequential(nn.Linear(100, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, obs):
        context, rows = self.features(obs)
        latent = self.context_net(context)[:, None, :].expand(-1, rows.shape[1], -1)
        present = rows[:, :, 0] > 0
        inputs = torch.cat([latent[present], rows[present]], dim=1)
        logits = obs.new_zeros(rows.shape[:2])
        logits[present] = (self.scorer(inputs) + self.score_residual(inputs)).squeeze(-1)
        return logits, self.critic(context)


class ResidualCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = ResidualCandidateNetworks

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        # A zero output layer gives exact initial logits, values and sampling.
        nn.init.zeros_(self.mlp_extractor.score_residual[-1].weight)
        nn.init.zeros_(self.mlp_extractor.score_residual[-1].bias)


def migrate_residual_policy(model):
    old = model.policy
    if type(old) is not CandidateActorCriticPolicy:
        raise ValueError('Residual migration requires the original shared candidate policy')
    constructor = old._get_constructor_parameters()
    constructor['lr_schedule'] = model.lr_schedule
    # New initialization must not consume the rollout sampling RNG.
    with torch.random.fork_rng(devices=[]):
        policy = ResidualCandidateActorCriticPolicy(**constructor).to(model.device)
    missing, unexpected = policy.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected and len(missing) == 4
    assert all(name.startswith('mlp_extractor.score_residual.') for name in missing)
    old_parameters = dict(old.named_parameters())
    for name, parameter in policy.named_parameters():
        if name in old_parameters and old_parameters[name] in old.optimizer.state:
            policy.optimizer.state[parameter] = copy.deepcopy(old.optimizer.state[old_parameters[name]])
    assert len(policy.optimizer.param_groups) == len(old.optimizer.param_groups) == 1
    for key, value in old.optimizer.param_groups[0].items():
        if key != 'params':
            policy.optimizer.param_groups[0][key] = copy.deepcopy(value)
    policy.set_training_mode(False)
    model.policy, model.policy_class = policy, ResidualCandidateActorCriticPolicy
