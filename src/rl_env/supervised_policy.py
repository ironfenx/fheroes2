"""Candidate policy with non-saturating hidden activations in its action scorer."""
from torch import nn
from candidate_policy import CandidateNetworks, CandidateActorCriticPolicy


class SupervisedCandidateNetworks(CandidateNetworks):
    def __init__(self):
        super().__init__()
        self.scorer[1]=nn.ReLU()
        self.scorer[3]=nn.ReLU()


class SupervisedCandidatePolicy(CandidateActorCriticPolicy):
    network_class=SupervisedCandidateNetworks
