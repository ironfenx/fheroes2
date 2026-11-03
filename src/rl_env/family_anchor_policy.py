"""Exact-initialization action-family policy for the first PPO curriculum.

The frozen candidate scorer supplies the within-family placement distribution.
PPO learns only a residual over SKIP, MOVE and ATTACK family mass.  It starts
with exactly the source policy's masked categorical distribution; no action is
forced or filtered beyond the engine's ordinary legal-action mask.
"""
import torch
from torch import nn

from candidate_policy import CandidateActorCriticPolicy, CandidateNetworks
from vt2_observation import (ACTION_OFFSET, ACTION_FEATURES, BOARD_OFFSET, GLOBAL_OFFSET,
                             MAX_ACTIONS, MAX_UNITS, UNIT_FEATURES)


class FamilyAnchorCandidateNetworks(CandidateNetworks):
    """Factor candidate placement from action-family probability mass."""

    def __init__(self):
        super().__init__()
        self.family_head = nn.Linear(32, 3)

    def forward(self, obs):
        context, rows = self.features(obs)
        latent = self.context_net(context)
        present = rows[:, :, 0] > 0
        scores = obs.new_zeros((len(obs), MAX_ACTIONS))
        if present.any():
            inputs = torch.cat((latent[:, None, :].expand(-1, MAX_ACTIONS, -1), rows), dim=2)
            scores[present] = self.scorer(inputs[present]).squeeze(-1)

        # The anchor preserves the source distribution at initialization.
        # Its gradient is removed from the family branch so candidate-score
        # updates cannot change a family's total probability in this phase.
        families = rows[:, :, 1:4] > 0
        anchored = []
        logits = scores.clone()
        for index in range(3):
            members = present & families[:, :, index]
            normalizer = scores.masked_fill(~members, -1e9).logsumexp(1)
            anchored.append(normalizer.detach())
            logits = logits - torch.where(members, normalizer[:, None], 0.)
        family_logits = torch.stack(anchored, dim=1) + self.family_head(latent)
        for index in range(3):
            members = present & families[:, :, index]
            logits = logits + torch.where(members, family_logits[:, index, None], 0.)
        return logits, self.critic(context)


class FamilyAnchorCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = FamilyAnchorCandidateNetworks

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        nn.init.zeros_(self.mlp_extractor.family_head.weight)
        nn.init.zeros_(self.mlp_extractor.family_head.bias)


class FamilyAnchorPlacementNetworks(FamilyAnchorCandidateNetworks):
    """Learn candidate placement inside a family without changing its mass."""

    def __init__(self):
        super().__init__()
        # This deliberately uses the existing visible state/candidate inputs.
        # It is zeroed on migration, so its first distribution is exact source PPO.
        self.placement_head = nn.Linear(100, 1)

    def forward(self, obs):
        context, rows = self.features(obs)
        latent = self.context_net(context)
        present = rows[:, :, 0] > 0
        inputs = torch.cat((latent[:, None, :].expand(-1, MAX_ACTIONS, -1), rows), dim=2)
        scores = obs.new_zeros((len(obs), MAX_ACTIONS))
        residual = scores.clone()
        if present.any():
            scores[present] = self.scorer(inputs[present]).squeeze(-1)
            residual[present] = self.placement_head(inputs[present]).squeeze(-1)

        families = rows[:, :, 1:4] > 0
        anchored = []
        logits = obs.new_zeros((len(obs), MAX_ACTIONS))
        for index in range(3):
            members = present & families[:, :, index]
            normalizer = scores.masked_fill(~members, -1e9).logsumexp(1)
            anchored.append(normalizer.detach())
            # The placement head is meaningful only where a family has a
            # choice.  Renormalizing removes its gradient from family mass.
            placed = scores + (residual if index in (1, 2) else 0.)
            placed_normalizer = placed.masked_fill(~members, -1e9).logsumexp(1)
            logits = logits + torch.where(members, placed - placed_normalizer[:, None], 0.)
        family_logits = torch.stack(anchored, dim=1) + self.family_head(latent)
        for index in range(3):
            members = present & families[:, :, index]
            logits = logits + torch.where(members, family_logits[:, index, None], 0.)
        return logits, self.critic(context)


class FamilyAnchorPlacementActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = FamilyAnchorPlacementNetworks

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        nn.init.zeros_(self.mlp_extractor.family_head.weight)
        nn.init.zeros_(self.mlp_extractor.family_head.bias)
        nn.init.zeros_(self.mlp_extractor.placement_head.weight)
        nn.init.zeros_(self.mlp_extractor.placement_head.bias)


class FamilyAnchorPlacementGeometryNetworks(FamilyAnchorPlacementNetworks):
    """Give the residual placement head translation-stable hex offsets only."""

    def __init__(self):
        super().__init__()
        self.placement_head = nn.Linear(104, 1)

    @staticmethod
    def _coordinates(cells):
        row = cells // 11
        return torch.stack((row, cells % 11 + row // 2), dim=-1).to(torch.float32)

    def placement_geometry(self, obs):
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        current = (units[:, :, :30] * units[:, :, 3:4]).sum(1)
        current_cells = (current[:, 10] * 99).round().long().sub(1).clamp(0, 98)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
        target_cells = (actions[:, :, 8] * 99).round().long().sub(1)
        attack_cells = (actions[:, :, 9] * 99).round().long().sub(1)
        placement_cells = torch.where(actions[:, :, 2] > 0, target_cells, attack_cells)
        placement_cells = torch.where((placement_cells >= 0) & (placement_cells < 99),
                                      placement_cells, current_cells[:, None])
        board = obs[:, BOARD_OFFSET:BOARD_OFFSET + 8 * 99].reshape(-1, 8, 99)
        enemy_cells = board[:, 2] > 0
        all_cells = torch.arange(99, device=obs.device)
        cell_xy = self._coordinates(all_cells)
        candidate_xy = self._coordinates(placement_cells)
        current_xy = self._coordinates(current_cells)[:, None, :]
        delta = cell_xy[None, None, :, :] - candidate_xy[:, :, None, :]
        distance = delta.abs().sum(3)
        distance = distance.masked_fill(~enemy_cells[:, None, :], 1e9)
        nearest = distance.argmin(2)
        nearest = torch.where(enemy_cells.any(1)[:, None], nearest, current_cells[:, None])
        enemy_xy = self._coordinates(nearest)
        # The four values describe only visible board geometry. They score no
        # action by themselves because the new head is zero at migration.
        return torch.cat((candidate_xy - current_xy, candidate_xy - enemy_xy), 2).to(obs.dtype) / 15.

    def forward(self, obs):
        context, rows = self.features(obs)
        latent = self.context_net(context)
        present = rows[:, :, 0] > 0
        inputs = torch.cat((latent[:, None, :].expand(-1, MAX_ACTIONS, -1), rows), dim=2)
        scores = obs.new_zeros((len(obs), MAX_ACTIONS))
        residual = scores.clone()
        if present.any():
            scores[present] = self.scorer(inputs[present]).squeeze(-1)
            placement_inputs = torch.cat((inputs, self.placement_geometry(obs)), dim=2)
            residual[present] = self.placement_head(placement_inputs[present]).squeeze(-1)

        families = rows[:, :, 1:4] > 0
        anchored = []
        logits = obs.new_zeros((len(obs), MAX_ACTIONS))
        for index in range(3):
            members = present & families[:, :, index]
            normalizer = scores.masked_fill(~members, -1e9).logsumexp(1)
            anchored.append(normalizer.detach())
            placed = scores + (residual if index in (1, 2) else 0.)
            placed_normalizer = placed.masked_fill(~members, -1e9).logsumexp(1)
            logits = logits + torch.where(members, placed - placed_normalizer[:, None], 0.)
        family_logits = torch.stack(anchored, dim=1) + self.family_head(latent)
        for index in range(3):
            members = present & families[:, :, index]
            logits = logits + torch.where(members, family_logits[:, index, None], 0.)
        return logits, self.critic(context)


class FamilyAnchorPlacementGeometryActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = FamilyAnchorPlacementGeometryNetworks

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        nn.init.zeros_(self.mlp_extractor.family_head.weight)
        nn.init.zeros_(self.mlp_extractor.family_head.bias)
        nn.init.zeros_(self.mlp_extractor.placement_head.weight)
        nn.init.zeros_(self.mlp_extractor.placement_head.bias)


def migrate_family_anchor_policy(model):
    """Add a zero action-family residual without changing source logits."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("Family-anchor migration expects the original candidate policy")
    previous = model.policy
    constructor = previous._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    policy = FamilyAnchorCandidateActorCriticPolicy(**constructor).to(model.device)
    inherited, expanded = previous.state_dict(), policy.state_dict()
    for name, value in inherited.items():
        if name not in expanded or expanded[name].shape != value.shape:
            raise ValueError(f"Unexpected incompatible parameter: {name}")
        expanded[name].copy_(value)
    policy.load_state_dict(expanded)
    model.policy = policy
    model.policy_class = FamilyAnchorCandidateActorCriticPolicy


def migrate_family_anchor_placement_policy(model):
    """Add zero family and within-family PPO residuals to the source actor."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("Family-anchor placement migration expects the original candidate policy")
    previous = model.policy
    constructor = previous._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    policy = FamilyAnchorPlacementActorCriticPolicy(**constructor).to(model.device)
    inherited, expanded = previous.state_dict(), policy.state_dict()
    for name, value in inherited.items():
        if name not in expanded or expanded[name].shape != value.shape:
            raise ValueError(f"Unexpected incompatible parameter: {name}")
        expanded[name].copy_(value)
    policy.load_state_dict(expanded)
    model.policy = policy
    model.policy_class = FamilyAnchorPlacementActorCriticPolicy


def migrate_family_anchor_placement_geometry_policy(model):
    """Add zero family and geometry-aware placement residuals to the source actor."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("Family-anchor geometry migration expects the original candidate policy")
    previous = model.policy
    constructor = previous._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    policy = FamilyAnchorPlacementGeometryActorCriticPolicy(**constructor).to(model.device)
    inherited, expanded = previous.state_dict(), policy.state_dict()
    for name, value in inherited.items():
        if name not in expanded or expanded[name].shape != value.shape:
            raise ValueError(f"Unexpected incompatible parameter: {name}")
        expanded[name].copy_(value)
    policy.load_state_dict(expanded)
    model.policy = policy
    model.policy_class = FamilyAnchorPlacementGeometryActorCriticPolicy


def freeze_family_anchor_actor(model):
    """Train PPO's family residual and value baseline, not candidate placement."""
    if type(model.policy) is not FamilyAnchorCandidateActorCriticPolicy:
        raise ValueError("Family-anchor freeze expects the family-anchor policy")
    frozen = {}
    for name, parameter in model.policy.named_parameters():
        trainable = name.startswith(("mlp_extractor.family_head.", "mlp_extractor.critic.", "value_net."))
        parameter.requires_grad_(trainable)
        if not trainable:
            parameter.grad = None
            frozen[name] = parameter.detach().clone()
    return frozen


def freeze_family_anchor_placement_actor(model):
    """Train only new family/placement heads and the value baseline."""
    if type(model.policy) is not FamilyAnchorPlacementActorCriticPolicy:
        raise ValueError("Family-anchor placement freeze expects its policy")
    frozen = {}
    for name, parameter in model.policy.named_parameters():
        trainable = name.startswith(("mlp_extractor.family_head.", "mlp_extractor.placement_head.",
                                     "mlp_extractor.critic.", "value_net."))
        parameter.requires_grad_(trainable)
        if not trainable:
            parameter.grad = None
            frozen[name] = parameter.detach().clone()
    return frozen


def freeze_family_anchor_placement_geometry_actor(model):
    """Train only new family/geometry-placement heads and the value baseline."""
    if type(model.policy) is not FamilyAnchorPlacementGeometryActorCriticPolicy:
        raise ValueError("Family-anchor geometry freeze expects its policy")
    frozen = {}
    for name, parameter in model.policy.named_parameters():
        trainable = name.startswith(("mlp_extractor.family_head.", "mlp_extractor.placement_head.",
                                     "mlp_extractor.critic.", "value_net."))
        parameter.requires_grad_(trainable)
        if not trainable:
            parameter.grad = None
            frozen[name] = parameter.detach().clone()
    return frozen
