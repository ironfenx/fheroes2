"""A shared scorer for VT2 candidates; action order is not a learned label.

Route distances are computed from the visible board, then supplied as inputs
to the learned scorer. They never select, forbid or force an action.
"""
import copy

import numpy as np
import torch
from torch import nn
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from contact_duel import swordsman_action_values

from vt2_observation import (ACTION_OFFSET, ACTION_FEATURES, ACTION_NAMES, BOARD_OFFSET,
                            GLOBAL_OFFSET, RELATION_OFFSET, SPELL_OFFSET,
                            MAX_ACTIONS, MAX_UNITS, UNIT_FEATURES)


def hex_distance(a, b):
    du = b // 11 - a // 11
    dv = b % 11 + b // 11 // 2 - a % 11 - a // 11 // 2
    return max(abs(du), abs(dv)) if du * dv >= 0 else abs(du) + abs(dv)


NEIGHBORS = np.full((99, 6), 99, dtype=np.int64)
for _cell in range(99):
    _neighbors = [i for i in range(99) if hex_distance(_cell, i) == 1]
    NEIGHBORS[_cell, :len(_neighbors)] = _neighbors


HEX = np.zeros((99, 99), dtype=np.int64)
for _a in range(99):
    for _b in range(99):
        HEX[_a, _b] = hex_distance(_a, _b)


def route_distances(board, current_cells, flying=None):
    """Distances to the nearest living enemy.

    Walking units get the shortest path around obstacles; flying units ignore the
    board and use open hex distance, which is what the engine does for them.  The
    flying branch is off unless the caller marks the sample as flying, so callers
    that never pass `flying` see exactly the old numbers.

    Double-hex units (cavalry, wolf, griffin, ...) need no special case here: the
    board marks both their head and tail cells as occupied, and the observation
    carries is_wide plus both cells.
    """
    board = np.asarray(board).reshape(-1, 8, 99)
    enemy = board[:, 2] > 0
    free = (board[:, 0] == 0) & (board[:, 1] == 0) & ~enemy
    free[np.arange(len(board)), current_cells] = True
    distances = np.where(enemy, 0, 99)
    for _ in range(99):
        padded = np.pad(distances, ((0, 0), (0, 1)), constant_values=99)
        updated = np.minimum(distances, padded[:, NEIGHBORS].min(axis=2) + 1)
        updated = np.where(free | enemy, updated, 99)
        if np.array_equal(updated, distances):
            break
        distances = updated
    if flying is not None and len(flying) and np.any(flying):
        rows = np.where(np.asarray(flying, dtype=bool))[0]
        sub = enemy[rows]
        counts = sub.sum(axis=1)
        k = int(min(7, max(1, counts.max())))
        order = np.argsort(~sub, axis=1, kind="stable")[:, :k]
        open_distance = HEX[:, order].min(axis=2).T
        open_distance[counts == 0] = 99
        distances = distances.copy()
        distances[rows] = open_distance
    return distances


class CandidateNetworks(nn.Module):
    latent_dim_pi, latent_dim_vf = MAX_ACTIONS, 64

    def __init__(self):
        super().__init__()
        self.context_net = nn.Sequential(nn.Linear(117, 32), nn.Tanh())
        self.scorer = nn.Sequential(nn.Linear(100, 64), nn.Tanh(),
                                    nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))
        self.critic = nn.Sequential(nn.Linear(117, 64), nn.Tanh(),
                                   nn.Linear(64, 64), nn.Tanh())

    def features(self, obs):
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        current = (units[:, :, :30] * units[:, :, 3:4]).sum(dim=1)
        pools = []
        for friendly in (True, False):
            mask = ((units[:, :, 2] > 0) if friendly else (units[:, :, 2] < 0)) & (units[:, :, 1] > 0)
            pools.append((units[:, :, :30] * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1))
        board = obs[:, BOARD_OFFSET:RELATION_OFFSET].reshape(-1, 8, 99)
        current_cells = (current[:, 10] * 99).round().long().sub(1).clamp(0, 98)
        flying = (current[:, 14] > 0.5).detach().cpu().numpy()
        distances = torch.as_tensor(route_distances(board.detach().cpu().numpy(),
                                                    current_cells.cpu().numpy(), flying),
                                    dtype=obs.dtype, device=obs.device).clamp(max=30) / 30
        current_distance = distances.gather(1, current_cells[:, None])
        context = torch.cat([current, *pools, obs[:, GLOBAL_OFFSET:GLOBAL_OFFSET + 24],
                             current_distance, board[:, 0].mean(1, keepdim=True),
                             board[:, 4].mean(1, keepdim=True)], dim=1)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
        cells = (actions[:, :, 8] * 99).round().long() - 1
        cells = torch.where(cells >= 0, cells, current_cells[:, None]).clamp(0, 98)
        local_board = board.gather(2, cells[:, None, :].expand(-1, 8, -1)).transpose(1, 2)
        candidate_distance = distances.gather(1, cells)
        slots = (actions[:, :, 10] * MAX_UNITS).round().long() - 1
        target = units[:, :, :30].gather(1, slots.clamp(min=0)[:, :, None].expand(-1, -1, 30))
        relations = obs[:, RELATION_OFFSET:SPELL_OFFSET].reshape(-1, MAX_UNITS, 12)
        relation = relations.gather(1, slots.clamp(min=0)[:, :, None].expand(-1, -1, 12))
        target = target * (slots >= 0).unsqueeze(-1)
        relation = relation * (slots >= 0).unsqueeze(-1)
        rows = torch.cat([actions, local_board, candidate_distance.unsqueeze(-1),
                          (current_distance - candidate_distance).unsqueeze(-1), target, relation], dim=2)
        return context, rows

    def forward(self, obs):
        context, rows = self.features(obs)
        latent = self.context_net(context)[:, None, :].expand(-1, MAX_ACTIONS, -1)
        present = rows[:, :, 0] > 0
        logits = obs.new_zeros((len(obs), MAX_ACTIONS))
        logits[present] = self.scorer(torch.cat([latent[present], rows[present]], dim=1)).squeeze(-1)
        return logits, self.critic(context)

    def forward_actor(self, obs):
        return self.forward(obs)[0]

    def forward_critic(self, obs):
        return self.forward(obs)[1]


class CandidateActorCriticPolicy(MaskableActorCriticPolicy):
    network_class = CandidateNetworks

    def _build(self, lr_schedule):
        self.mlp_extractor = self.network_class()
        # Identity preserves one shared score per candidate; no index-specific
        # output layer can memorize a particular MOVE/ATTACK slot.
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.mlp_extractor.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
        self.init_weights(self.mlp_extractor.scorer[-1], gain=0.01)
        self.init_weights(self.value_net, gain=1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class MoveExplorationCandidateNetworks(CandidateNetworks):
    """Broaden MOVE destinations while retaining each family's total mass.

    This is the policy distribution used by sampling, evaluate_actions and
    PPO alike, rather than a sampling override. No destination is preferred.
    """
    @staticmethod
    def spread_moves(logits, moves):
        # Finite sentinel also handles states with no MOVE without NaN grads.
        old = logits.masked_fill(~moves, -1e8)
        scaled = (logits * .25).masked_fill(~moves, -1e8)
        offset = old.logsumexp(1, keepdim=True) - scaled.logsumexp(1, keepdim=True)
        return torch.where(moves, logits * .25 + offset, logits)

    def forward(self, obs):
        logits, values = super().forward(obs)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
        moves = (actions[:, :, 0] > 0) & (actions[:, :, 2] > 0)
        return self.spread_moves(logits, moves), values


class MoveExplorationCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = MoveExplorationCandidateNetworks


def migrate_move_exploration_policy(model):
    """Keep inherited tensors/Adam; change only the persisted policy class."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("MOVE exploration expects the original shared candidate policy")
    previous = model.policy
    constructor = previous._get_constructor_parameters()
    constructor['lr_schedule'] = model.lr_schedule
    policy = MoveExplorationCandidateActorCriticPolicy(**constructor).to(model.device)
    policy.load_state_dict(previous.state_dict())
    policy.optimizer.load_state_dict(copy.deepcopy(previous.optimizer.state_dict()))
    model.policy, model.policy_class = policy, MoveExplorationCandidateActorCriticPolicy


class SideCandidateNetworks(CandidateNetworks):
    """Shared state/critic with separate attacker and defender action heads.

    The original candidate scorer is copied into both heads during migration.
    This keeps the model's initial rankings intact while preventing the two
    perspectives from fighting over one final action scorer.
    """
    def __init__(self):
        super().__init__()
        base_scorer = self.scorer
        del self.scorer
        self.scorer_attacker = base_scorer
        self.scorer_defender = nn.Sequential(nn.Linear(100, 64), nn.Tanh(),
                                             nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, obs):
        context, rows = self.features(obs)
        latent = self.context_net(context)[:, None, :].expand(-1, MAX_ACTIONS, -1)
        present = rows[:, :, 0] > 0
        logits = obs.new_zeros((len(obs), MAX_ACTIONS))
        side_is_attacker = context[:, 92] > .5
        # The mixed-side PPO batch needs per-row selection; evaluate both
        # heads only for rows belonging to that perspective.
        if present.any():
            attacker_rows = present & side_is_attacker[:, None]
            defender_rows = present & ~side_is_attacker[:, None]
            if attacker_rows.any():
                logits[attacker_rows] = self.scorer_attacker(
                    torch.cat([latent[attacker_rows], rows[attacker_rows]], dim=1)).squeeze(-1)
            if defender_rows.any():
                logits[defender_rows] = self.scorer_defender(
                    torch.cat([latent[defender_rows], rows[defender_rows]], dim=1)).squeeze(-1)
        return logits, self.critic(context)


class SideCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = SideCandidateNetworks

    def _build(self, lr_schedule):
        self.mlp_extractor = self.network_class()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.mlp_extractor.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
        self.init_weights(self.mlp_extractor.scorer_attacker[-1], gain=0.01)
        self.init_weights(self.mlp_extractor.scorer_defender[-1], gain=0.01)
        self.init_weights(self.value_net, gain=1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class IndependentSideCandidateNetworks(CandidateNetworks):
    """Use independent feature, scorer, and critic bases per perspective.

    ``SideCandidateNetworks`` separates only the final action scorer.  Its
    shared context and critic can still receive competing attacker/defender
    gradients, which is undesirable when the training mixture is asymmetric.
    This variant duplicates the context, scorer, and critic while preserving
    the same candidate representation and legal-action mask. The policy's
    final SB3 value projection remains shared between the two critic bases.
    """

    def __init__(self):
        super().__init__()
        base_context = self.context_net
        base_scorer = self.scorer
        base_critic = self.critic
        del self.context_net, self.scorer, self.critic
        self.context_attacker = base_context
        self.context_defender = copy.deepcopy(base_context)
        self.scorer_attacker = base_scorer
        self.scorer_defender = copy.deepcopy(base_scorer)
        self.critic_attacker = base_critic
        self.critic_defender = copy.deepcopy(base_critic)

    def forward(self, obs):
        context, rows = self.features(obs)
        present = rows[:, :, 0] > 0
        side_is_attacker = context[:, 92] > .5
        logits = obs.new_zeros((len(obs), MAX_ACTIONS))
        values = obs.new_zeros((len(obs), self.latent_dim_vf))
        if present.any():
            attacker_rows = present & side_is_attacker[:, None]
            defender_rows = present & ~side_is_attacker[:, None]
            attacker_context = self.context_attacker(context)
            defender_context = self.context_defender(context)
            if attacker_rows.any():
                logits[attacker_rows] = self.scorer_attacker(
                    torch.cat([attacker_context[:, None, :].expand(-1, MAX_ACTIONS, -1), rows], dim=2)[attacker_rows]
                ).squeeze(-1)
            if defender_rows.any():
                logits[defender_rows] = self.scorer_defender(
                    torch.cat([defender_context[:, None, :].expand(-1, MAX_ACTIONS, -1), rows], dim=2)[defender_rows]
                ).squeeze(-1)
            values[side_is_attacker] = self.critic_attacker(context[side_is_attacker])
            values[~side_is_attacker] = self.critic_defender(context[~side_is_attacker])
        return logits, values

    def forward_actor(self, obs):
        return self.forward(obs)[0]

    def forward_critic(self, obs):
        return self.forward(obs)[1]


class IndependentSideCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = IndependentSideCandidateNetworks

    def _build(self, lr_schedule):
        self.mlp_extractor = self.network_class()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.mlp_extractor.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
        self.init_weights(self.mlp_extractor.scorer_attacker[-1], gain=0.01)
        self.init_weights(self.mlp_extractor.scorer_defender[-1], gain=0.01)
        self.init_weights(self.value_net, gain=1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class UnitGeometryCandidateNetworks(IndependentSideCandidateNetworks):
    """Expose nearest-ally and nearest-enemy geometry to PPO MOVE choices."""
    extra_action = 2

    def __init__(self):
        super().__init__()
        for name in ("scorer_attacker", "scorer_defender"):
            scorer = getattr(self, name)
            scorer[0] = nn.Linear(100 + self.extra_action, 64)

    def features(self, obs):
        context, rows = super().features(obs)
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
        current = (units[:, :, 3] > 0)
        friend = (units[:, :, 1] > 0) & (units[:, :, 2] > 0) & ~current
        enemy = (units[:, :, 1] > 0) & (units[:, :, 2] < 0)
        unit_cells = (units[:, :, 10] * 99).round().long() - 1
        unit_cells = unit_cells.clamp(0, 98)
        candidate_cells = (actions[:, :, ACTION_NAMES.index("target_cell")] * 99).round().long() - 1
        candidate_cells = candidate_cells.clamp(0, 98)

        candidate_row = candidate_cells // 11
        candidate_col = candidate_cells % 11 + candidate_row // 2
        unit_row = unit_cells // 11
        unit_col = unit_cells % 11 + unit_row // 2
        du = candidate_row[:, :, None] - unit_row[:, None, :]
        dv = candidate_col[:, :, None] - unit_col[:, None, :]
        distance = torch.where(du * dv >= 0, torch.maximum(du.abs(), dv.abs()), du.abs() + dv.abs())

        def nearest(mask):
            values = distance.masked_fill(~mask[:, None, :], 99).min(dim=2).values
            return values.clamp(max=15).to(obs.dtype) / 15.

        geometry = torch.stack((nearest(friend), nearest(enemy)), dim=2)
        move = actions[:, :, ACTION_NAMES.index("MOVE")] > 0
        return context, torch.cat((rows, geometry * move[:, :, None]), dim=2)


class UnitGeometryCandidateActorCriticPolicy(IndependentSideCandidateActorCriticPolicy):
    network_class = UnitGeometryCandidateNetworks

    def _build(self, lr_schedule):
        self.mlp_extractor = self.network_class()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.mlp_extractor.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
        self.init_weights(self.mlp_extractor.scorer_attacker[-1], gain=0.01)
        self.init_weights(self.mlp_extractor.scorer_defender[-1], gain=0.01)
        self.init_weights(self.value_net, gain=1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class InvariantSideCandidateNetworks(IndependentSideCandidateNetworks):
    """Independent side heads with absolute candidate cells removed."""

    def features(self, obs):
        context, rows = super().features(obs)
        rows = rows.clone()
        # The first 16 row fields are the encoded action. Keep type, target
        # slot, and distance fields while dropping absolute cell coordinates.
        rows[:, :, 8:11] = 0.
        return context, rows


class InvariantSideCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = InvariantSideCandidateNetworks

    def _build(self, lr_schedule):
        self.mlp_extractor = self.network_class()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.mlp_extractor.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
        self.init_weights(self.mlp_extractor.scorer_attacker[-1], gain=0.01)
        self.init_weights(self.mlp_extractor.scorer_defender[-1], gain=0.01)
        self.init_weights(self.value_net, gain=1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class RelativeInvariantSideCandidateNetworks(IndependentSideCandidateNetworks):
    """Independent side heads with translation-stable candidate geometry.

    Absolute board cells are removed from the action row.  Four signed axial
    offsets retain the geometry needed to compare a candidate placement with
    the current unit and its target on unseen layouts.
    """

    extra_action = 4

    def __init__(self):
        super().__init__()
        for name in ("scorer_attacker", "scorer_defender"):
            scorer = getattr(self, name)
            scorer[0] = nn.Linear(100 + self.extra_action, 64)

    @staticmethod
    def _decode_cells(values, fallback):
        cells = (values * 99).round().long() - 1
        return torch.where((cells >= 0) & (cells < 99), cells, fallback)

    @staticmethod
    def _coordinates(cells):
        return torch.stack((cells // 11, cells % 11), dim=-1).to(torch.float32)

    def features(self, obs):
        context, rows = super().features(obs)
        rows = rows.clone()
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        current = (units[:, :, :30] * units[:, :, 3:4]).sum(dim=1)
        current_cell = (current[:, 10] * 99).round().long().sub(1).clamp(0, 98)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
        current_cells = current_cell[:, None].expand(-1, MAX_ACTIONS)
        target_cells = self._decode_cells(actions[:, :, 8], current_cells)
        move_cells = self._decode_cells(actions[:, :, 9], current_cells)
        # A moving attack is evaluated at its move cell; a stationary attack
        # uses the current cell. MOVE already stores its destination in field 8.
        placement = torch.where(actions[:, :, 9] > 0, move_cells, current_cells)
        placement_xy = self._coordinates(placement)
        current_xy = self._coordinates(current_cells)
        target_xy = self._coordinates(target_cells)
        offsets = torch.cat((placement_xy - current_xy, placement_xy - target_xy), dim=2)
        offsets = offsets / obs.new_tensor([10.0, 10.0, 10.0, 10.0])
        rows[:, :, 8:11] = 0.
        return context, torch.cat((rows, offsets.to(obs.dtype)), dim=2)


class RelativeInvariantSideCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = RelativeInvariantSideCandidateNetworks

    def _build(self, lr_schedule):
        self.mlp_extractor = self.network_class()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.mlp_extractor.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
        self.init_weights(self.mlp_extractor.scorer_attacker[-1], gain=0.01)
        self.init_weights(self.mlp_extractor.scorer_defender[-1], gain=0.01)
        self.init_weights(self.value_net, gain=1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class RelativeInvariantSideV2CandidateNetworks(RelativeInvariantSideCandidateNetworks):
    """Correct VT2 cell fields; keep v1 unchanged for archived checkpoints."""

    @staticmethod
    def _coordinates(cells):
        row = cells // 11
        return torch.stack((row, cells % 11 + row // 2), dim=-1).to(torch.float32)

    def features(self, obs):
        context, rows = IndependentSideCandidateNetworks.features(self, obs)
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        current = (units[:, :, :30] * units[:, :, 3:4]).sum(dim=1)
        current_cells = (current[:, 10] * 99).round().long().sub(1).clamp(0, 98)[:, None].expand(-1, MAX_ACTIONS)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
        target_cells = self._decode_cells(actions[:, :, ACTION_NAMES.index("target_cell")], current_cells)
        move_cells = self._decode_cells(actions[:, :, ACTION_NAMES.index("move_cell")], current_cells)
        placement = torch.where(actions[:, :, ACTION_NAMES.index("MOVE")] > 0, target_cells, move_cells)
        offsets = torch.cat((self._coordinates(placement) - self._coordinates(current_cells),
                             self._coordinates(placement) - self._coordinates(target_cells)), dim=2) / 15.
        rows = rows.clone()
        rows[:, :, 7:10] = 0.
        return context, torch.cat((rows, offsets.to(obs.dtype)), dim=2)


class RelativeInvariantSideV2CandidateActorCriticPolicy(RelativeInvariantSideCandidateActorCriticPolicy):
    network_class = RelativeInvariantSideV2CandidateNetworks


class RelativeFamilyCandidateNetworks(RelativeInvariantSideV2CandidateNetworks):
    """Learn action type separately from the conditional placement score.

    The three type heads start uniform over available families. Inherited
    candidate rankings still select placements within each family; they cannot
    suppress exploration of SKIP through their old attack preference.
    """

    def __init__(self):
        super().__init__()
        self.family_attacker = nn.Linear(32, 3)
        self.family_defender = nn.Linear(32, 3)

    def forward(self, obs):
        context, rows = self.features(obs)
        logits = obs.new_zeros((len(obs), MAX_ACTIONS))
        values = obs.new_zeros((len(obs), self.latent_dim_vf))
        side_is_attacker = context[:, 92] > .5
        for side, selected in (("attacker", side_is_attacker), ("defender", ~side_is_attacker)):
            if not selected.any():
                continue
            candidates = rows[selected]
            present = candidates[:, :, 0] > 0
            latent = getattr(self, "context_" + side)(context[selected])
            scores = obs.new_zeros(present.shape)
            inputs = torch.cat((latent[:, None, :].expand(-1, MAX_ACTIONS, -1), candidates), dim=2)
            scores[present] = getattr(self, "scorer_" + side)(inputs[present]).squeeze(-1)
            family_logits = getattr(self, "family_" + side)(latent)
            # log P(action) = type logit + log P(placement | type).
            # The usual categorical distribution/mask handles type softmax,
            # sampling, PPO log probabilities, and per-action deterministic mode.
            for kind in range(3):
                members = present & (candidates[:, :, kind + 1] > 0)
                normalizer = scores.masked_fill(~members, -1e9).logsumexp(dim=1)
                scores = scores + torch.where(members, (family_logits[:, kind] - normalizer)[:, None], 0.)
            logits[selected] = scores
            values[selected] = getattr(self, "critic_" + side)(context[selected])
        return logits, values


class RelativeFamilyCandidateActorCriticPolicy(RelativeInvariantSideCandidateActorCriticPolicy):
    network_class = RelativeFamilyCandidateNetworks

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        for name in ("family_attacker", "family_defender"):
            self.init_weights(getattr(self.mlp_extractor, name), gain=0.)


class ContactValueCandidateNetworks(CandidateNetworks):
    """Learn a scalar weight for the visible contact SKIP advantage.

    The inherited scorer still ranks every legal action. This additional input
    is zero outside unmodified two-stack swordsman contact, including approach
    and peasant states. Its initial weight is zero, preserving v002 exactly.
    """

    def __init__(self):
        super().__init__()
        self.contact_gain = nn.Parameter(torch.zeros(()))
        self.register_buffer("exchange_values", torch.from_numpy(swordsman_action_values()), persistent=False)

    def contact_advantage(self, obs):
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        living = units[:, :, 1] > 0
        current = (units * units[:, :, 3:4]).sum(1)
        enemy_mask = living & (units[:, :, 2] < 0)
        enemy = (units * enemy_mask.unsqueeze(-1)).sum(1)
        hp = torch.stack((current[:, 7], enemy[:, 7]), 1).mul(np.log1p(1e6)).expm1().round().long()
        ordinary = (living.sum(1) == 2) & (enemy_mask.sum(1) == 1) & ((hp > 0) & (hp <= 1200)).all(1)
        for unit in (current, enemy):
            ordinary &= torch.isclose(unit[:, 4], obs.new_tensor(7 / 72))
            ordinary &= torch.isclose(unit[:, 17], obs.new_tensor(4 / 30))
            ordinary &= torch.isclose(unit[:, 19], obs.new_tensor(7 / 100))
            ordinary &= torch.isclose(unit[:, 20], obs.new_tensor(9 / 100))
            ordinary &= (unit[:, 25:27] == 0).all(1) & (unit[:, 30:92] == 0).all(1)
            ordinary &= (unit[:, [12, 14, 15]] == 0).all(1)
        ordinary &= enemy[:, 27] > 0
        ordinary &= obs[:, GLOBAL_OFFSET + 3] == 0
        ordinary &= (obs[:, GLOBAL_OFFSET + 24] == 0) & (obs[:, GLOBAL_OFFSET + 35] == 0)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
        ordinary &= ((actions[:, :, 3] > 0) & (actions[:, :, 8] == 0)).any(1)
        values = self.exchange_values[:, hp[:, 0].clamp(0, 1200), hp[:, 1].clamp(0, 1200)].to(obs.dtype)
        return (values[1] - values[0]) * ordinary.to(obs.dtype)

    def forward(self, obs):
        logits, value = super().forward(obs)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
        logits = logits + self.contact_gain * self.contact_advantage(obs)[:, None] * actions[:, :, 1]
        return logits, value


class ContactValueCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = ContactValueCandidateNetworks


class ContactValueV2CandidateNetworks(ContactValueCandidateNetworks):
    """Exclude enemies that spent their current action without attacking.

    This uses observable action flags, not the scenario's opponent label.
    Dummy attackers always enter the defender decision in this state.
    """

    def contact_advantage(self, obs):
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        enemy = (units * ((units[:, :, 1] > 0) & (units[:, :, 2] < 0)).unsqueeze(-1)).sum(1)
        active_enemy = (enemy[:, 28] == 0) | (enemy[:, 29] > 0)
        return super().contact_advantage(obs) * active_enemy.to(obs.dtype)


class ContactValueV2CandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = ContactValueV2CandidateNetworks


class ContactRankingCandidateNetworks(ContactValueV2CandidateNetworks):
    """Learn contact rank calibration without changing tied/non-contact scores.

    Two zero-initialized weights combine the inherited candidate score gap and
    the restricted mechanical value difference. Both are features, not action
    labels; every legal candidate still enters the ordinary categorical policy.
    """

    def __init__(self):
        super().__init__()
        self.contact_alignment = nn.Parameter(torch.zeros(()))

    def forward(self, obs):
        logits, value = CandidateNetworks.forward(self, obs)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
        skip, attack = actions[:, :, 1] > 0, actions[:, :, 3] > 0
        best_skip = logits.masked_fill(~skip, -1e9).max(1).values
        best_attack = logits.masked_fill(~attack, -1e9).max(1).values
        advantage = self.contact_advantage(obs)
        eligible = (advantage.abs() > 1e-6) & skip.any(1) & attack.any(1)
        correction = self.contact_alignment * (best_attack - best_skip).detach()
        correction = correction + self.contact_gain * advantage / .1
        logits = logits + (correction * eligible.to(obs.dtype))[:, None] * skip.to(obs.dtype)
        return logits, value


class ContactRankingCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = ContactRankingCandidateNetworks


class ApproachRankingCandidateNetworks(ContactRankingCandidateNetworks):
    """Learn pre-contact waiting and placement scores from visible geometry.

    Separate side coefficients leave the inherited network frozen. An enemy
    that has already spent its action without attacking is excluded, retaining
    the dummy behavior without reading the scenario's opponent label.
    """

    def __init__(self):
        super().__init__()
        self.approach_alignment = nn.Parameter(torch.zeros(2))
        self.approach_weights = nn.Parameter(torch.zeros(2, 3))

    def active_approach_enemy(self, obs, enemy):
        return (enemy[:, 28] == 0) | (enemy[:, 29] > 0)

    def approach_features(self, obs):
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        living = units[:, :, 1] > 0
        current = (units * units[:, :, 3:4]).sum(1)
        enemy_mask = living & (units[:, :, 2] < 0)
        enemy = (units * enemy_mask.unsqueeze(-1)).sum(1)
        ordinary = (living.sum(1) == 2) & (enemy_mask.sum(1) == 1)
        for unit in (current, enemy):
            for index, expected in ((4, 7 / 72), (17, 4 / 30), (19, 7 / 100), (20, 9 / 100)):
                ordinary &= torch.isclose(unit[:, index], obs.new_tensor(expected))
            ordinary &= (unit[:, 25:27] == 0).all(1) & (unit[:, 30:92] == 0).all(1)
            ordinary &= (unit[:, [12, 14, 15]] == 0).all(1)
        ordinary &= obs[:, GLOBAL_OFFSET + 3] == 0
        ordinary &= (obs[:, GLOBAL_OFFSET + 24] == 0) & (obs[:, GLOBAL_OFFSET + 35] == 0)
        ordinary &= self.active_approach_enemy(obs, enemy)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
        skip, move = actions[:, :, 1] > 0, actions[:, :, 2] > 0
        ordinary &= skip.any(1) & move.any(1) & ~(actions[:, :, 3] > 0).any(1)
        board = obs[:, BOARD_OFFSET:RELATION_OFFSET].reshape(-1, 8, 99)
        cells = (current[:, 10] * 99).round().long().sub(1).clamp(0, 98)
        distances = torch.as_tensor(route_distances(board.detach().cpu().numpy(), cells.cpu().numpy()),
                                    dtype=obs.dtype, device=obs.device).clamp(max=30)
        destinations = (actions[:, :, ACTION_NAMES.index("target_cell")] * 99).round().long().sub(1).clamp(0, 98)
        after = distances.gather(1, destinations)
        before = distances.gather(1, cells[:, None])
        threat = board[:, 4].gather(1, destinations)
        # Progress, enemy reach margin, and visible threat are inputs, not labels.
        features = torch.stack(((before - after) / 4., (after - 5.).clamp(-8, 8) / 8., threat), 2)
        side = (obs[:, GLOBAL_OFFSET + 2] < .5).long()
        return ordinary, side, skip, move, features

    def forward(self, obs):
        logits, value = super().forward(obs)
        eligible, side, skip, move, features = self.approach_features(obs)
        best_skip = logits.masked_fill(~skip, -1e9).max(1).values
        move_mass = logits.masked_fill(~move, -1e9).logsumexp(1)
        correction = self.approach_alignment[side] * (move_mass - best_skip).detach()
        placement = (features * self.approach_weights[side, None, :]).sum(2)
        logits = logits + eligible[:, None].to(obs.dtype) * (
            correction[:, None] * skip.to(obs.dtype) + placement * move.to(obs.dtype))
        return logits, value


class ApproachRankingCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = ApproachRankingCandidateNetworks


class ApproachRankingV2CandidateNetworks(ApproachRankingCandidateNetworks):
    """Include visible enemy deployment progress in pre-contact learning.

    Ordinary narrow units deploy in columns 0/10. An enemy that moved away
    from that column remains eligible after moving without an attack; a dummy
    that spends its turn at deployment retains the inherited behavior.
    """

    def active_approach_enemy(self, obs, enemy):
        cell = (enemy[:, 10] * 99).round().long().sub(1)
        deployment_column = torch.where(obs[:, GLOBAL_OFFSET + 2] > .5, 10, 0)
        progressed = (cell >= 0) & (cell < 99) & (cell.remainder(11) != deployment_column)
        return super().active_approach_enemy(obs, enemy) | progressed


class ApproachRankingV2CandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = ApproachRankingV2CandidateNetworks


class ApproachRankingV3CandidateNetworks(ApproachRankingV2CandidateNetworks):
    """Calibrate inherited MOVE concentration inside the same approach scope."""

    def __init__(self):
        super().__init__()
        self.approach_placement_alignment = nn.Parameter(torch.zeros(2))

    def forward(self, obs):
        logits, value = ContactRankingCandidateNetworks.forward(self, obs)
        eligible, side, skip, move, features = self.approach_features(obs)
        move_mass = logits.masked_fill(~move, -1e9).logsumexp(1)
        flat_score = move_mass - move.sum(1).clamp_min(1).to(logits.dtype).log()
        flatten = self.approach_placement_alignment[side, None] * (flat_score[:, None] - logits).detach()
        adjusted = logits + flatten * move.to(logits.dtype)
        best_skip = logits.masked_fill(~skip, -1e9).max(1).values
        adjusted_mass = adjusted.masked_fill(~move, -1e9).logsumexp(1)
        correction = self.approach_alignment[side] * (adjusted_mass - best_skip).detach()
        placement = (features * self.approach_weights[side, None, :]).sum(2)
        logits = logits + eligible[:, None].to(logits.dtype) * (
            correction[:, None] * skip.to(logits.dtype) + (flatten + placement) * move.to(logits.dtype))
        return logits, value


class ApproachRankingV3CandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = ApproachRankingV3CandidateNetworks


class ApproachFamilyCandidateNetworks(ContactRankingCandidateNetworks):
    """Learn a MOVE/SKIP family choice only before contact.

    The inherited candidate scorer remains responsible for contact and for the
    conditional placement distribution.  The two small side-specific heads
    only replace the relative mass of legal MOVE versus SKIP actions when no
    ATTACK is available, so the policy keeps the ordinary categorical mask.
    """

    def __init__(self):
        super().__init__()
        self.approach_family_attacker = nn.Linear(32, 2)
        self.approach_family_defender = nn.Linear(32, 2)

    def active_approach_enemy(self, obs, enemy):
        active = (enemy[:, 28] == 0) | (enemy[:, 29] > 0)
        cell = (enemy[:, 10] * 99).round().long()
        deployment_column = torch.where(obs[:, GLOBAL_OFFSET + 2] > .5, 10, 0)
        progressed = (cell >= 1) & (cell <= 99) & ((cell - 1).remainder(11) != deployment_column)
        return active | progressed

    def approach_features(self, obs):
        return ApproachRankingCandidateNetworks.approach_features(self, obs)

    def forward(self, obs):
        logits, value = ContactRankingCandidateNetworks.forward(self, obs)
        eligible, side, skip, move, _ = self.approach_features(obs)
        context, _ = self.features(obs)
        latent = self.context_net(context)
        family_logits = obs.new_zeros((len(obs), 2))
        attacker = side == 0
        defender = ~attacker
        if attacker.any():
            family_logits[attacker] = self.approach_family_attacker(latent[attacker])
        if defender.any():
            family_logits[defender] = self.approach_family_defender(latent[defender])
        move_normalizer = logits.masked_fill(~move, -1e9).logsumexp(1)
        skip_normalizer = logits.masked_fill(~skip, -1e9).logsumexp(1)
        family_log_probs = torch.log_softmax(
            torch.stack((move_normalizer, skip_normalizer), dim=1) + family_logits, dim=1)
        move_scores = logits - move_normalizer[:, None] + family_log_probs[:, 0, None]
        skip_scores = logits - skip_normalizer[:, None] + family_log_probs[:, 1, None]
        scoped = eligible[:, None]
        logits = torch.where(scoped & move, move_scores, logits)
        logits = torch.where(scoped & skip, skip_scores, logits)
        return logits, value


class ApproachFamilyCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = ApproachFamilyCandidateNetworks

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        for name in ("approach_family_attacker", "approach_family_defender"):
            layer = getattr(self.mlp_extractor, name)
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)


class ApproachFamilyV2CandidateNetworks(ApproachFamilyCandidateNetworks):
    """Add a side-specific conditional placement score inside MOVE."""

    def __init__(self):
        super().__init__()
        self.approach_move_weights = nn.Parameter(torch.zeros(2, 3))

    def forward(self, obs):
        logits, value = ContactRankingCandidateNetworks.forward(self, obs)
        eligible, side, skip, move, features = self.approach_features(obs)
        context, _ = self.features(obs)
        latent = self.context_net(context)
        family_logits = obs.new_zeros((len(obs), 2))
        attacker = side == 0
        defender = ~attacker
        if attacker.any():
            family_logits[attacker] = self.approach_family_attacker(latent[attacker])
        if defender.any():
            family_logits[defender] = self.approach_family_defender(latent[defender])
        placement = (features * self.approach_move_weights[side, None, :]).sum(2)
        move_logits = logits + placement * move.to(logits.dtype)
        move_normalizer = move_logits.masked_fill(~move, -1e9).logsumexp(1)
        skip_normalizer = logits.masked_fill(~skip, -1e9).logsumexp(1)
        family_log_probs = torch.log_softmax(
            torch.stack((move_normalizer, skip_normalizer), dim=1) + family_logits, dim=1)
        move_scores = move_logits - move_normalizer[:, None] + family_log_probs[:, 0, None]
        skip_scores = logits - skip_normalizer[:, None] + family_log_probs[:, 1, None]
        scoped = eligible[:, None]
        logits = torch.where(scoped & move, move_scores, logits)
        logits = torch.where(scoped & skip, skip_scores, logits)
        return logits, value


class ApproachFamilyV2CandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = ApproachFamilyV2CandidateNetworks

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        for name in ("approach_family_attacker", "approach_family_defender"):
            layer = getattr(self.mlp_extractor, name)
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.mlp_extractor.approach_move_weights)


class ApproachFamilyV3CandidateNetworks(ApproachFamilyV2CandidateNetworks):
    """Condition MOVE placement corrections on state context and geometry."""

    move_input_dim = 32 + 3

    def __init__(self):
        super().__init__()
        del self.approach_move_weights
        self.approach_move_weights = nn.Parameter(torch.zeros(2, self.move_input_dim))

    def move_inputs(self, latent, features):
        return torch.cat((latent[:, None, :].expand(-1, MAX_ACTIONS, -1), features), dim=2)

    def approach_prior(self, scores):
        return scores

    def forward(self, obs):
        logits, value = ContactRankingCandidateNetworks.forward(self, obs)
        eligible, side, skip, move, features = self.approach_features(obs)
        context, _ = self.features(obs)
        latent = self.context_net(context)
        family_logits = obs.new_zeros((len(obs), 2))
        attacker = side == 0
        defender = ~attacker
        if attacker.any():
            family_logits[attacker] = self.approach_family_attacker(latent[attacker])
        if defender.any():
            family_logits[defender] = self.approach_family_defender(latent[defender])
        move_inputs = self.move_inputs(latent, features)
        placement = (move_inputs * self.approach_move_weights[side, None, :]).sum(2)
        approach_logits = self.approach_prior(logits)
        move_logits = approach_logits + placement * move.to(logits.dtype)
        move_normalizer = move_logits.masked_fill(~move, -1e9).logsumexp(1)
        skip_normalizer = approach_logits.masked_fill(~skip, -1e9).logsumexp(1)
        family_log_probs = torch.log_softmax(
            self.approach_prior(torch.stack((move_normalizer, skip_normalizer), dim=1)) + family_logits, dim=1)
        move_scores = move_logits - move_normalizer[:, None] + family_log_probs[:, 0, None]
        skip_scores = approach_logits - skip_normalizer[:, None] + family_log_probs[:, 1, None]
        scoped = eligible[:, None]
        logits = torch.where(scoped & move, move_scores, logits)
        logits = torch.where(scoped & skip, skip_scores, logits)
        return logits, value


class ApproachFamilyV3CandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = ApproachFamilyV3CandidateNetworks

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        for name in ("approach_family_attacker", "approach_family_defender"):
            layer = getattr(self.mlp_extractor, name)
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.mlp_extractor.approach_move_weights)


class ApproachFamilyV4CandidateNetworks(ApproachFamilyV3CandidateNetworks):
    """Let state context change relative MOVE placement scores.

    Concatenating context with geometry adds the same context offset to every
    MOVE. Products instead let each context coordinate change the slope of
    each geometric feature. The v3 checkpoint behavior remains available.
    """

    move_input_dim = (32 + 1) * 3

    def move_inputs(self, latent, features):
        interactions = latent[:, None, :, None] * features[:, :, None, :]
        return torch.cat((features, interactions.flatten(2)), dim=2)


class ApproachFamilyV4CandidateActorCriticPolicy(ApproachFamilyV3CandidateActorCriticPolicy):
    network_class = ApproachFamilyV4CandidateNetworks


class ApproachFamilyV5CandidateNetworks(ApproachFamilyV4CandidateNetworks):
    """Allow a balanced, uniform approach start while keeping contact scores."""

    def __init__(self):
        super().__init__()
        self.approach_prior_scale = nn.Parameter(torch.ones(()), requires_grad=False)

    def approach_prior(self, scores):
        return scores * self.approach_prior_scale


class ApproachFamilyV5CandidateActorCriticPolicy(ApproachFamilyV3CandidateActorCriticPolicy):
    network_class = ApproachFamilyV5CandidateNetworks


class ApproachFamilyV6CandidateNetworks(ApproachFamilyV5CandidateNetworks):
    """Distinguish approach directions and allow an interior distance preference."""

    move_input_dim = (32 + 1) * 6

    def approach_features(self, obs):
        eligible, side, skip, move, features = super().approach_features(obs)
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        enemy = (units * ((units[:, :, 1] > 0) & (units[:, :, 2] < 0)).unsqueeze(-1)).sum(1)
        enemy_cells = (enemy[:, 10] * 99).round().long().sub(1).clamp(0, 98)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
        destinations = (actions[:, :, ACTION_NAMES.index("target_cell")] * 99).round().long().sub(1).clamp(0, 98)
        coordinates = RelativeInvariantSideV2CandidateNetworks._coordinates
        offsets = (coordinates(destinations) - coordinates(enemy_cells)[:, None, :]) / 15.
        features = torch.cat((features, features[:, :, 1:2].square(), offsets.to(obs.dtype)), dim=2)
        return eligible, side, skip, move, features


class ApproachFamilyV6CandidateActorCriticPolicy(ApproachFamilyV3CandidateActorCriticPolicy):
    network_class = ApproachFamilyV6CandidateNetworks

    def __init__(self, *args, approach_family_decode=False, **kwargs):
        self.approach_family_decode = approach_family_decode
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self):
        parameters = super()._get_constructor_parameters()
        parameters["approach_family_decode"] = self.approach_family_decode
        return parameters

    def _deterministic_actions(self, obs, distribution):
        actions = distribution.get_actions(deterministic=True)
        if not self.approach_family_decode:
            return actions
        eligible, _, skip, move, _ = self.mlp_extractor.approach_features(obs)
        probabilities = distribution.distribution.probs
        # Use masked probabilities; a missing legal family keeps candidate mode.
        skip = skip & (probabilities > 0)
        move = move & (probabilities > 0)
        eligible = eligible & skip.any(1) & move.any(1)
        eligible &= ((skip | move) | (probabilities == 0)).all(1)
        move_mass = probabilities.masked_fill(~move, 0).sum(1)
        skip_mass = probabilities.masked_fill(~skip, 0).sum(1)
        # A balanced float32 start can differ by a few ulps; ties choose SKIP.
        choose_move = move_mass > skip_mass + 1e-6
        family = torch.where(choose_move[:, None], move, skip)
        selected = probabilities.masked_fill(~family, -1).argmax(1)
        return torch.where(eligible, selected, actions)

    def _predict(self, observation, deterministic=False, action_masks=None):
        distribution = self.get_distribution(observation, action_masks)
        return (self._deterministic_actions(observation, distribution) if deterministic
                else distribution.get_actions(deterministic=False))

    def forward(self, obs, deterministic=False, action_masks=None):
        actions, values, log_prob = super().forward(obs, deterministic, action_masks)
        if deterministic and self.approach_family_decode:
            distribution = self.get_distribution(obs, action_masks)
            actions = self._deterministic_actions(obs, distribution)
            log_prob = distribution.log_prob(actions)
        return actions, values, log_prob


class ApproachFamilyV7CandidateNetworks(ApproachFamilyV6CandidateNetworks):
    """Allow an interior preference along both relative hex axes."""

    move_input_dim = (32 + 1) * 9

    def approach_features(self, obs):
        eligible, side, skip, move, features = super().approach_features(obs)
        offsets = features[:, :, 4:6]
        quadratic = torch.cat((offsets.square(), (offsets[:, :, :1] * offsets[:, :, 1:2])), dim=2)
        return eligible, side, skip, move, torch.cat((features, quadratic), dim=2)


class ApproachFamilyV7CandidateActorCriticPolicy(ApproachFamilyV6CandidateActorCriticPolicy):
    network_class = ApproachFamilyV7CandidateNetworks

    def __init__(self, *args, approach_value_residual=False, **kwargs):
        self.approach_value_residual = approach_value_residual
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        if self.approach_value_residual:
            # A separate state baseline leaves every inherited critic weight intact.
            self.approach_value_attacker = nn.Linear(117, 1)
            self.approach_value_defender = nn.Linear(117, 1)
            for layer in (self.approach_value_attacker, self.approach_value_defender):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
            self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        parameters = super()._get_constructor_parameters()
        parameters["approach_value_residual"] = self.approach_value_residual
        return parameters

    def _approach_values(self, obs):
        eligible, side, *_ = self.mlp_extractor.approach_features(obs)
        context, _ = self.mlp_extractor.features(obs)
        residual = torch.where(side[:, None] == 0, self.approach_value_attacker(context),
                               self.approach_value_defender(context))
        return torch.where(eligible[:, None], residual, torch.zeros_like(residual))

    def forward(self, obs, deterministic=False, action_masks=None):
        actions, values, log_prob = super().forward(obs, deterministic, action_masks)
        if self.approach_value_residual:
            values = values + self._approach_values(obs)
        return actions, values, log_prob

    def evaluate_actions(self, obs, actions, action_masks=None):
        values, log_prob, entropy = super().evaluate_actions(obs, actions, action_masks)
        if self.approach_value_residual:
            values = values + self._approach_values(obs)
        return values, log_prob, entropy

    def predict_values(self, obs):
        values = super().predict_values(obs)
        return values + self._approach_values(obs) if self.approach_value_residual else values


class ApproachFamilyV8CandidateNetworks(ApproachFamilyV7CandidateNetworks):
    """Add current-side initiative facts only to the isolated family heads."""

    family_input_dim = 32 + 4

    def __init__(self):
        super().__init__()
        self.approach_family_attacker = nn.Linear(self.family_input_dim, 2)
        self.approach_family_defender = nn.Linear(self.family_input_dim, 2)

    def approach_tempo_features(self, obs):
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        alive = units[:, :, 1] > 0
        current = alive & (units[:, :, 3] > 0)
        enemy = alive & (units[:, :, 2] < 0)
        current_rank = (units[:, :, 94] * current).sum(1) / 40.
        enemy_rank = (units[:, :, 94] * enemy).sum(1) / 40.
        current_speed = (units[:, :, 18] * current).sum(1) / 20.
        enemy_speed = (units[:, :, 18] * enemy).sum(1) / 20.
        return torch.stack((current_rank, enemy_rank, current_speed, enemy_speed), dim=1)

    def _family_inputs(self, latent, obs):
        return torch.cat((latent, self.approach_tempo_features(obs)), dim=1)

    def forward(self, obs):
        logits, value = ContactRankingCandidateNetworks.forward(self, obs)
        eligible, side, skip, move, features = self.approach_features(obs)
        context, _ = self.features(obs)
        latent = self.context_net(context)
        family_inputs = self._family_inputs(latent, obs)
        family_logits = obs.new_zeros((len(obs), 2))
        attacker = side == 0
        defender = ~attacker
        if attacker.any():
            family_logits[attacker] = self.approach_family_attacker(family_inputs[attacker])
        if defender.any():
            family_logits[defender] = self.approach_family_defender(family_inputs[defender])
        move_inputs = self.move_inputs(latent, features)
        placement = (move_inputs * self.approach_move_weights[side, None, :]).sum(2)
        approach_logits = self.approach_prior(logits)
        move_logits = approach_logits + placement * move.to(logits.dtype)
        move_normalizer = move_logits.masked_fill(~move, -1e9).logsumexp(1)
        skip_normalizer = approach_logits.masked_fill(~skip, -1e9).logsumexp(1)
        family_log_probs = torch.log_softmax(
            self.approach_prior(torch.stack((move_normalizer, skip_normalizer), dim=1)) + family_logits, dim=1)
        move_scores = move_logits - move_normalizer[:, None] + family_log_probs[:, 0, None]
        skip_scores = approach_logits - skip_normalizer[:, None] + family_log_probs[:, 1, None]
        scoped = eligible[:, None]
        logits = torch.where(scoped & move, move_scores, logits)
        logits = torch.where(scoped & skip, skip_scores, logits)
        return logits, value


class ApproachFamilyV8CandidateActorCriticPolicy(ApproachFamilyV7CandidateActorCriticPolicy):
    network_class = ApproachFamilyV8CandidateNetworks

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        for name in ("approach_family_attacker", "approach_family_defender"):
            layer = getattr(self.mlp_extractor, name)
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)


def migrate_contact_value_policy(model, version="contact_value_v1", approach_value_residual=False):
    """Preserve the complete shared candidate network and add a zero weight."""
    policies = {"contact_value_v1": ContactValueCandidateActorCriticPolicy,
                "contact_value_v2": ContactValueV2CandidateActorCriticPolicy,
                "contact_rank_v1": ContactRankingCandidateActorCriticPolicy,
                "approach_rank_v1": ApproachRankingCandidateActorCriticPolicy,
                "approach_rank_v2": ApproachRankingV2CandidateActorCriticPolicy,
                "approach_rank_v3": ApproachRankingV3CandidateActorCriticPolicy,
                "approach_family_v1": ApproachFamilyCandidateActorCriticPolicy,
                "approach_family_v2": ApproachFamilyV2CandidateActorCriticPolicy,
                "approach_family_v3": ApproachFamilyV3CandidateActorCriticPolicy,
                "approach_family_v4": ApproachFamilyV4CandidateActorCriticPolicy,
                "approach_family_v5": ApproachFamilyV5CandidateActorCriticPolicy,
                "approach_family_v6": ApproachFamilyV6CandidateActorCriticPolicy,
                "approach_family_v7": ApproachFamilyV7CandidateActorCriticPolicy,
                "approach_family_v8": ApproachFamilyV8CandidateActorCriticPolicy}
    if version not in policies or type(model.policy) not in (CandidateActorCriticPolicy, ContactValueCandidateActorCriticPolicy):
        raise ValueError("Contact-value migration expects the original or v1 contact policy and a supported version")
    if approach_value_residual and version not in ("approach_family_v7", "approach_family_v8"):
        raise ValueError("Approach value residual requires the v7 or v8 policy")
    inherited_contact = type(model.policy) is ContactValueCandidateActorCriticPolicy
    if inherited_contact and version != "contact_value_v2":
        raise ValueError("An existing v1 contact policy can only migrate to v2")
    constructor = model.policy._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    if approach_value_residual:
        constructor["approach_value_residual"] = True
    policy = policies[version](**constructor).to(model.device)
    missing, unexpected = policy.load_state_dict(model.policy.state_dict(), strict=False)
    expected_missing = [] if inherited_contact else ["mlp_extractor.contact_gain"]
    if version in ("contact_rank_v1", "approach_rank_v1", "approach_rank_v2", "approach_rank_v3", "approach_family_v1", "approach_family_v2", "approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8"):
        expected_missing.append("mlp_extractor.contact_alignment")
    if version in ("approach_rank_v1", "approach_rank_v2", "approach_rank_v3"):
        expected_missing += ["mlp_extractor.approach_alignment", "mlp_extractor.approach_weights"]
    if version == "approach_rank_v3":
        expected_missing.append("mlp_extractor.approach_placement_alignment")
    if version == "approach_family_v1":
        expected_missing += ["mlp_extractor.approach_family_attacker.weight",
                             "mlp_extractor.approach_family_attacker.bias",
                             "mlp_extractor.approach_family_defender.weight",
                             "mlp_extractor.approach_family_defender.bias"]
    if version == "approach_family_v2":
        expected_missing += ["mlp_extractor.approach_family_attacker.weight",
                             "mlp_extractor.approach_family_attacker.bias",
                             "mlp_extractor.approach_family_defender.weight",
                             "mlp_extractor.approach_family_defender.bias",
                             "mlp_extractor.approach_move_weights"]
    if version in ("approach_family_v3", "approach_family_v4", "approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8"):
        expected_missing += ["mlp_extractor.approach_family_attacker.weight",
                             "mlp_extractor.approach_family_attacker.bias",
                             "mlp_extractor.approach_family_defender.weight",
                             "mlp_extractor.approach_family_defender.bias",
                             "mlp_extractor.approach_move_weights"]
    if version in ("approach_family_v5", "approach_family_v6", "approach_family_v7", "approach_family_v8"):
        expected_missing.append("mlp_extractor.approach_prior_scale")
    if approach_value_residual:
        expected_missing += [f"approach_value_{side}.{field}" for side in ("attacker", "defender")
                             for field in ("weight", "bias")]
    if set(missing) != set(expected_missing) or unexpected:
        raise ValueError(f"Unexpected migration parameters: {missing}, {unexpected}")
    model.policy = policy
    model.policy_class = policies[version]
    if approach_value_residual:
        model.policy_kwargs["approach_value_residual"] = True


class IndependentTimingCandidateNetworks(IndependentSideCandidateNetworks):
    """Independent side heads with normalized turn-order context."""

    extra_context = 4

    def __init__(self):
        super().__init__()
        for name, width in (("context_attacker", 32), ("context_defender", 32),
                            ("critic_attacker", 64), ("critic_defender", 64)):
            module = getattr(self, name)
            input_width = 117 + self.extra_context
            module[0] = nn.Linear(input_width, width)

    def features(self, obs):
        context, rows = super().features(obs)
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        alive = units[:, :, 1] > 0
        current = units[:, :, 3] > 0
        enemy = alive & (units[:, :, 2] < 0)
        timing = torch.stack([
            (units[:, :, 94] * current).sum(1) / 40.,
            (units[:, :, 94] * enemy).sum(1) / 40.,
            (units[:, :, 18] * current).sum(1) / 20.,
            (units[:, :, 18] * enemy).sum(1) / 20.,
        ], 1)
        return torch.cat([context, timing], 1), rows


class IndependentTimingCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = IndependentTimingCandidateNetworks

    def _build(self, lr_schedule):
        self.mlp_extractor = self.network_class()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.mlp_extractor.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
        self.init_weights(self.mlp_extractor.scorer_attacker[-1], gain=0.01)
        self.init_weights(self.mlp_extractor.scorer_defender[-1], gain=0.01)
        self.init_weights(self.value_net, gain=1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class TimingCandidateNetworks(CandidateNetworks):
    """Candidate scorer with the visible action-order timing facts.

    The base curriculum deliberately uses the first 30 unit fields.  This
    version adds only current/enemy turn-order rank and remaining speed; it
    still learns the action score and never changes the legal mask.
    """
    extra_context = 4

    def __init__(self):
        super().__init__()
        self.context_net[0] = nn.Linear(117 + self.extra_context, 32)
        self.critic[0] = nn.Linear(117 + self.extra_context, 64)

    def features(self, obs):
        context, rows = super().features(obs)
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        alive = units[:, :, 1] > 0
        current = units[:, :, 3] > 0
        enemy = alive & (units[:, :, 2] < 0)
        current_rank = (units[:, :, 94] * current).sum(1)
        enemy_rank = (units[:, :, 94] * enemy).sum(1)
        current_speed = (units[:, :, 18] * current).sum(1)
        enemy_speed = (units[:, :, 18] * enemy).sum(1)
        timing = torch.stack([current_rank, enemy_rank, current_speed, enemy_speed], 1)
        return torch.cat([context, timing], 1), rows


class TimingCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = TimingCandidateNetworks

    def _build(self, lr_schedule):
        self.mlp_extractor = self.network_class()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.mlp_extractor.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
        self.init_weights(self.mlp_extractor.scorer[-1], gain=0.01)
        self.init_weights(self.value_net, gain=1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class DecisionCandidateNetworks(CandidateNetworks):
    """Add summaries of the currently legal attack alternatives to context."""
    extra_context = 8

    def __init__(self):
        super().__init__()
        self.context_net[0] = nn.Linear(117 + self.extra_context, 32)
        self.critic[0] = nn.Linear(117 + self.extra_context, 64)

    def features(self, obs):
        context, rows = super().features(obs)
        actions = obs[:, ACTION_OFFSET:].reshape(-1, MAX_ACTIONS, ACTION_FEATURES)
        attack = actions[:, :, 3] > 0
        damage = actions[:, :, 13]
        retaliation = actions[:, :, 14]
        kills = actions[:, :, 15]
        large = actions.new_full(damage.shape, 2.)
        max_damage = torch.where(attack, damage, actions.new_zeros(damage.shape)).max(1).values
        min_retaliation = torch.where(attack, retaliation, large).min(1).values
        best_net = torch.where(attack, damage - retaliation, actions.new_full(damage.shape, -2.)).max(1).values
        best_kill = torch.where(attack, kills, actions.new_zeros(kills.shape)).max(1).values
        has_attack = attack.any(1).to(obs.dtype)
        has_stationary_attack = (attack & (actions[:, :, 8] == 0)).any(1).to(obs.dtype)
        attack_count = attack.to(obs.dtype).sum(1).clamp(max=16) / 16
        skip_available = (actions[:, :, 1] > 0).any(1).to(obs.dtype)
        summary = torch.stack([max_damage, min_retaliation, best_net, best_kill,
                               has_attack, has_stationary_attack, attack_count,
                               skip_available], 1)
        return torch.cat([context, summary], 1), rows


class DecisionCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = DecisionCandidateNetworks

    def _build(self, lr_schedule):
        self.mlp_extractor = self.network_class()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.mlp_extractor.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
        self.init_weights(self.mlp_extractor.scorer[-1], gain=0.01)
        self.init_weights(self.value_net, gain=1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class ExchangeCandidateNetworks(CandidateNetworks):
    """Visible single-stack damage/HP relations available to SKIP as context.

    This version computes mechanics only, never a preferred action or DP value.
    Its extra context is zero outside ordinary narrow, hero-less melee duels.
    """
    extra_context = 14

    def __init__(self):
        super().__init__()
        self.context_net[0] = nn.Linear(117 + self.extra_context, 32)
        self.critic[0] = nn.Linear(117 + self.extra_context, 64)

    def _extra_features(self, obs):
        context, rows = super().features(obs)
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        living = units[:, :, 1] > 0
        current = (units * units[:, :, 3:4]).sum(1)
        enemy_mask = living & (units[:, :, 2] < 0)
        enemy = (units * enemy_mask.unsqueeze(-1)).sum(1)
        relations = obs[:, RELATION_OFFSET:SPELL_OFFSET].reshape(-1, MAX_UNITS, 12)
        enemy_relation = (relations * enemy_mask.unsqueeze(-1)).sum(1)

        def decode(value, cap):
            return torch.expm1(value * np.log1p(cap)).round().clamp(min=1)

        own_hp, enemy_hp = decode(current[:, 7], 1e6), decode(enemy[:, 7], 1e6)
        own_count, enemy_count = decode(current[:, 5], 10000), decode(enemy[:, 5], 10000)
        own_delta = ((current[:, 19] - enemy[:, 20]) * 100).round()
        enemy_delta = ((enemy[:, 19] - current[:, 20]) * 100).round()
        own_modifier = 1 + torch.where(own_delta > 0, .1 * own_delta.clamp(max=20), .05 * own_delta.clamp(min=-16))
        enemy_modifier = 1 + torch.where(enemy_delta > 0, .1 * enemy_delta.clamp(max=20), .05 * enemy_delta.clamp(min=-16))
        own_damage = torch.floor(torch.stack([decode(current[:, i], 10000) for i in (22, 23)], 1) * own_modifier[:, None]).clamp(min=1)
        enemy_damage = torch.floor(torch.stack([decode(enemy[:, i], 10000) for i in (22, 23)], 1) * enemy_modifier[:, None]).clamp(min=1)
        extra = torch.stack([own_hp / (own_hp + enemy_hp), own_count / (own_count + enemy_count),
                             (own_count / 48).clamp(max=1), (enemy_count / 48).clamp(max=1),
                             current[:, 9], enemy[:, 9],
                             (own_damage[:, 0] / enemy_hp).clamp(max=2) / 2,
                             (own_damage[:, 1] / enemy_hp).clamp(max=2) / 2,
                             (enemy_damage[:, 0] / own_hp).clamp(max=2) / 2,
                             (enemy_damage[:, 1] / own_hp).clamp(max=2) / 2,
                             enemy_relation[:, 2], enemy_relation[:, 9],
                             enemy[:, 28], current[:, 94] - enemy[:, 94]], 1)
        ordinary = (living.sum(1) == 2) & (enemy_mask.sum(1) == 1)
        ordinary &= ~((units[:, :, [12, 14, 15]] > 0).any(2) & living).any(1)
        ordinary &= ~((units[:, :, 25:27] != 0).any(2) & living).any(1)
        ordinary &= ~((units[:, :, 30:77] != 0).any(2) & living).any(1)
        ordinary &= obs[:, GLOBAL_OFFSET + 3] == 0
        ordinary &= (obs[:, GLOBAL_OFFSET + 24] == 0) & (obs[:, GLOBAL_OFFSET + 35] == 0)
        extra = extra * ordinary[:, None]
        return context, rows, extra, ordinary, own_hp, enemy_hp

    def features(self, obs):
        context, rows, extra, _, _, _ = self._extra_features(obs)
        return torch.cat([context, extra], 1), rows


class ExchangeCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = ExchangeCandidateNetworks


class TacticalCandidateNetworks(ExchangeCandidateNetworks):
    def __init__(self):
        super().__init__()
        self.scorer[0] = nn.Linear(100 + self.extra_context, 64)

    def features(self, obs):
        context, rows = super().features(obs)
        direct = context[:, 117:][:, None, :].expand(-1, MAX_ACTIONS, -1)
        return context, torch.cat([rows, direct], 2)


class TacticalCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = TacticalCandidateNetworks


class ExchangeAwareTacticalCandidateNetworks(ExchangeCandidateNetworks):
    """Tactical scorer with a small, mechanics-only contact value context.

    The values come from the restricted swordsman exchange model and are zero
    outside ordinary two-stack, hero-less contact.  They are observations for
    the scorer, never an action mask or a copied Rule AI action.
    """
    extra_context = 18

    def __init__(self):
        super().__init__()
        self.scorer[0] = nn.Linear(100 + self.extra_context, 64)

    def _extra_features(self, obs):
        context, rows, extra, ordinary, own_hp, enemy_hp = super()._extra_features(obs)
        values = torch.as_tensor(swordsman_action_values(), dtype=obs.dtype, device=obs.device)
        own_index = own_hp.long().clamp(min=0, max=1200)
        enemy_index = enemy_hp.long().clamp(min=0, max=1200)
        action_values = values[:, own_index, enemy_index].transpose(0, 1)
        # [attack value, skip value, signed skip advantage, contact marker].
        exchange = torch.cat([action_values, action_values[:, 1:2] - action_values[:, 0:1],
                              ordinary[:, None].to(obs.dtype)], 1)
        exchange = exchange * ordinary[:, None].to(obs.dtype)
        return context, rows, torch.cat([extra, exchange], 1), ordinary, own_hp, enemy_hp

    def features(self, obs):
        context, rows, extra, _, _, _ = self._extra_features(obs)
        context = torch.cat([context, extra], 1)
        direct = context[:, 117:][:, None, :].expand(-1, MAX_ACTIONS, -1)
        return context, torch.cat([rows, direct], 2)


class ExchangeAwareTacticalCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = ExchangeAwareTacticalCandidateNetworks


class IndependentExchangeAwareTacticalCandidateNetworks(ExchangeAwareTacticalCandidateNetworks):
    """Independent side heads over the mechanics-aware tactical features."""

    def __init__(self):
        super().__init__()
        base_context, base_scorer, base_critic = self.context_net, self.scorer, self.critic
        del self.context_net, self.scorer, self.critic
        self.context_attacker = base_context
        self.context_defender = copy.deepcopy(base_context)
        self.scorer_attacker = base_scorer
        self.scorer_defender = copy.deepcopy(base_scorer)
        self.critic_attacker = base_critic
        self.critic_defender = copy.deepcopy(base_critic)

    def forward(self, obs):
        context, rows = self.features(obs)
        present = rows[:, :, 0] > 0
        side_is_attacker = context[:, 92] > .5
        logits = obs.new_zeros((len(obs), MAX_ACTIONS))
        values = obs.new_zeros((len(obs), self.latent_dim_vf))
        if present.any():
            attacker_context = self.context_attacker(context)
            defender_context = self.context_defender(context)
            attacker_rows = present & side_is_attacker[:, None]
            defender_rows = present & ~side_is_attacker[:, None]
            if attacker_rows.any():
                logits[attacker_rows] = self.scorer_attacker(
                    torch.cat([attacker_context[:, None, :].expand(-1, MAX_ACTIONS, -1), rows], 2)[attacker_rows]
                ).squeeze(-1)
            if defender_rows.any():
                logits[defender_rows] = self.scorer_defender(
                    torch.cat([defender_context[:, None, :].expand(-1, MAX_ACTIONS, -1), rows], 2)[defender_rows]
                ).squeeze(-1)
            values[side_is_attacker] = self.critic_attacker(context[side_is_attacker])
            values[~side_is_attacker] = self.critic_defender(context[~side_is_attacker])
        return logits, values

    def forward_actor(self, obs):
        return self.forward(obs)[0]

    def forward_critic(self, obs):
        return self.forward(obs)[1]


class IndependentExchangeAwareTacticalCandidateActorCriticPolicy(CandidateActorCriticPolicy):
    network_class = IndependentExchangeAwareTacticalCandidateNetworks

    def _build(self, lr_schedule):
        self.mlp_extractor = self.network_class()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        self.mlp_extractor.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
        self.init_weights(self.mlp_extractor.scorer_attacker[-1], gain=0.01)
        self.init_weights(self.mlp_extractor.scorer_defender[-1], gain=0.01)
        self.init_weights(self.value_net, gain=1)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


def migrate_exchange_policy(model, version="exchange_v1"):
    """Copy old weights with zero extra inputs; reset the incompatible optimizer."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("Migration expects the original shared candidate policy")
    previous = model.policy
    policy_class = {"exchange_v1": ExchangeCandidateActorCriticPolicy, "exchange_v2": TacticalCandidateActorCriticPolicy,
                    "exchange_v3": ExchangeAwareTacticalCandidateActorCriticPolicy,
                    "exchange_v4": IndependentExchangeAwareTacticalCandidateActorCriticPolicy}[version]
    constructor = previous._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    policy = policy_class(**constructor).to(model.device)
    inherited = previous.state_dict()
    expanded = policy.state_dict()
    if version == "exchange_v4":
        branch_map = {
            "mlp_extractor.context_net": ("mlp_extractor.context_attacker", "mlp_extractor.context_defender"),
            "mlp_extractor.scorer": ("mlp_extractor.scorer_attacker", "mlp_extractor.scorer_defender"),
            "mlp_extractor.critic": ("mlp_extractor.critic_attacker", "mlp_extractor.critic_defender"),
        }
        for name, value in inherited.items():
            matched = False
            for source, targets in branch_map.items():
                if name == source or name.startswith(source + "."):
                    suffix = name[len(source):]
                    for target in targets:
                        key = target + suffix
                        if key not in expanded:
                            raise ValueError(f"Unexpected incompatible parameter: {name} -> {key}")
                        if expanded[key].shape == value.shape:
                            expanded[key].copy_(value)
                        elif key.endswith(".0.weight"):
                            expanded[key].zero_()
                            expanded[key][:, :value.shape[1]].copy_(value)
                        else:
                            raise ValueError(f"Unexpected incompatible parameter: {name} -> {key}")
                    matched = True
                    break
            if not matched:
                if name in expanded and expanded[name].shape == value.shape:
                    expanded[name].copy_(value)
                else:
                    raise ValueError(f"Unexpected incompatible parameter: {name}")
        policy.load_state_dict(expanded)
        model.policy = policy
        model.policy_class = policy_class
        return
    for name, value in inherited.items():
        if value.shape == expanded[name].shape:
            expanded[name].copy_(value)
        elif name in ("mlp_extractor.context_net.0.weight", "mlp_extractor.critic.0.weight", "mlp_extractor.scorer.0.weight"):
            expanded[name].zero_()
            expanded[name][:, :value.shape[1]].copy_(value)
        else:
            raise ValueError(f"Unexpected incompatible parameter: {name}")
    policy.load_state_dict(expanded)
    model.policy = policy
    model.policy_class = policy_class


def migrate_side_policy(model):
    """Migrate the original candidate scorer into two perspective heads."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("Side migration expects the original shared candidate policy")
    previous = model.policy
    constructor = previous._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    policy = SideCandidateActorCriticPolicy(**constructor).to(model.device)
    inherited = previous.state_dict()
    expanded = policy.state_dict()
    for name, value in inherited.items():
        if name == "mlp_extractor.scorer.0.weight":
            for target in ("mlp_extractor.scorer_attacker.0.weight", "mlp_extractor.scorer_defender.0.weight"):
                expanded[target].copy_(value)
        elif name == "mlp_extractor.scorer.0.bias":
            for target in ("mlp_extractor.scorer_attacker.0.bias", "mlp_extractor.scorer_defender.0.bias"):
                expanded[target].copy_(value)
        elif name == "mlp_extractor.scorer.2.weight":
            for target in ("mlp_extractor.scorer_attacker.2.weight", "mlp_extractor.scorer_defender.2.weight"):
                expanded[target].copy_(value)
        elif name == "mlp_extractor.scorer.2.bias":
            for target in ("mlp_extractor.scorer_attacker.2.bias", "mlp_extractor.scorer_defender.2.bias"):
                expanded[target].copy_(value)
        elif name == "mlp_extractor.scorer.4.weight":
            for target in ("mlp_extractor.scorer_attacker.4.weight", "mlp_extractor.scorer_defender.4.weight"):
                expanded[target].copy_(value)
        elif name == "mlp_extractor.scorer.4.bias":
            for target in ("mlp_extractor.scorer_attacker.4.bias", "mlp_extractor.scorer_defender.4.bias"):
                expanded[target].copy_(value)
        elif name in expanded and value.shape == expanded[name].shape:
            expanded[name].copy_(value)
        else:
            raise ValueError(f"Unexpected incompatible parameter: {name}")
    policy.load_state_dict(expanded)
    model.policy = policy
    model.policy_class = SideCandidateActorCriticPolicy


def migrate_independent_side_policy(model):
    """Duplicate the original candidate network for independent side heads."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("Independent-side migration expects the original shared candidate policy")
    previous = model.policy
    constructor = previous._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    policy = IndependentSideCandidateActorCriticPolicy(**constructor).to(model.device)
    inherited = previous.state_dict()
    expanded = policy.state_dict()
    mappings = {
        "mlp_extractor.context_net": ("mlp_extractor.context_attacker", "mlp_extractor.context_defender"),
        "mlp_extractor.scorer": ("mlp_extractor.scorer_attacker", "mlp_extractor.scorer_defender"),
        "mlp_extractor.critic": ("mlp_extractor.critic_attacker", "mlp_extractor.critic_defender"),
    }
    for name, value in inherited.items():
        matched = False
        for source, target_prefixes in mappings.items():
            if name == source or name.startswith(source + "."):
                suffix = name[len(source):]
                for target in target_prefixes:
                    key = target + suffix
                    if key not in expanded or expanded[key].shape != value.shape:
                        raise ValueError(f"Unexpected incompatible parameter: {name} -> {key}")
                    expanded[key].copy_(value)
                matched = True
                break
        if matched:
            continue
        if name in expanded and value.shape == expanded[name].shape:
            expanded[name].copy_(value)
        else:
            raise ValueError(f"Unexpected incompatible parameter: {name}")
    policy.load_state_dict(expanded)
    model.policy = policy
    model.policy_class = IndependentSideCandidateActorCriticPolicy


def migrate_independent_timing_policy(model):
    """Duplicate the original candidate network and add zeroed timing inputs."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("Independent-timing migration expects the original candidate policy")
    previous = model.policy
    constructor = previous._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    policy = IndependentTimingCandidateActorCriticPolicy(**constructor).to(model.device)
    inherited = previous.state_dict()
    expanded = policy.state_dict()
    mappings = {
        "mlp_extractor.context_net": ("mlp_extractor.context_attacker", "mlp_extractor.context_defender"),
        "mlp_extractor.scorer": ("mlp_extractor.scorer_attacker", "mlp_extractor.scorer_defender"),
        "mlp_extractor.critic": ("mlp_extractor.critic_attacker", "mlp_extractor.critic_defender"),
    }
    for name, value in inherited.items():
        matched = False
        for source, targets in mappings.items():
            if name == source or name.startswith(source + "."):
                suffix = name[len(source):]
                for target in targets:
                    key = target + suffix
                    if key.endswith(".0.weight"):
                        expanded[key].zero_()
                        expanded[key][:, :value.shape[1]].copy_(value)
                    elif key not in expanded or expanded[key].shape != value.shape:
                        raise ValueError(f"Unexpected incompatible parameter: {name} -> {key}")
                    else:
                        expanded[key].copy_(value)
                matched = True
                break
        if matched:
            continue
        if name in expanded and value.shape == expanded[name].shape:
            expanded[name].copy_(value)
        else:
            raise ValueError(f"Unexpected incompatible parameter: {name}")
    policy.load_state_dict(expanded)
    model.policy = policy
    model.policy_class = IndependentTimingCandidateActorCriticPolicy


def migrate_invariant_side_policy(model):
    """Duplicate the original candidate network and ignore absolute cells."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("Invariant-side migration expects the original candidate policy")
    previous = model.policy
    constructor = previous._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    policy = InvariantSideCandidateActorCriticPolicy(**constructor).to(model.device)
    inherited = previous.state_dict()
    expanded = policy.state_dict()
    mappings = {
        "mlp_extractor.context_net": ("mlp_extractor.context_attacker", "mlp_extractor.context_defender"),
        "mlp_extractor.scorer": ("mlp_extractor.scorer_attacker", "mlp_extractor.scorer_defender"),
        "mlp_extractor.critic": ("mlp_extractor.critic_attacker", "mlp_extractor.critic_defender"),
    }
    for name, value in inherited.items():
        matched = False
        for source, targets in mappings.items():
            if name == source or name.startswith(source + "."):
                suffix = name[len(source):]
                for target in targets:
                    key = target + suffix
                    if key not in expanded or expanded[key].shape != value.shape:
                        raise ValueError(f"Unexpected incompatible parameter: {name} -> {key}")
                    expanded[key].copy_(value)
                matched = True
                break
        if matched:
            continue
        if name in expanded and value.shape == expanded[name].shape:
            expanded[name].copy_(value)
        else:
            raise ValueError(f"Unexpected incompatible parameter: {name}")
    policy.load_state_dict(expanded)
    model.policy = policy
    model.policy_class = InvariantSideCandidateActorCriticPolicy


def migrate_relative_invariant_side_policy(model, version="side_relative_v1"):
    """Migrate the shared scorer and add zeroed relative placement inputs."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("Relative-invariant migration expects the original candidate policy")
    previous = model.policy
    constructor = previous._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    policy_class = {"side_relative_v1": RelativeInvariantSideCandidateActorCriticPolicy,
                    "side_relative_v2": RelativeInvariantSideV2CandidateActorCriticPolicy,
                    "side_relative_family_v1": RelativeFamilyCandidateActorCriticPolicy}[version]
    policy = policy_class(**constructor).to(model.device)
    inherited = previous.state_dict()
    expanded = policy.state_dict()
    mappings = {
        "mlp_extractor.context_net": ("mlp_extractor.context_attacker", "mlp_extractor.context_defender"),
        "mlp_extractor.scorer": ("mlp_extractor.scorer_attacker", "mlp_extractor.scorer_defender"),
        "mlp_extractor.critic": ("mlp_extractor.critic_attacker", "mlp_extractor.critic_defender"),
    }
    for name, value in inherited.items():
        matched = False
        for source, targets in mappings.items():
            if name == source or name.startswith(source + "."):
                suffix = name[len(source):]
                for target in targets:
                    key = target + suffix
                    if key not in expanded:
                        raise ValueError(f"Unexpected incompatible parameter: {name} -> {key}")
                    if key.endswith(".0.weight") and expanded[key].shape[1] == value.shape[1] + 4:
                        expanded[key].zero_()
                        expanded[key][:, :value.shape[1]].copy_(value)
                    elif expanded[key].shape == value.shape:
                        expanded[key].copy_(value)
                    else:
                        raise ValueError(f"Unexpected incompatible parameter: {name} -> {key}")
                matched = True
                break
        if matched:
            continue
        if name in expanded and expanded[name].shape == value.shape:
            expanded[name].copy_(value)
        else:
            raise ValueError(f"Unexpected incompatible parameter: {name}")
    policy.load_state_dict(expanded)
    model.policy = policy
    model.policy_class = policy_class


def migrate_unit_geometry_policy(model):
    """Split the shared PPO into side heads and add zero-initialized MOVE inputs."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("Unit-geometry migration expects the original candidate policy")
    previous = model.policy
    constructor = previous._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    policy = UnitGeometryCandidateActorCriticPolicy(**constructor).to(model.device)
    inherited = previous.state_dict()
    expanded = policy.state_dict()
    mappings = {
        "mlp_extractor.context_net": ("mlp_extractor.context_attacker", "mlp_extractor.context_defender"),
        "mlp_extractor.scorer": ("mlp_extractor.scorer_attacker", "mlp_extractor.scorer_defender"),
        "mlp_extractor.critic": ("mlp_extractor.critic_attacker", "mlp_extractor.critic_defender"),
    }
    for name, value in inherited.items():
        matched = False
        for source, targets in mappings.items():
            if name == source or name.startswith(source + "."):
                suffix = name[len(source):]
                for target in targets:
                    key = target + suffix
                    if key not in expanded:
                        raise ValueError(f"Unexpected incompatible parameter: {name} -> {key}")
                    if key.endswith(".0.weight") and expanded[key].shape[1] == value.shape[1] + 2:
                        expanded[key].zero_()
                        expanded[key][:, :value.shape[1]].copy_(value)
                    elif expanded[key].shape == value.shape:
                        expanded[key].copy_(value)
                    else:
                        raise ValueError(f"Unexpected incompatible parameter: {name} -> {key}")
                matched = True
                break
        if matched:
            continue
        if name in expanded and expanded[name].shape == value.shape:
            expanded[name].copy_(value)
        else:
            raise ValueError(f"Unexpected incompatible parameter: {name}")
    policy.load_state_dict(expanded)
    model.policy = policy
    model.policy_class = UnitGeometryCandidateActorCriticPolicy


def migrate_timing_policy(model):
    """Migrate the original candidate policy and add zeroed timing inputs."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("Timing migration expects the original shared candidate policy")
    previous = model.policy
    constructor = previous._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    policy = TimingCandidateActorCriticPolicy(**constructor).to(model.device)
    inherited = previous.state_dict()
    expanded = policy.state_dict()
    for name, value in inherited.items():
        if name in expanded and value.shape == expanded[name].shape:
            expanded[name].copy_(value)
        elif name in ("mlp_extractor.context_net.0.weight", "mlp_extractor.critic.0.weight"):
            expanded[name].zero_()
            expanded[name][:, :value.shape[1]].copy_(value)
        else:
            raise ValueError(f"Unexpected incompatible parameter: {name}")
    policy.load_state_dict(expanded)
    model.policy = policy
    model.policy_class = TimingCandidateActorCriticPolicy


def migrate_decision_policy(model):
    """Migrate the original candidate policy and add zeroed action summaries."""
    if type(model.policy) is not CandidateActorCriticPolicy:
        raise ValueError("Decision migration expects the original shared candidate policy")
    previous = model.policy
    constructor = previous._get_constructor_parameters()
    constructor["lr_schedule"] = model.lr_schedule
    policy = DecisionCandidateActorCriticPolicy(**constructor).to(model.device)
    inherited = previous.state_dict()
    expanded = policy.state_dict()
    for name, value in inherited.items():
        if name in expanded and value.shape == expanded[name].shape:
            expanded[name].copy_(value)
        elif name in ("mlp_extractor.context_net.0.weight", "mlp_extractor.critic.0.weight"):
            expanded[name].zero_()
            expanded[name][:, :value.shape[1]].copy_(value)
        else:
            raise ValueError(f"Unexpected incompatible parameter: {name}")
    policy.load_state_dict(expanded)
    model.policy = policy
    model.policy_class = DecisionCandidateActorCriticPolicy
