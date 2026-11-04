"""Opt-in relational branch; the original large policy and its keys stay intact.

Edges contain relative x/y, true hex distance, allegiance and remaining mobility.
Messages also depend on both units' encoded identities. Geometry alone, pooled
over anonymous pairs, would lose the very identity/position relation we need.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from candidate_policy import HEX
from large_candidate_policy import LargeCandidateNetworks, LargeCandidatePolicy, mlp
from vt2_observation import GLOBAL_OFFSET, OBS_DIM, MAX_ACTIONS


class SpatialLargeCandidateNetworks(LargeCandidateNetworks):
    def __init__(self, action_attention=False, width=1024):
        super().__init__(action_attention=action_attention, width=width)
        self.use_spatial = True
        self.pair_encoder = mlp(6, 32, 32)
        self.spatial_query = nn.Linear(256, 32)
        self.spatial_key = nn.Linear(256, 32)
        self.spatial_value = nn.Linear(256, 64)
        self.spatial_unit_encoder = mlp(256 + 64 + 32, 128)
        self.context_net_spatial = nn.Sequential(nn.Linear(640, 256), nn.ReLU(), nn.Linear(256, width))
        self.register_buffer("hex_distances", torch.from_numpy(HEX).float(), persistent=False)

    def _encode_spatial(self, obs):
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, 40, 96)
        alive = (units[..., 0] > 0) & (units[..., 1] > 0)
        encoded = self.unit_encoder(units) + self.slot_embedding
        cells = (units[..., 10] * 99).round().long().sub(1).clamp(0, 98)
        x, y = cells.remainder(11).float(), cells.div(11, rounding_mode="floor").float()
        side = units[..., 2]
        # remaining_speed is encoded separately from base speed; a moved stack
        # cannot become mobile again merely because its species has speed > 0.
        mobile = (units[..., 18] > 0) & (units[..., 28] == 0) & alive
        edges = torch.stack(((x[:, None, :] - x[:, :, None]) / 10,
                             (y[:, None, :] - y[:, :, None]) / 8,
                             self.hex_distances[cells[:, :, None], cells[:, None, :]] / 18,
                             (side[:, :, None] == side[:, None, :]).float(),
                             mobile[:, :, None].expand(-1, -1, 40).float(),
                             mobile[:, None, :].expand(-1, 40, -1).float()), dim=-1)
        edge = self.pair_encoder(edges)
        query = self.spatial_query(encoded)[:, :, None, :]
        key = self.spatial_key(encoded)[:, None, :, :]
        scores = (query * (key + edge)).sum(-1) / (32 ** 0.5)
        pair_mask = alive[:, :, None] & alive[:, None, :]
        pair_mask = pair_mask & ~torch.eye(40, device=obs.device, dtype=torch.bool)[None]
        weights = scores.masked_fill(~pair_mask, -1e9).softmax(-1) * pair_mask
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        neighbours = weights @ self.spatial_value(encoded)
        relative = (weights[..., None] * edge).sum(2)
        nodes = self.spatial_unit_encoder(torch.cat((encoded, neighbours, relative), dim=-1))
        current = (nodes * units[..., 3:4] * alive[..., None]).sum(1)
        return torch.cat((current, self.pool(nodes, alive & (side > 0)),
                          self.pool(nodes, alive & (side < 0))), dim=1)

    def features(self, obs):
        context, rows = super().features(obs)
        # Keep the learned base trunk. The new residual starts at exactly zero;
        # it has its own keys and never changes the old trunk's input shape.
        return context + self.context_net_spatial(self._encode_spatial(obs)), rows


class SpatialLargeCandidatePolicy(LargeCandidatePolicy):
    network_class = SpatialLargeCandidateNetworks

    def __init__(self, *args, spatial_width=1024, spatial_action_attention=False, **kwargs):
        self.spatial_width = int(spatial_width)
        self.spatial_action_attention = bool(spatial_action_attention)
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        # Saved constructor arguments, rather than mutable module globals,
        # reconstruct this opt-in architecture even in a fresh Python process.
        self.mlp_extractor = self.network_class(action_attention=self.spatial_action_attention,
                                                width=self.spatial_width)
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(64, 1)
        for module in self.mlp_extractor.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.mlp_extractor.scorer[-1].weight, std=0.01)
        nn.init.orthogonal_(self.value_net.weight, gain=1)
        nn.init.zeros_(self.value_net.bias)
        nn.init.zeros_(self.mlp_extractor.context_net_spatial[-1].weight)
        nn.init.zeros_(self.mlp_extractor.context_net_spatial[-1].bias)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        return dict(super()._get_constructor_parameters(), spatial_width=self.spatial_width,
                    spatial_action_attention=self.spatial_action_attention)


SPATIAL_PREFIXES = tuple("mlp_extractor." + name + "." for name in (
    "pair_encoder", "spatial_query", "spatial_key", "spatial_value",
    "spatial_unit_encoder", "context_net_spatial"))


def build_spatial_model(source=None, lr=1e-4, *, fresh=False, seed=42, action_attention=False):
    """Explicit migration, or exact resume including the spatial Adam state."""
    from gymnasium import spaces, Env
    from stable_baselines3.common.save_util import load_from_zip_file
    from train_ppo import BattleBatchMaskablePPO

    class SpaceEnv(Env):
        observation_space = spaces.Box(-1, 1, (OBS_DIM,), np.float32)
        action_space = spaces.Discrete(MAX_ACTIONS)

    inherited, data, width = None, {}, 1024
    if source is not None:
        source = Path(source)
        if not source.is_file():
            raise FileNotFoundError(source)
        data, params, _ = load_from_zip_file(source, device="cpu")
        if data["policy_class"] is SpatialLargeCandidatePolicy and not fresh:
            model = BattleBatchMaskablePPO.load(source, device="cpu")
            model.initialization_reason = "resume_large_candidate_spatial_v1"
            return model
        if data["policy_class"] not in (LargeCandidatePolicy, SpatialLargeCandidatePolicy):
            raise ValueError("Spatial migration requires an actual large-policy archive; no random fallback")
        if data["observation_space"].shape != (OBS_DIM,):
            raise ValueError("Spatial branch requires the unchanged 9768-value schema")
        width = int(params["policy"]["mlp_extractor.context_net.0.weight"].shape[0])
        source_attention = any("action_attn." in key for key in params["policy"])
        if source_attention != action_attention:
            raise ValueError("Spatial migration must preserve the source action_attention setting")
        if not fresh:
            inherited = params["policy"]
    model = BattleBatchMaskablePPO(SpatialLargeCandidatePolicy, SpaceEnv(), learning_rate=lr,
                                  policy_kwargs=dict(spatial_width=width, spatial_action_attention=action_attention),
                                  n_steps=128, batch_size=32, n_epochs=4, gamma=0.99,
                                  ent_coef=0.01, target_kl=0.03, seed=seed, device="cpu")
    model.architecture = "large_candidate_spatial_v1"
    model.initialization_reason = "explicit_fresh_spatial"
    if inherited is not None:
        expected = model.policy.state_dict()
        additions = {key for key in expected if key.startswith(SPATIAL_PREFIXES)}
        # strict=False alone is insufficient: reject partial old modules or
        # unexpected keys rather than silently leaving old weights random.
        if set(expected) - set(inherited) != additions or set(inherited) - set(expected):
            raise ValueError("Source has missing/unexpected base parameters")
        missing, unexpected = model.policy.load_state_dict(inherited, strict=False)
        if set(missing) != additions or unexpected:
            raise ValueError("Source does not match the complete original large network")
        model.acceptance_round = int(data.get("acceptance_round", 0))
        model.num_timesteps = int(data.get("num_timesteps", 0))
        model.initialization_reason = "migrate_large_to_spatial_zero_residual_reset_optimizer"
    return model
