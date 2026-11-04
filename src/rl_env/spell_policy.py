"""Opt-in spell-aware, feature-routed policy. Legacy checkpoints/classes stay intact."""
import argparse
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from torch import nn

from mixed_expert_net import MixedExpertNetworks, MixedExpertPolicy, SpaceEnv
from vt2_observation import (OBS_DIM, SPELL_OBS_DIM, GLOBAL_OFFSET, BOARD_OFFSET,
                            MAX_UNITS, UNIT_FEATURES, MAX_ACTIONS)


class SpellMechanismNetworks(MixedExpertNetworks):
    """Legacy decision path plus a learned, ID-independent mixture of residual experts.

    Routing sees stack counts, speed spread, ranged/flying/wide ratios and siege.
    Every line-up, including unseen combinations, has a trainable path. Legacy
    expert weights remain the fallback; zero residuals preserve initial logits.
    """
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(9, 4)
        # Legacy context/row + hero stats + current/target abilities and effects + spell semantics.
        width = 117 + 68 + 22 + 66 * 2 + 3
        self.mechanisms = nn.ModuleList([
            nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 1)) for _ in range(4)])
        self.mechanism_value = nn.Sequential(nn.Linear(117 + 22 + 66, 64), nn.Tanh(), nn.Linear(64, 64))

    def features(self, obs):
        return super().features(obs[:, :OBS_DIM])

    @staticmethod
    def mechanism_features(obs):
        units = obs[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        alive = units[:, :, 1] > .5
        n = alive.sum(1).clamp(min=1)
        speed = units[:, :, 17]
        maximum = speed.masked_fill(~alive, 0).max(1).values
        minimum = speed.masked_fill(~alive, 1).min(1).values
        ratios = [(units[:, :, i] * alive).sum(1) / n for i in (12, 14, 15)]
        own = (alive & (units[:, :, 2] > 0)).sum(1).to(obs.dtype) / 5
        enemy = (alive & (units[:, :, 2] < 0)).sum(1).to(obs.dtype) / 5
        return torch.stack([own, enemy, maximum - minimum, maximum, minimum,
                            *ratios, obs[:, GLOBAL_OFFSET + 3]], dim=1)

    def forward(self, obs):
        legacy = obs[:, :OBS_DIM]
        logits, values = super().forward(legacy)
        context, rows = self.features(legacy)
        units = legacy[:, :GLOBAL_OFFSET].reshape(-1, MAX_UNITS, UNIT_FEATURES)
        current = (units[:, :, 30:] * units[:, :, 3:4]).sum(1)
        heroes = legacy[:, GLOBAL_OFFSET + 24:BOARD_OFFSET - 2]
        slots = (rows[:, :, 10] * MAX_UNITS).round().long() - 1
        targets = units[:, :, 30:].gather(1, slots.clamp(min=0)[:, :, None].expand(-1, -1, 66))
        targets = targets * (slots >= 0)[:, :, None]
        semantics = obs[:, OBS_DIM:].reshape(-1, MAX_ACTIONS, 3)
        common = torch.cat([context, heroes, current], dim=1)
        inputs = torch.cat([common[:, None, :].expand(-1, MAX_ACTIONS, -1), rows, targets, semantics], dim=2)
        weights = self.router(self.mechanism_features(legacy)).softmax(1)
        residual = torch.stack([head(inputs).squeeze(-1) for head in self.mechanisms], dim=2)
        logits = logits + (residual * weights[:, None, :]).sum(2) * (rows[:, :, 0] > .5)
        return logits, values + self.mechanism_value(common)


class SpellMechanismPolicy(MixedExpertPolicy):
    network_class = SpellMechanismNetworks

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        # PPO can train the residuals, but an explicit migration starts with unchanged logits/value.
        for head in (*self.mlp_extractor.mechanisms, self.mlp_extractor.mechanism_value):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        for name, parameter in self.named_parameters():
            parameter.requires_grad = name.startswith(("mlp_extractor.router.", "mlp_extractor.mechanisms.",
                                                       "mlp_extractor.mechanism_value."))


def migrate_model(source, learning_rate=3e-4):
    """Copy compatible weights into an extended model; source zip/optimizer are not changed."""
    from train_curriculum import BattleBatchMaskablePPO
    from stable_baselines3.common.save_util import load_from_zip_file
    from mixed_expert_net import build_model

    data, _, _ = load_from_zip_file(source, device="cpu")
    if (data["policy_class"] is not MixedExpertPolicy or data["observation_space"].shape != (OBS_DIM,)
            or data["action_space"].n != MAX_ACTIONS):
        raise ValueError("Explicit migration supports a compatible legacy MixedExpertPolicy checkpoint (e.g. v018)")
    # v018 predates these optional heads (including P83's hero head). Reuse the shared loader's deterministic
    # initialization, but do not silently discard weights or accept damaged heads.
    old, missing, unexpected = build_model(source, learning_rate, seed_head_b_from_a=False)
    optional = tuple("mlp_extractor.scorer_" + name + "." for name in
                     ("fallback", "rank_solo", "rank_multi", "rank_wide", "hero"))
    if unexpected or any(not key.startswith(optional) for key in missing):
        raise ValueError(f"Unsupported source parameters: missing={missing}, unexpected={unexpected}")
    for prefix in optional:
        keys = {key for key in old.policy.state_dict() if key.startswith(prefix)}
        absent = keys.intersection(missing)
        if absent and absent != keys:
            raise ValueError(f"Incomplete source head: {prefix}")
    if not all(torch.isfinite(parameter).all() for parameter in old.policy.parameters()):
        raise ValueError("Non-finite source parameters")
    model = BattleBatchMaskablePPO(SpellMechanismPolicy,
        SpaceEnv(spaces.Box(-1, 1, (SPELL_OBS_DIM,), dtype=np.float32), spaces.Discrete(MAX_ACTIONS)),
        device="cpu", learning_rate=learning_rate)
    missing, unexpected = model.policy.load_state_dict(old.policy.state_dict(), strict=False)
    if unexpected or any(not name.startswith(("mlp_extractor.router.", "mlp_extractor.mechanisms.",
                                             "mlp_extractor.mechanism_value.")) for name in missing):
        raise ValueError(f"Unsupported checkpoint migration: {missing}, {unexpected}")
    # Prevent initial fine-tuning from overwriting the retained legacy experts.
    for name, parameter in model.policy.named_parameters():
        parameter.requires_grad = name.startswith(("mlp_extractor.router.", "mlp_extractor.mechanisms.",
                                                   "mlp_extractor.mechanism_value."))
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.with_suffix(".zip").exists():
        parser.error("output already exists; existing archives are never overwritten")
    model = migrate_model(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    from train_ppo import save_model_metadata
    from train_curriculum import sha256
    save_model_metadata(str(args.output.with_suffix("")), schema_version="vt2_spell_v1", obs_dim=SPELL_OBS_DIM,
                        source=str(args.source.resolve()), source_sha256=sha256(args.source),
                        lineage="inherited source policy; migration does not remove prior supervised training",
                        adopted=False, policy="SpellMechanismPolicy")
