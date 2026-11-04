import numpy as np
import torch
from gymnasium import spaces

from candidate_policy import (CandidateNetworks, UnitGeometryCandidateActorCriticPolicy,
                              UnitGeometryCandidateNetworks)
from vt2_observation import (ACTION_FEATURES, ACTION_NAMES, ACTION_OFFSET, BOARD_OFFSET,
                             GLOBAL_OFFSET, MAX_ACTIONS, MAX_UNITS, OBS_DIM, UNIT_FEATURES)


def demo():
    obs = torch.zeros((1, OBS_DIM), dtype=torch.float32)
    units = obs[:, :GLOBAL_OFFSET].reshape(1, MAX_UNITS, UNIT_FEATURES)
    units[0, 0, [0, 1, 2, 3, 10]] = torch.tensor([1., 1., 1., 1., 1 / 99])
    units[0, 1, [0, 1, 2, 10]] = torch.tensor([1., 1., -1., 23 / 99])
    units[0, 2, [0, 1, 2, 10]] = torch.tensor([1., 1., 1., 14 / 99])
    board = obs[:, BOARD_OFFSET:BOARD_OFFSET + 8 * 99].reshape(1, 8, 99)
    board[0, 2, 23] = 1
    actions = obs[:, ACTION_OFFSET:].reshape(1, MAX_ACTIONS, ACTION_FEATURES)
    actions[0, 0, 0] = 1
    actions[0, 0, ACTION_NAMES.index("MOVE")] = 1
    actions[0, 0, ACTION_NAMES.index("target_cell")] = 12 / 99
    actions[0, 1, 0] = 1
    actions[0, 1, ACTION_NAMES.index("SKIP")] = 1

    torch.manual_seed(2)
    base = CandidateNetworks()
    variant = UnitGeometryCandidateNetworks()
    context, old_rows = base.features(obs)
    new_context, new_rows = variant.features(obs)
    assert torch.equal(context, new_context)
    assert torch.equal(old_rows, new_rows[:, :, :old_rows.shape[2]])
    assert new_rows.shape == (1, MAX_ACTIONS, old_rows.shape[2] + 2)
    assert torch.allclose(new_rows[0, 0, -2:], torch.tensor([2 / 15, 1 / 15]))
    assert torch.equal(new_rows[0, 1, -2:], torch.zeros(2))

    policy = UnitGeometryCandidateActorCriticPolicy(
        observation_space=spaces.Box(0, 1, (OBS_DIM,), dtype=np.float32),
        action_space=spaces.Discrete(MAX_ACTIONS), lr_schedule=lambda _: 3e-4)
    assert policy.mlp_extractor.scorer_attacker[0].weight.shape == (64, 102)
    assert policy.mlp_extractor.scorer_defender[0].weight.shape == (64, 102)
    return obs


if __name__ == "__main__":
    demo()
