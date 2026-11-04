"""Focused check that melee_v3 weakens nearest-enemy movement shaping."""
from unittest.mock import patch

import numpy as np

from melee_env import MeleeTrainingEnv
from vt2_observation import OBS_DIM


def move_reward(version, improvement):
    env = object.__new__(MeleeTrainingEnv)
    env.reward_version = version
    env.agent_side = "defender"
    env.initial_hp = {"attacker": 100, "defender": 100}
    env._last_action_type = "MOVE"
    env._last_move_cell = 20
    env._steps_since_last_damage = 0
    units = [dict(uid=1, side="defender", hp_total=100),
             dict(uid=2, side="attacker", hp_total=100)]
    state = dict(battle_over=False, current_unit_uid=1, valid_actions=[], units=[
        dict(uid=1, side="defender", head_cell=10, hp_total=100),
        dict(uid=2, side="attacker", head_cell=30, hp_total=100)])
    next_state = dict(battle_over=False, units=units)
    observation = np.zeros(OBS_DIM, dtype=np.float32)
    distances = np.full((1, 99), 5.0)
    distances[0, 20] = 5 - improvement
    with patch("melee_env.encode_observation", return_value=observation), \
            patch("melee_env.route_distances", return_value=distances):
        return env._calculate_reward(state, next_state)[0]


def main():
    assert np.isclose(move_reward("melee_v2", 4), 0.76)
    assert np.isclose(move_reward("melee_v3", 4), 0.16)
    assert np.isclose(move_reward("melee_v2", 0), -0.24)
    assert np.isclose(move_reward("melee_v3", 0), -0.09)
    print("melee_v3 movement shaping checks passed")


if __name__ == "__main__":
    main()
