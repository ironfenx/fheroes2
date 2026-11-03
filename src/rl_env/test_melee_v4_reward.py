"""Focused check that melee_v4 keeps v2/v3 intact and only adds the hold waiver.

Rules being pinned:
  * MOVE shaping matches melee_v3 (0.05 coefficient, 0.05 no-progress cost).
  * melee_v2 stays byte-for-byte in behaviour (0.2 / 0.2).
  * SKIP is waived whenever no attack is available and the opponent is not a
    dummy.  Whether the opponent can already reach us is deliberately ignored:
    the reach condition was the reason the first version never fired.
"""
import numpy as np
from unittest.mock import patch

from melee_env import MeleeTrainingEnv
from vt2_observation import OBS_DIM


def _base_env(version, action_type):
    env = object.__new__(MeleeTrainingEnv)
    env.reward_version = version
    env.agent_side = "defender"
    env.initial_hp = {"attacker": 100, "defender": 100}
    env._last_action_type = action_type
    env._last_move_cell = 20 if action_type == "MOVE" else None
    env._steps_since_last_damage = 0
    env.opponent_is_dummy = False
    return env


def move_reward(version, improvement):
    env = _base_env(version, "MOVE")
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


def skip_reward(version, attack_available, reaches, dummy=False):
    env = _base_env(version, "SKIP")
    env.opponent_is_dummy = dummy
    units = [dict(uid=1, side="defender", hp_total=100, head_cell=10, speed=5, has_moved=False),
             dict(uid=2, side="attacker", hp_total=100, head_cell=12, speed=5, has_moved=False)]
    actions = [dict(type="SKIP")]
    if attack_available:
        actions.append(dict(type="ATTACK"))
    state = dict(battle_over=False, current_unit_uid=1, valid_actions=actions, units=units,
                 unit_relations=[dict(uid=2, target_can_reach_current_next_turn=reaches)])
    next_state = dict(battle_over=False, units=units)
    return env._calculate_reward(state, next_state)[0]


def main():
    assert np.isclose(move_reward("melee_v2", 4), 0.76), move_reward("melee_v2", 4)
    assert np.isclose(move_reward("melee_v2", 0), -0.24)
    assert np.isclose(move_reward("melee_v3", 4), 0.16)
    assert np.isclose(move_reward("melee_v3", 0), -0.09)
    assert np.isclose(move_reward("melee_v4", 4), 0.16), move_reward("melee_v4", 4)
    assert np.isclose(move_reward("melee_v4", 0), -0.09)

    assert np.isclose(skip_reward("melee_v2", False, True), -0.14)
    assert np.isclose(skip_reward("melee_v4", False, True), -0.04), skip_reward("melee_v4", False, True)
    assert np.isclose(skip_reward("melee_v4", False, False), -0.04), skip_reward("melee_v4", False, False)
    assert np.isclose(skip_reward("melee_v4", False, True, dummy=True), -0.14)
    assert np.isclose(skip_reward("melee_v4", False, False, dummy=True), -0.14)
    assert np.isclose(skip_reward("melee_v4", True, True), -0.39)
    assert np.isclose(skip_reward("melee_v4", True, False), -0.39)
    print("melee_v4 checks passed (v2/v3 unchanged, waiver when holding, never for dummies)")


if __name__ == "__main__":
    main()
