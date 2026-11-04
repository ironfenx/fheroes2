"""Checks for signed material rewards, guard exclusion and bounded potentials."""
from copy import deepcopy
import numpy as np

from melee_env import MeleeTrainingEnv
from test_vt2_encode import fixture


def main():
    env = MeleeTrainingEnv.__new__(MeleeTrainingEnv)
    env.agent_side = "attacker"
    env.initial_hp = dict(attacker=100, defender=100)
    env.reward_version = "melee_stage1_b"
    env._last_action_type = "SKIP"
    state = dict(battle_over=False, units=[dict(uid=1, side="attacker", hp_total=100),
                                         dict(uid=2, side="defender", hp_total=100)])
    hurt = deepcopy(state)
    hurt["units"][1]["hp_total"] = 70
    r1, parts = env._calculate_reward(state, hurt)
    r2, _ = env._calculate_reward(hurt, state)
    assert np.isclose(r1 + r2, 0), "Damage/restoration loop earns material reward"
    assert parts["action_quality"] == 0
    assert env._calculate_reward(state, state)[0] == 0
    end = deepcopy(state)
    end.update(battle_over=True, winner_side="attacker", termination_reason="rule_no_deaths_guard")
    assert env._calculate_reward(state, end)[1]["terminal"] == -10
    end["termination_reason"] = "army_defeated"
    assert env._calculate_reward(state, end)[1]["terminal"] == 12
    env.reward_version = "melee_stage1_c"
    raw = fixture()
    raw["battle_over"] = False
    phi = env._potential(raw)
    assert -1 <= phi <= 0
    terminal = deepcopy(raw)
    terminal.update(battle_over=True)
    assert env._potential(terminal) == 0
    # Discounted potential terms telescope across a repeated-state path.
    potentials = [phi, phi / 2, phi, 0]
    gamma = .99
    total = sum(gamma ** t * (gamma * potentials[t + 1] - potentials[t]) for t in range(3))
    assert np.isclose(total, -phi)
    env.reward_version = "melee_stage1_e_exchange"
    duel = dict(battle_over=False, valid_actions=[dict(type="ATTACK", move_cell=-1)],
                units=[dict(uid=i, side=side, hp_total=6, monster_id=6, speed=4,
                            attack=7, defense=9, morale=0, luck=0, retaliation_allowed=True)
                       for i, side in ((1, "attacker"), (2, "defender"))])
    phi = env._exchange_potential(duel)
    assert np.isclose(phi, .5), "The known 6 HP exchange is not valued correctly"
    terminal = deepcopy(duel)
    terminal.update(battle_over=True, winner_side="attacker", termination_reason="army_defeated")
    assert env._exchange_potential(terminal) == 0
    assert np.isclose(env._calculate_reward(duel, terminal)[1]["position_value"], -2 * phi)
    env.reward_version = "melee_stage1_f_regret"
    env._last_action_type = "ATTACK"
    assert env._calculate_reward(duel, duel)[1]["threat_management"] == -2
    env._last_action_type = "SKIP"
    assert env._calculate_reward(duel, duel)[1]["threat_management"] == 0
    env.exchange_regret_weight = 0.
    assert env._calculate_reward(duel, duel)[1]["threat_management"] == 0
    env.reward_version = "melee_stage1_g_contact"
    env.exchange_regret_weight = 10.
    env.approach_potential_weight = 0.
    env.opponent_is_dummy = False
    env._potential = lambda s: 0.
    env._last_action_type = "ATTACK"
    assert env._calculate_reward(duel, duel)[1]["threat_management"] == -10
    env.opponent_is_dummy = True
    parts = env._calculate_reward(duel, duel)[1]
    assert parts["threat_management"] == 0 and parts["action_quality"] == -.02
    env.opponent_is_dummy = False
    env.exchange_regret_weight = env.step_cost = 0.
    assert env._calculate_reward(duel, duel)[0] == 0., "Auxiliary exit left an action bias"
    approaching = deepcopy(duel)
    approaching["valid_actions"][0]["move_cell"] = 22
    approaching["unit_relations"] = [dict(uid=2, target_can_reach_current_next_turn=True)]
    assert env._exchange_hp(approaching) is None
    assert env._exchange_hp(approaching, allow_approach=True) == (6, 6)
    env.reward_version = "melee_stage1_h_mutual"
    env.exchange_regret_weight = 2.
    assert env._calculate_reward(approaching, approaching)[1]["threat_management"] == -2.
    approaching["unit_relations"][0]["target_can_reach_current_next_turn"] = False
    assert env._exchange_hp(approaching, allow_approach=True) is None
    env.reward_version = "melee_stage1_l_exchange_advantage"
    env.exchange_advantage_weight = 4.
    env._last_action_type = "ATTACK"
    attack_advantage = env._calculate_reward(duel, duel)[1]["threat_management"]
    env._last_action_type = "SKIP"
    skip_advantage = env._calculate_reward(duel, duel)[1]["threat_management"]
    assert attack_advantage == -skip_advantage and skip_advantage > 0
    env.reward_version = "melee_stage1_o_win"
    assert env._calculate_reward(state, hurt)[0] == 0
    for own_hp in (1, 100):
        end["units"][0]["hp_total"] = own_hp
        assert env._calculate_reward(state, end)[0] == 10
    end["termination_reason"] = "dummy_turn_guard"
    assert env._calculate_reward(state, end)[0] == -10
    end.update(winner_side="defender", termination_reason="army_defeated")
    assert env._calculate_reward(state, end)[0] == -10
    env.reward_version = "melee_stage1_o_win_push"
    env.opponent_is_dummy = True
    env._last_action_type = "SKIP"
    assert env._calculate_reward(state, state)[1]["action_quality"] < 0
    env._last_action_type = "ATTACK"
    assert env._calculate_reward(state, state)[0] == 0
    env.reward_version = "melee_stage1_o_win_progress"
    env._potential = MeleeTrainingEnv._potential.__get__(env)
    env.approach_potential_weight = 1.5
    env.step_cost = .02
    env.shaping_gamma = 1.
    start = fixture()
    start["battle_over"] = False
    start["units"][0].update(is_wide=False, tail_cell=-1)
    start["board_cells"][23]["occupant_uid"] = -1
    closer = deepcopy(start)
    closer["units"][0]["head_cell"] = 24
    closer["board_cells"][22]["occupant_uid"] = -1
    closer["board_cells"][24]["occupant_uid"] = 7
    forward = env._calculate_reward(start, closer)[0]
    retreat = env._calculate_reward(closer, start)[0]
    assert forward > 0 and retreat < 0
    assert np.isclose(forward + retreat, -2 * env.step_cost), "A closed walk earns progress"
    for kind in ("MOVE", "SKIP", "ATTACK"):
        env._last_action_type = kind
        assert env._calculate_reward(start, start)[0] == -env.step_cost
    for gamma in (.99, 1.):
        env.shaping_gamma = gamma
        terminal = deepcopy(closer)
        terminal.update(battle_over=True, winner_side="attacker", termination_reason="army_defeated")
        transitions = [(start, closer), (closer, start), (start, terminal)]
        total = sum(gamma ** t * env._calculate_reward(a, b)[1]["position_value"]
                    for t, (a, b) in enumerate(transitions))
        assert np.isclose(total, -env.approach_potential_weight * env._potential(start, safety=False))
        assert env._calculate_reward(start, terminal)[1]["terminal"] == 10
        terminal["termination_reason"] = "dummy_turn_guard"
        assert env._calculate_reward(start, terminal)[1]["terminal"] == -10
    env.opponent_is_dummy = False
    assert env._calculate_reward(start, closer)[0] == 0, "Dummy shaping leaked into Rule AI battles"

    env.reward_version = "melee_stage1_o_win_guard"
    env.approach_potential_weight = .75
    env.step_cost = .03
    env.action_quality_weight = 5.
    env._steps_since_last_damage = 0
    start = fixture()
    start["battle_over"] = False
    start["units"][0].update(is_wide=False, tail_cell=-1)
    start["board_cells"][23]["occupant_uid"] = -1
    closer = deepcopy(start)
    closer["units"][0]["head_cell"] = 24
    closer["board_cells"][22]["occupant_uid"] = -1
    closer["board_cells"][24]["occupant_uid"] = 7
    closer["current_unit_uid"] = 91
    env._last_action_type = "MOVE"
    env._last_action_actor_uid = 7
    env._last_move_cell = 24
    env._last_move_backtrack = False
    env._last_action = dict(type="MOVE", target_cell=24)
    _, parts = env._calculate_reward(start, closer)
    assert np.isclose(parts["position_value"], env._move_progress(start))
    assert parts["position_value"] > 0, "A move toward the enemy did not receive progress credit"
    another_next_unit = deepcopy(closer)
    another_next_unit["current_unit_uid"] = 7
    assert env._calculate_reward(start, another_next_unit)[1]["position_value"] == parts["position_value"]

    env._move_source_by_uid = {}
    env._current_state = {"current_unit_uid": 7, "units": [dict(uid=7, head_cell=96)]}
    env._record_action_context(dict(type="MOVE", target_cell=92))
    assert not env._last_move_backtrack
    env._current_state = {"current_unit_uid": 8, "units": [dict(uid=8, head_cell=40)]}
    env._record_action_context(dict(type="SKIP"))
    env._current_state = {"current_unit_uid": 7, "units": [dict(uid=7, head_cell=92)]}
    env._record_action_context(dict(type="MOVE", target_cell=96))
    assert env._last_move_backtrack, "An intervening opponent action hid the 96 <-> 92 loop"
    env._last_action_type = "MOVE"
    env._last_move_cell = 96
    env._last_move_backtrack = True
    env._last_action = dict(type="MOVE", target_cell=96)
    _, parts = env._calculate_reward(start, closer)
    assert parts["action_quality"] <= -.38, "A returning MOVE was not penalized"
    print("PASS: signed restoration, neutral action types, guard exclusion, terminal-zero potential and discount telescoping")


if __name__ == "__main__":
    main()
