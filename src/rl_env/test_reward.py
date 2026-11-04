"""
VT2 reward function unit tests for Fheroes2Env._calculate_reward.

Tests the six-component reward system:
    hp_efficiency + kill_value + position_value
    + threat_management + action_quality + terminal
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Mock socket server to avoid binding a port during tests
import fheroes2_env
fheroes2_env.Fheroes2Env._setup_server = lambda self: None

from fheroes2_env import Fheroes2Env


def make_unit(uid, side, count, hp_total, monster_id=1, hp_per_unit=10,
              is_archer=False, is_flying=False, is_undead=False, is_dragon=False,
              is_double_attack=False, ignores_retaliation=False, is_under_threat=False):
    return {
        "uid": uid, "monster_id": monster_id, "monster_name": f"Unit_{uid}",
        "side": side, "is_current": False, "count": count, "dead": 0,
        "hp_total": hp_total, "head_cell": 0, "tail_cell": 0,
        "is_wide": False, "is_flying": is_flying, "is_archer": is_archer,
        "is_reflected": False, "is_hand_fighting": False, "speed": 5,
        "attack": 10, "defense": 10, "shots_left": 0, "spell_effects": [],
        "hp_per_unit": hp_per_unit, "base_damage_min": 2, "base_damage_max": 3,
        "retaliations_left": 1, "has_moved": False, "has_attacked": False,
        "remaining_speed": 5, "is_double_attack": is_double_attack,
        "ignores_retaliation": ignores_retaliation, "is_two_cell_attack": False,
        "is_all_adjacent_attack": False, "is_undead": is_undead,
        "is_elemental": False, "is_dragon": is_dragon, "morale": 0, "luck": 0,
        "is_under_threat": is_under_threat, "spell_effects_detail": [],
    }


def make_state(attacker_units, defender_units, battle_over=False, enemies_dm=None):
    units = []
    for u in attacker_units:
        u["side"] = "attacker"
        units.append(u)
    for u in defender_units:
        u["side"] = "defender"
        units.append(u)
    return {
        "type": "state", "turn_number": 1,
        "current_unit_uid": attacker_units[0]["uid"] if attacker_units else 0,
        "attacker_color": 1, "defender_color": 2, "is_siege": False,
        "board_width": 11, "board_height": 9, "units": units,
        "heroes": {"attacker": None, "defender": None},
        "turn_order": [], "board_obstacles": [], "valid_actions": [],
        "battle_over": battle_over,
        "distance_matrix": {"enemies": enemies_dm or [], "allies": []},
        "combat_stats": {}, "unit_combat_info": {},
    }


def _setup_env(agent_side="attacker"):
    env = Fheroes2Env.__new__(Fheroes2Env)
    env.agent_side = agent_side
    env.reward_hp_weight = 1.0
    env.reward_kill_bonus = 50.0
    env.reward_time_penalty = 0.1
    env.reward_win_bonus = 500.0
    env.reward_lose_penalty = 500.0
    # VT2 params (defaults from __init__)
    env.reward_kill_per_strength = 2.5
    env.reward_kill_archer_multiplier = 1.3
    env.reward_kill_special_multiplier = 1.5
    env.reward_kill_low_hp_multiplier = 0.7
    env.reward_kill_full_hp_multiplier = 1.5
    env.reward_hp_no_retaliation_bonus = 1.5
    env.reward_hp_high_value_target_bonus = 1.3
    env.reward_hp_low_value_target_penalty = 0.7
    env.reward_hp_bad_trade_penalty = 0.3
    env.reward_stall_threshold_steps = 3
    env.reward_stall_penalty_per_step = 0.3
    env.reward_pointless_skip_penalty = 1.0
    env.reward_pointless_move_penalty = 0.5
    env.reward_effective_attack_bonus = 0.2
    env.reward_position_improvement_weight = 0.05
    env.reward_threat_attention_bonus = 0.3
    env.reward_threat_ignore_penalty = 0.2
    env.reward_threat_elimination_weight = 0.01
    env.reward_terminal_quality_perfect = 1.5
    env.reward_terminal_quality_pyrrhic = 0.6
    env._last_action_type = None
    env._last_target_uid = None
    env._steps_since_last_damage = 0
    return env


def test_no_change():
    """No damage dealt or taken — only time penalty."""
    env = _setup_env()
    s = make_state([make_unit(1, "attacker", 10, 100)], [make_unit(2, "defender", 5, 50)])
    ns = make_state([make_unit(1, "attacker", 10, 100)], [make_unit(2, "defender", 5, 50)])
    reward, bd = env._calculate_reward(s, ns)
    assert bd["hp_efficiency"] == 0.0, f"hp_eff={bd['hp_efficiency']}"
    assert bd["action_quality"] == -0.1, f"action_quality={bd['action_quality']}"
    assert reward == -0.1, f"Expected -0.1, got {reward}"
    print("  [PASS] test_no_change")


def test_damage_enemy_attack():
    """ATTACK dealing 20 damage, no retaliation -> hp_eff with 1.5x + effective attack bonus."""
    env = _setup_env()
    env._last_action_type = "ATTACK"
    env._last_target_uid = 2
    s = make_state([make_unit(1, "attacker", 10, 100)], [make_unit(2, "defender", 5, 50)])
    ns = make_state([make_unit(1, "attacker", 10, 100)], [make_unit(2, "defender", 5, 30)])
    reward, bd = env._calculate_reward(s, ns)
    # hp_eff = 1.0 * (20 * 1.5 - 0) = 30.0
    assert bd["hp_efficiency"] == 30.0, f"hp_eff={bd['hp_efficiency']}"
    assert bd["action_quality"] == 0.2, f"action_quality={bd['action_quality']}"
    assert reward == 30.2, f"Expected 30.2, got {reward}"
    print("  [PASS] test_damage_enemy_attack")


def test_took_damage():
    """Took 20 damage, no action -> negative hp_eff + time penalty."""
    env = _setup_env()
    s = make_state([make_unit(1, "attacker", 10, 100)], [make_unit(2, "defender", 5, 50)])
    ns = make_state([make_unit(1, "attacker", 10, 80)], [make_unit(2, "defender", 5, 50)])
    reward, bd = env._calculate_reward(s, ns)
    # hp_eff = 1.0 * (0 - 20) = -20.0
    assert bd["hp_efficiency"] == -20.0, f"hp_eff={bd['hp_efficiency']}"
    assert reward == -20.1, f"Expected -20.1, got {reward}"
    print("  [PASS] test_took_damage")


def test_kill_enemy_stack():
    """Eliminated enemy stack (50 HP, monster_id=1 -> strength=10)."""
    env = _setup_env()
    env._last_action_type = "ATTACK"
    env._last_target_uid = 2
    s = make_state([make_unit(1, "attacker", 10, 100)], [make_unit(2, "defender", 5, 50)])
    ns = make_state([make_unit(1, "attacker", 10, 100)], [make_unit(2, "defender", 0, 0)])
    reward, bd = env._calculate_reward(s, ns)
    # hp_eff = 1.0 * (50 * 1.5 - 0) = 75.0
    assert bd["hp_efficiency"] == 75.0, f"hp_eff={bd['hp_efficiency']}"
    # kill_value: strength=10, base=25.0, full_hp (50>=47.5) -> *1.5 = 37.5
    assert bd["kill_value"] == 37.5, f"kill_value={bd['kill_value']}"
    assert bd["action_quality"] == 0.2, f"action_quality={bd['action_quality']}"
    expected = 75.0 + 37.5 + 0.2
    assert reward == expected, f"Expected {expected}, got {reward}"
    print("  [PASS] test_kill_enemy_stack")


def test_win_standard():
    """Standard win: lost some units but >2 alive."""
    env = _setup_env()
    env._last_action_type = "ATTACK"
    # 4 total friendly units, 3 alive at end (>2 -> standard win)
    s = make_state(
        [make_unit(1, "attacker", 10, 100), make_unit(3, "attacker", 5, 50),
         make_unit(4, "attacker", 8, 80), make_unit(5, "attacker", 0, 0)],
        [make_unit(2, "defender", 5, 50)],
    )
    ns = make_state(
        [make_unit(1, "attacker", 10, 100), make_unit(3, "attacker", 5, 50),
         make_unit(4, "attacker", 8, 80), make_unit(5, "attacker", 0, 0)],
        [make_unit(2, "defender", 0, 0)],
        battle_over=True,
    )
    reward, bd = env._calculate_reward(s, ns)
    # friendly_alive=3, total_friendly=4, 3>2 -> standard win -> +500
    assert bd["terminal"] == 500.0, f"terminal={bd['terminal']}"
    print(f"  [PASS] test_win_standard (reward={reward:.1f})")


def test_win_perfect():
    """Perfect win: all friendly units alive."""
    env = _setup_env()
    env._last_action_type = "ATTACK"
    s = make_state(
        [make_unit(1, "attacker", 10, 100), make_unit(3, "attacker", 5, 50)],
        [make_unit(2, "defender", 5, 50)],
    )
    ns = make_state(
        [make_unit(1, "attacker", 10, 100), make_unit(3, "attacker", 5, 50)],
        [make_unit(2, "defender", 0, 0)],
        battle_over=True,
    )
    reward, bd = env._calculate_reward(s, ns)
    # friendly_alive=2, total_friendly=2 -> perfect -> 500*1.5=750
    assert bd["terminal"] == 750.0, f"terminal={bd['terminal']}"
    print(f"  [PASS] test_win_perfect (reward={reward:.1f})")


def test_protocol_winner_side_reward():
    """Terminal winner_side is authoritative for the new wire protocol."""
    env = _setup_env()
    env.agent_side = "defender"
    assert env._terminal_reward({"battle_over": True, "winner_side": "defender"}) == 500.0
    assert env._terminal_reward({"battle_over": True, "winner_side": "attacker"}) == -500.0
    print("  [PASS] test_protocol_winner_side_reward")


def test_lose_standard():
    """Standard loss."""
    env = _setup_env()
    s = make_state(
        [make_unit(1, "attacker", 10, 100)],
        [make_unit(2, "defender", 5, 50), make_unit(3, "defender", 5, 40)],
    )
    ns = make_state(
        [make_unit(1, "attacker", 0, 0)],
        [make_unit(2, "defender", 5, 50), make_unit(3, "defender", 5, 40)],
        battle_over=True,
    )
    reward, bd = env._calculate_reward(s, ns)
    # friendly_alive=0, enemy_alive=2, total_enemy=2 -> enemy all alive -> perfect loss -> -750
    assert bd["terminal"] == -750.0, f"terminal={bd['terminal']}"
    print(f"  [PASS] test_lose_standard (reward={reward:.1f})")


def test_threat_attention():
    """ATTACK the highest-threat enemy -> threat_attention bonus."""
    env = _setup_env()
    env._last_action_type = "ATTACK"
    env._last_target_uid = 2  # target the highest threat
    enemies_dm = [
        {"uid": 2, "distance": 3, "can_attack_from_here": True, "predicted_damage_max": 50},
        {"uid": 3, "distance": 5, "can_attack_from_here": False, "predicted_damage_max": 20},
    ]
    s = make_state([make_unit(1, "attacker", 10, 100)],
                   [make_unit(2, "defender", 5, 50), make_unit(3, "defender", 3, 30)],
                   enemies_dm=enemies_dm)
    ns = make_state([make_unit(1, "attacker", 10, 100)],
                    [make_unit(2, "defender", 5, 30), make_unit(3, "defender", 3, 30)])
    reward, bd = env._calculate_reward(s, ns)
    # target_uid=2 is highest threat (50 > 20) -> +0.3
    assert bd["threat_management"] == 0.3, f"threat={bd['threat_management']}"
    print(f"  [PASS] test_threat_attention (reward={reward:.1f})")


def test_threat_ignore():
    """ATTACK a non-highest-threat enemy -> threat ignore penalty."""
    env = _setup_env()
    env._last_action_type = "ATTACK"
    env._last_target_uid = 3  # target the lower threat
    enemies_dm = [
        {"uid": 2, "distance": 3, "can_attack_from_here": True, "predicted_damage_max": 50},
        {"uid": 3, "distance": 5, "can_attack_from_here": False, "predicted_damage_max": 20},
    ]
    s = make_state([make_unit(1, "attacker", 10, 100)],
                   [make_unit(2, "defender", 5, 50), make_unit(3, "defender", 3, 30)],
                   enemies_dm=enemies_dm)
    ns = make_state([make_unit(1, "attacker", 10, 100)],
                    [make_unit(2, "defender", 5, 50), make_unit(3, "defender", 3, 10)])
    reward, bd = env._calculate_reward(s, ns)
    # target_uid=3 is NOT highest (50 > 20) -> -0.2
    assert bd["threat_management"] == -0.2, f"threat={bd['threat_management']}"
    print(f"  [PASS] test_threat_ignore (reward={reward:.1f})")


def test_pointless_skip():
    """SKIP when can attack -> pointless skip penalty."""
    env = _setup_env()
    env._last_action_type = "SKIP"
    enemies_dm = [{"uid": 2, "distance": 1, "can_attack_from_here": True, "predicted_damage_max": 10}]
    s = make_state([make_unit(1, "attacker", 10, 100)], [make_unit(2, "defender", 5, 50)], enemies_dm=enemies_dm)
    ns = make_state([make_unit(1, "attacker", 10, 100)], [make_unit(2, "defender", 5, 50)])
    reward, bd = env._calculate_reward(s, ns)
    assert bd["action_quality"] == -1.0, f"action_quality={bd['action_quality']}"
    print(f"  [PASS] test_pointless_skip (reward={reward:.1f})")


def test_defender_side():
    """Verify reward from defender perspective."""
    env = _setup_env(agent_side="defender")
    env._last_action_type = "ATTACK"
    env._last_target_uid = 1
    s = make_state([make_unit(1, "attacker", 10, 100)], [make_unit(2, "defender", 5, 50)])
    ns = make_state([make_unit(1, "attacker", 10, 80)], [make_unit(2, "defender", 5, 50)])
    reward, bd = env._calculate_reward(s, ns)
    # defender dealt 20 damage to attacker, no retaliation
    assert bd["hp_efficiency"] == 30.0, f"hp_eff={bd['hp_efficiency']}"
    print(f"  [PASS] test_defender_side (reward={reward:.1f})")


def test_none_states():
    """None states should return 0 reward safely."""
    env = _setup_env()
    reward, bd = env._calculate_reward(None, None)
    assert reward == 0.0
    assert bd["total"] == 0.0
    print("  [PASS] test_none_states")


if __name__ == "__main__":
    print("=== VT2 Reward Function Unit Tests ===\n")
    tests = [
        test_no_change, test_damage_enemy_attack, test_took_damage,
        test_kill_enemy_stack, test_win_standard, test_win_perfect,
        test_protocol_winner_side_reward,
        test_lose_standard, test_threat_attention, test_threat_ignore,
        test_pointless_skip, test_defender_side, test_none_states,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {t.__name__}: {e}")
            failed += 1
    print(f"\n=== Results: {passed} passed, {failed} failed ===")
