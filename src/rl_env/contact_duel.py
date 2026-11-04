"""Restricted two-stack exchange model, not an upper bound for the full engine.

Assumptions: equal-speed narrow melee, one retaliation, no morale/luck/spells,
constant defense, continued contact, and independent uniform damage rolls.
The enemy always attacks. The agent may attack or give up its action. Engine
PCG stream changes and any information inferred from layouts are not modeled.
"""
from functools import lru_cache

import numpy as np


def solve(max_hp, hp_per_unit=25, damage_min=4, damage_max=6, multiplier=.9, optimize=True, return_actions=False):
    # Prefix sums let each uniform-damage expectation cost O(1) per HP pair.
    prefixes = [np.zeros((max_hp + 1, max_hp + 1)) for _ in range(4)]
    values = np.zeros_like(prefixes[0])
    values[1:, 0] = 1
    skip_better = np.zeros_like(values, dtype=bool)
    action_values = np.zeros((2, max_hp + 1, max_hp + 1)) if return_actions else None
    for total in range(2, 2 * max_hp + 1):
        own = np.arange(max(1, total - max_hp), min(max_hp, total - 1) + 1)
        enemy = total - own
        bounds = []
        for hp in (own, enemy):
            count = (hp + hp_per_unit - 1) // hp_per_unit
            bounds.append(tuple(np.maximum(1, np.floor(count * damage * multiplier).astype(int))
                                for damage in (damage_min, damage_max)))
        own_min, own_max = bounds[0]
        enemy_min, enemy_max = bounds[1]

        def hit_enemy(prefix):
            surviving = prefix[own, np.maximum(0, enemy - own_min)] - prefix[own, np.maximum(0, enemy - own_max - 1)]
            lethal_rolls = np.maximum(0, own_max - np.maximum(own_min, enemy) + 1)
            return (surviving + lethal_rolls) / (own_max - own_min + 1)

        def hit_own(prefix):
            return (prefix[np.maximum(0, own - enemy_min), enemy]
                    - prefix[np.maximum(0, own - enemy_max - 1), enemy]) / (enemy_max - enemy_min + 1)

        own_retaliation = hit_enemy(prefixes[0])
        prefixes[1][own, enemy] = prefixes[1][own - 1, enemy] + own_retaliation
        enemy_active = hit_own(prefixes[1])
        prefixes[2][own, enemy] = prefixes[2][own - 1, enemy] + enemy_active
        enemy_retaliation = hit_own(prefixes[2])
        prefixes[3][own, enemy] = prefixes[3][own, enemy - 1] + enemy_retaliation
        attack = hit_enemy(prefixes[3])
        if action_values is not None:
            action_values[:, own, enemy] = np.array([attack, enemy_active])
        skip_better[own, enemy] = enemy_active > attack + 1e-10
        value = np.maximum(attack, enemy_active) if optimize else attack
        values[own, enemy] = np.clip(value, 0, 1)
        prefixes[0][own, enemy] = prefixes[0][own, enemy - 1] + values[own, enemy]
    return (values, skip_better, action_values) if return_actions else (values, skip_better)


@lru_cache(maxsize=1)
def swordsman_solution():
    return solve(1200)


@lru_cache(maxsize=1)
def swordsman_action_values():
    return solve(1200, return_actions=True)[2]


def self_check():
    values, _ = solve(8, hp_per_unit=3, damage_min=1, damage_max=2, multiplier=1)

    @lru_cache(None)
    def reference(phase, own, enemy):
        if own <= 0:
            return 0.
        if enemy <= 0:
            return 1.
        count = ((own if phase in (0, 3) else enemy) + 2) // 3
        damaged = enemy if phase in (0, 3) else own
        following = {0: 1, 1: 2, 2: 3, 3: 0}[phase]
        probabilities = [reference(following, own, damaged - d) if phase in (0, 3)
                         else reference(following, damaged - d, enemy)
                         for d in range(count, 2 * count + 1)]
        attack = sum(probabilities) / len(probabilities)
        return max(attack, reference(2, own, enemy)) if phase == 0 else attack

    for own in range(1, 9):
        for enemy in range(1, 9):
            assert abs(values[own, enemy] - reference(0, own, enemy)) < 1e-10
    optimal, choices = solve(25)
    attacking, _ = solve(25, optimize=False)
    # Both final swordsmen have 6 HP and roll 3..5 damage. Attacking gives the
    # enemy retaliation plus its active attack. SKIP survives one hit and then
    # wins through our retaliation and next active attack.
    assert choices[6, 6] and abs(optimal[6, 6] - 1) < 1e-10 and attacking[6, 6] == 0
    assert np.all(optimal >= attacking - 1e-10)


if __name__ == "__main__":
    self_check()
    print("PASS: uniform-exchange DP, independent small-state recursion, and the 6 HP SKIP example")
