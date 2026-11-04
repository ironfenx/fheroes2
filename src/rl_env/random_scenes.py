"""Random scene generator spanning the full monster roster.

Goal: stop training on five fixed pairings.  Every battle should sample from the whole roster
(all 66 monster types), all spells, and both terrains, so the policy sees mechanisms it would
otherwise never meet.

Two constraints shaped the design:

1. **Balance.**  A uniformly random draw gives "3 bone dragons vs 3 peasants", which teaches the
   policy nothing -- it just repeats a forced win or loss.  Rather than importing a strength
   table (the engine does not expose one cheaply, and a bad table is worse than none), we pair
   monsters *within the same faction tier*: draw a tier index, then give both sides a monster
   from that tier.  Same-tier monsters are close in power by construction.

2. **Coverage.**  Faction and tier are both sampled uniformly, so every monster appears with
   roughly equal probability across a long run.

Monster ids follow the fheroes2 enum order: castles 1-11, rampart 12-21, tower 22-30,
necropolis 31-41, inferno 42-50, dungeon 51-59, neutral 60-67.  The tier is estimated from
position within the faction block (first entries are the weakest).
"""
import json
from pathlib import Path

import numpy as np

# fheroes2 MonsterType 顺序（UNKNOWN=0 之后）
FACTIONS = {
    "castle":    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "rampart":   [12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
    "tower":     [22, 23, 24, 25, 26, 27, 28, 29, 30],
    "necropolis": [31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41],
    "inferno":   [42, 43, 44, 45, 46, 47, 48, 49, 50],
    "dungeon":   [51, 52, 53, 54, 55, 56, 57, 58, 59],
    # 67 起是 RANDOM_MONSTER 占位符，不能出现在场景里（会让引擎启动失败）
    "neutral":   [60, 61, 62, 63, 64, 65, 66],
}

# 每个族内按强度分 3 档（弱/中/强），同档的兵种强度接近
def tiers(faction_ids):
    n = len(faction_ids)
    third = max(1, n // 3)
    return [faction_ids[:third], faction_ids[third:2 * third], faction_ids[2 * third:]]


TIERS = {name: tiers(ids) for name, ids in FACTIONS.items()}


def make_scenes(count, seed=0, max_units=11):
    """Generate `count` balanced scenes sampling the whole roster.

    Each scene: pick a faction, pick a tier, draw 3 distinct monsters from that tier (or the
    faction if the tier is too small), give BOTH sides the same count so neither has a
    numerical advantage.  A third of the scenes mix factions instead (same tier index from two
    different factions) so cross-faction interaction is not completely unseen.
    """
    rng = np.random.default_rng(seed)
    names = list(FACTIONS)
    scenes = []
    for i in range(count):
        if rng.random() < 0.65:
            fac = names[int(rng.integers(len(names)))]
            tier = TIERS[fac][int(rng.integers(3))]
            pool = tier if len(tier) >= 2 else FACTIONS[fac]
            mine = [int(rng.choice(pool)) for _ in range(3)]
            theirs = [int(rng.choice(pool)) for _ in range(3)]
        else:
            f1, f2 = rng.choice(names, 2, replace=False)
            t = int(rng.integers(3))
            p1 = TIERS[f1][t] if len(TIERS[f1][t]) >= 2 else FACTIONS[f1]
            p2 = TIERS[f2][t] if len(TIERS[f2][t]) >= 2 else FACTIONS[f2]
            mine = [int(rng.choice(p1)) for _ in range(3)]
            theirs = [int(rng.choice(p2)) for _ in range(3)]
        size = int(rng.integers(8, max_units + 1))
        scenes.append(dict(seed=9_800_000 + i, dummy=False,
                           attacker=[dict(monster=m, count=size) for m in theirs],
                           defender=[dict(monster=m, count=size) for m in mine],
                           group="random"))
    return scenes


def coverage(scenes):
    used = set()
    for s in scenes:
        for u in s["attacker"] + s["defender"]:
            used.add(u["monster"])
    return used


if __name__ == "__main__":
    sc = make_scenes(200, seed=1)
    cov = coverage(sc)
    allm = {m for ids in FACTIONS.values() for m in ids}
    print("生成 %d 局，覆盖兵种 %d/%d (%.0f%%)"
          % (len(sc), len(cov), len(allm), 100 * len(cov) / len(allm)))
    miss = sorted(allm - cov)
    print("未覆盖:", miss)
    Path("random_scenes_preview.json").write_text(
        json.dumps(sc[:5], indent=1), encoding="utf-8")
    print("样例:", [([u["monster"] for u in s["defender"]],
                    [u["monster"] for u in s["attacker"]]) for s in sc[:3]])
