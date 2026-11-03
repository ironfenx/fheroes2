"""Does the model react differently to winning vs losing positions?

Why this test: four architecture ideas failed (spatial, equal-cost reward, 21M capacity, random
roster).  Remaining hypothesis is that the model cannot tell "I'm ahead" from "I'm behind", so it
plays the same cautious way regardless.  If true, a "situation head" (L2) would address a real
gap.  If false, L2 would repeat the same mistake as the others.

Method: run the baseline policy on the standard five pairings, bucket every decision point by
current HP ratio, and compare behaviour across buckets.  A model that understands the score
should be measurably more aggressive when ahead -- more attacks, higher post-move threat, fewer
retreats.  Identical behaviour across buckets means it is score-blind.

Reported per bucket:
  attacks   -- share of decisions that were ATTACK
  moves     -- share that were MOVE
  spells    -- share that were SPELLCAST
  threat    -- mean enemy-threat count on the cell a unit moved into (higher = more aggressive)
  count     -- decisions in the bucket
"""
import collections
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from large_candidate_policy import build_large_model          # noqa: E402
from train_curriculum import engine, write_json                # noqa: E402
from vt2_observation import (encode_observation, action_masks,  # noqa: E402
                             GLOBAL_OFFSET, GLOBAL_NAMES)

logging.getLogger("fheroes2_env").setLevel(logging.CRITICAL)
os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                  FHEROES2_RL_HERO_EXTRA_SPELLS="1")

HP_RATIO = GLOBAL_OFFSET + GLOBAL_NAMES.index("hp_ratio")

SCENES = [([4, 2, 15], [6, 3, 30]),
          ([6, 2, 31], [4, 3, 32]),
          ([48, 13, 15], [51, 14, 30]),
          ([22, 24, 40], [23, 25, 59]),
          ([41, 44, 20], [42, 45, 43])]

# 优势 / 均势 / 劣势（hp_ratio = 我方总血 / 双方总血，0.5 是均势）
BUCKETS = [("落后", 0.0, 0.42), ("均势", 0.42, 0.58), ("领先", 0.58, 1.01)]


def bucket_of(ratio):
    for name, lo, hi in BUCKETS:
        if lo <= ratio < hi:
            return name
    return None


def main():
    battles = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    model = build_large_model(Path("runs/bc_fixed_20261030_v7/large_1200.zip"), 1e-5)

    scenes = []
    for i in range(battles):
        mine, theirs = SCENES[i % len(SCENES)]
        size = 9 + (i % 6)
        scenes.append(dict(seed=9_900_000 + i, dummy=False,
                           attacker=[dict(monster=m, count=size) for m in theirs],
                           defender=[dict(monster=m, count=size) for m in mine],
                           group="three"))
    path = Path("situation_scenes.json")
    write_json(path, scenes)

    stats = collections.defaultdict(lambda: collections.defaultdict(list))

    with engine(path, "defender", reward_version="melee_v2") as arena:
        for _ in range(battles):
            state, _ = arena.reset()
            while state and not state["battle_over"]:
                valid = state["valid_actions"]
                if not valid:
                    break
                obs = encode_observation(state)
                ratio = float(obs[HP_RATIO])
                name = bucket_of(ratio)

                mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
                with torch.no_grad():
                    logits = model.policy.get_distribution(
                        torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    ).distribution.logits
                    logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)
                idx = min(int(logits.argmax()), len(valid) - 1)
                act = valid[idx]

                if name:
                    stats[name]["type"].append(act["type"])
                    # 移动落点的威胁数：从动作里带的目标格反查
                    if act["type"] == "MOVE":
                        cell = act.get("target_cell")
                        for c in state.get("board_cells", []):
                            if c.get("index") == cell:
                                stats[name]["threat"].append(float(c.get("enemy_threat_count", 0)))
                                break

                state, _, done, _, _ = arena.step(act)
                if done:
                    break

    print("按血量比例分组的模型行为：\n")
    print("%-6s %8s %8s %8s %10s %8s" % ("局面", "攻击占比", "移动占比", "施法占比", "落点威胁", "样本"))
    print("-" * 60)
    rows = []
    for name, _, _ in BUCKETS:
        s = stats[name]
        types = s["type"]
        n = len(types)
        if n == 0:
            print("%-6s %8s" % (name, "无数据"))
            continue
        atk = sum(1 for t in types if t == "ATTACK") / n
        mov = sum(1 for t in types if t == "MOVE") / n
        spl = sum(1 for t in types if t == "SPELLCAST") / n
        thr = float(np.mean(s["threat"])) if s["threat"] else float("nan")
        rows.append((name, atk, mov, spl, thr, n))
        print("%-6s %7.1f%% %7.1f%% %7.1f%% %10.3f %8d" % (name, atk * 100, mov * 100, spl * 100, thr, n))

    if len(rows) >= 2:
        lead = next((r for r in rows if r[0] == "领先"), None)
        trail = next((r for r in rows if r[0] == "落后"), None)
        print("\n判据：领先 vs 落后")
        if lead and trail:
            d_atk = (lead[1] - trail[1]) * 100
            d_thr = lead[4] - trail[4]
            print("  攻击占比差 %+.1f 个百分点" % d_atk)
            print("  落点威胁差 %+.3f" % d_thr)
            blind = abs(d_atk) < 3 and abs(d_thr) < 0.05
            print("\n  => %s" % ("模型对优劣势几乎无反应（分不出形势）" if blind
                                 else "模型在优势/劣势下行为有差异（能分形势）"))
            print("     结论：%s" % ("L2（形势判断）值得做" if blind
                                     else "L2 可能重复已有失败，不建议做"))

    Path("runs/situation_report.json").write_text(
        json.dumps([dict(bucket=r[0], attack=r[1], move=r[2], spell=r[3],
                         threat=None if r[4] != r[4] else r[4], n=r[5]) for r in rows],
                   indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
