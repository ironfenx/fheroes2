"""Diagnose where the 0.510 checkpoint actually loses battles.

Prior analysis only looked at win rates and action-type counts, which came out identical
between wins and losses -- so the difference is not *what kind* of action is taken but *which*
one.  This records every decision with the board state around it, so we can see whether spells
are being wasted, which unit dies first, and whether losses are decided in the first turn.

Run with the checkpoint that scored 0.510 and compare the per-decision trace of wins vs losses.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from large_candidate_policy import build_large_model
from train_curriculum import engine, write_json
from vt2_observation import encode_observation, action_masks

SCENES = [([4, 2, 15], [6, 3, 30]),
          ([6, 2, 31], [4, 3, 32]),
          ([48, 13, 15], [51, 14, 30]),
          ([22, 24, 40], [23, 25, 59]),
          ([41, 44, 20], [42, 45, 43])]
NAMES = {4: "长枪+弓手+狼", 6: "剑士+弓手+鬼", 48: "铁人+法师+狼",
         22: "半人马+矮人+独角兽", 41: "狮鹫+十字军+德鲁伊"}


def side_hp(state, side):
    return sum(u["hp_total"] for u in state["units"] if u["side"] == side and u["count"] > 0)


def snapshot(state):
    own, enemy = "defender", "attacker"
    archers = [u for u in state["units"]
               if u["side"] == own and u.get("is_archer") and u.get("count", 0) > 0]
    return dict(
        step=state.get("turn"),
        own_hp=side_hp(state, own),
        enemy_hp=side_hp(state, enemy),
        arch_alive=len(archers),
        arch_hp=sum(u["hp_total"] for u in archers),
        arch_threat=sum(1 for u in archers if u.get("enemy_threat_count", 0) > 0),
        units_alive=sum(1 for u in state["units"]
                        if u["side"] == own and u.get("count", 0) > 0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--battles", type=int, default=25)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                      FHEROES2_RL_HERO_EXTRA_SPELLS="1")

    # 带注意力的存档要按同样结构重建
    from stable_baselines3.common.save_util import load_from_zip_file
    _, params, _ = load_from_zip_file(args.checkpoint, device="cpu")
    has_attn = any("action_attn" in k for k in params["policy"])
    model = build_large_model(args.checkpoint, 1e-5, action_attention=has_attn)

    scenes = []
    for i in range(args.battles):
        mine, theirs = SCENES[i % len(SCENES)]
        size = 8 + (i % 7)
        scenes.append(dict(seed=8_700_000 + i, dummy=False,
                           attacker=[dict(monster=int(m), count=size) for m in theirs],
                           defender=[dict(monster=int(m), count=size) for m in mine],
                           group="three"))
    path = Path("diagnose_scenes.json")
    write_json(path, scenes)

    rows = []
    with engine(path, "defender", reward_version="melee_v2") as arena:
        for i in range(args.battles):
            state, _ = arena.reset()
            trace, casts = [], []
            while state and not state["battle_over"]:
                snap = snapshot(state)
                valid = state["valid_actions"]
                if not valid:
                    break
                obs = torch.as_tensor(encode_observation(state), dtype=torch.float32).unsqueeze(0)
                mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
                with torch.no_grad():
                    logits = model.policy.get_distribution(obs).distribution.logits
                    logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)
                pick = int(logits.argmax())
                chosen = valid[min(pick, len(valid) - 1)]
                if chosen.get("type") == "SPELLCAST":
                    casts.append(dict(step=snap["step"], name=chosen.get("spell_name"),
                                      target=chosen.get("target_cell"),
                                      enemy_hp_after=None))
                snap["action"] = chosen.get("type")
                trace.append(snap)
                state, _, done, _, _ = arena.step(chosen)
                if done:
                    break
            if not trace:
                continue
            rows.append(dict(
                pairing=NAMES.get(scenes[i]["defender"][0]["monster"], "?"),
                win=bool(state and state.get("winner_side") == "defender"),
                steps=len(trace),
                first=dict(own_hp=trace[0]["own_hp"], enemy_hp=trace[0]["enemy_hp"]),
                last=dict(own_hp=trace[-1]["own_hp"], enemy_hp=trace[-1]["enemy_hp"]),
                own_hp_series=[t["own_hp"] for t in trace],
                enemy_hp_series=[t["enemy_hp"] for t in trace],
                arch_series=[t["arch_alive"] for t in trace],
                arch_threat_series=[t["arch_threat"] for t in trace],
                spells=[c["name"] for c in casts],
                n_spells=len(casts),
            ))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")

    wins = [r for r in rows if r["win"]]
    loss = [r for r in rows if not r["win"]]
    print("局数 %d（赢 %d / 输 %d）" % (len(rows), len(wins), len(loss)))
    for label, group in (("赢局", wins), ("输局", loss)):
        if not group:
            continue
        print("\n--- %s ---" % label)
        print("  平均步数      %.1f" % (sum(r["steps"] for r in group) / len(group)))
        print("  平均施法次数  %.1f" % (sum(r["n_spells"] for r in group) / len(group)))
        dmg = [(r["first"]["enemy_hp"] - r["last"]["enemy_hp"]) for r in group]
        print("  对敌总伤害    %.0f" % (sum(dmg) / len(dmg)))
        print("  首步后弓手存活 %.1f" % (sum(r["arch_series"][1] if len(r["arch_series"]) > 1
                                          else r["arch_series"][0] for r in group) / len(group)))


if __name__ == "__main__":
    main()
