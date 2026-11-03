"""Collect counterfactual data using engine branch simulation.

Why: the earlier outcome predictor learned only the average HP drift (per-action std 0.0004
against a label std of 0.08) because every state in the dataset had exactly one action -- the
one the engine chose.  With snapshot/restore we can now ask the engine "what would happen if
this unit did X instead of Y" on the same board, which is the missing supervision.

For each decision point we snapshot, then probe the policy's top-K candidates, recording the
resulting HP change for each.  The episode itself advances with the policy's argmax so the
states we visit stay on-distribution.

Output: a compressed npz with (obs, action_index, delta_own_hp, delta_enemy_hp, terminal,
winner) so the predictor can learn an action-conditional outcome model.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from large_candidate_policy import build_large_model
from train_curriculum import engine, write_json
from vt2_observation import (encode_observation, action_masks, GLOBAL_OFFSET, GLOBAL_NAMES)

HP_OWN = GLOBAL_OFFSET + GLOBAL_NAMES.index("friendly_hp")
HP_ENEMY = GLOBAL_OFFSET + GLOBAL_NAMES.index("enemy_hp")

SCENES = [([4, 2, 15], [6, 3, 30]),
          ([6, 2, 31], [4, 3, 32]),
          ([48, 13, 15], [51, 14, 30]),
          ([22, 24, 40], [23, 25, 59]),
          ([41, 44, 20], [42, 45, 43])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--battles", type=int, default=400)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                      FHEROES2_RL_HERO_EXTRA_SPELLS="1")

    from stable_baselines3.common.save_util import load_from_zip_file
    _, params, _ = load_from_zip_file(args.checkpoint, device="cpu")
    has_attn = any("action_attn" in k for k in params["policy"])
    model = build_large_model(args.checkpoint, 1e-5, action_attention=has_attn)

    scenes = []
    for i in range(args.battles):
        mine, theirs = SCENES[i % len(SCENES)]
        size = 9 + (i % 6)
        scenes.append(dict(seed=9_100_000 + i, dummy=False,
                           attacker=[dict(monster=int(m), count=size) for m in theirs],
                           defender=[dict(monster=int(m), count=size) for m in mine],
                           group="three"))
    path = Path("cf_scenes.json")
    write_json(path, scenes)

    obs_buf, act_buf, d_own, d_enemy, term_buf, win_buf, group_buf = [], [], [], [], [], [], []
    decisions = 0
    started = time.perf_counter()

    with engine(path, "defender", reward_version="melee_v2") as arena:
        for ep in range(args.battles):
            state, _ = arena.reset()
            step = 0
            while state and not state["battle_over"]:
                valid = state["valid_actions"]
                if not valid:
                    break
                obs = encode_observation(state)
                mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
                with torch.no_grad():
                    logits = model.policy.get_distribution(
                        torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    ).distribution.logits
                    logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)
                top = torch.topk(logits[0, :len(valid)], min(args.topk, len(valid))).indices.tolist()

                base_own = float(obs[HP_OWN]); base_enemy = float(obs[HP_ENEMY])
                token = arena.snapshot()
                for idx in top:
                    try:
                        nxt = arena.probe(valid[idx], token)
                    except Exception:
                        continue
                    if not nxt:
                        continue
                    n_obs = encode_observation(nxt)
                    obs_buf.append(obs)
                    act_buf.append(idx)
                    d_own.append(float(n_obs[HP_OWN]) - base_own)
                    d_enemy.append(float(n_obs[HP_ENEMY]) - base_enemy)
                    term_buf.append(bool(nxt.get("battle_over")))
                    win_buf.append(1 if nxt.get("winner_side") == "defender" else 0)
                    group_buf.append(SCENES[ep % len(SCENES)][0][0])
                decisions += 1

                # 用策略自己的选择推进，保持局面分布不偏移
                arena.restore(token)
                state, _, done, _, _ = arena.step(valid[int(logits.argmax())])
                step += 1
                if done:
                    break
            if (ep + 1) % 50 == 0:
                el = time.perf_counter() - started
                print("局 %d/%d  决策点 %d  样本 %d  用时 %.0fs  预计剩余 %.0fs"
                      % (ep + 1, args.battles, decisions, len(obs_buf), el,
                         el / (ep + 1) * (args.battles - ep - 1)), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        obs=np.asarray(obs_buf, dtype=np.float32),
        action=np.asarray(act_buf, dtype=np.int16),
        delta_own=np.asarray(d_own, dtype=np.float32),
        delta_enemy=np.asarray(d_enemy, dtype=np.float32),
        terminal=np.asarray(term_buf, dtype=bool),
        win=np.asarray(win_buf, dtype=np.int8),
        group=np.asarray(group_buf, dtype=np.int16),
    )
    print("\n保存 %s" % args.out, flush=True)
    print("决策点 %d  样本 %d  平均每点 %.1f 个动作"
          % (decisions, len(obs_buf), len(obs_buf) / max(1, decisions)), flush=True)
    d = np.asarray(d_own); e = np.asarray(d_enemy)
    print("Δ我方 std %.5f | Δ敌方 std %.5f" % (d.std(), e.std()), flush=True)
    print("总耗时 %.0fs" % (time.perf_counter() - started), flush=True)


if __name__ == "__main__":
    main()
