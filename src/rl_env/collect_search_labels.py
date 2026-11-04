"""Distil the search's choices back into the policy.

Why this is the right move now (2026-11-03): we traced all 9 disagreements in 40 games and every
one of them happened while the agent was *behind* on HP.  In those positions the policy's scores
barely correlate with the actual outcome -- case 7 had the policy confident by 30 points on a
move that loses, while a move it scored 30 points lower wins.  Search saves those games because
it measures outcomes instead of trusting the scorer.

So: let search be the teacher.  Run the current model + search, record the action search chose at
every decision point, then behaviour-clone the model onto those labels.  This is the AlphaZero
loop (search improves the policy, the improved policy makes search cheaper), applied at 1 ply.

Output layout matches bc_data_120k.npz so train_bc_large.py can consume it directly.
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from large_candidate_policy import build_large_model            # noqa: E402
from train_curriculum import engine, write_json                  # noqa: E402
from vt2_observation import (encode_observation, action_masks,    # noqa: E402
                             OBS_DIM, MAX_ACTIONS)

logging.getLogger("fheroes2_env").setLevel(logging.CRITICAL)
os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                  FHEROES2_RL_HERO_EXTRA_SPELLS="1")

SCENES = [([4, 2, 15], [6, 3, 30]),
          ([6, 2, 31], [4, 3, 32]),
          ([48, 13, 15], [51, 14, 30]),
          ([22, 24, 40], [23, 25, 59]),
          ([41, 44, 20], [42, 45, 43])]


def policy_logits(model, state):
    valid = state["valid_actions"]
    obs = torch.as_tensor(encode_observation(state), dtype=torch.float32).unsqueeze(0)
    mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
    with torch.no_grad():
        lg = model.policy.get_distribution(obs).distribution.logits
        lg = lg.masked_fill(~mask.unsqueeze(0), -1e9)[0, :len(valid)]
    return lg


def rollout_scalar(arena, action, token, model, max_steps, agent_side="defender"):
    """探一步后由策略走完，返回该分支的胜负分。

    `agent_side` 必须跟随 --side：早先这里写死 "defender"，采攻方时把「守方赢」
    当成 1.0 分，搜索等于在帮对手选赢法（攻方采集胜率因此只有 2.2%）。
    """
    state = arena.probe(action, token)
    steps = 0
    while state and not state["battle_over"] and state.get("valid_actions") and steps < max_steps:
        lg = policy_logits(model, state)
        pick = min(int(lg.argmax()), len(state["valid_actions"]) - 1)
        state, _, done, _, _ = arena.step(state["valid_actions"][pick])
        steps += 1
        if done:
            break
    if not state:
        return 0.0
    w = state.get("winner_side")
    return 1.0 if w == agent_side else (0.5 if w == "draw" else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--battles", type=int, default=600)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("runs/search_labels.npz"))
    ap.add_argument("--side", default="defender")
    ap.add_argument("--scene-source", default="fixed", choices=("fixed", "batch"),
                    help="fixed=原来 5 个固定对阵（守方一直用它）；batch=与评估同分布的随机场景池")
    ap.add_argument("--scene-index", type=int, default=801,
                    help="batch 场景索引；801 与评估用的 800 故意错开，避免标签覆盖评估集")
    ap.add_argument("--scene-file", type=Path, default=Path("distil_scenes.json"))
    ap.add_argument("--checkpoint", type=Path,
                    default=Path("runs/bc_fixed_20261030_v7/large_1200.zip"))
    args = ap.parse_args()

    model = build_large_model(args.checkpoint, 1e-5)
    if args.scene_source == "batch":
        from train_large_policy import batch as scene_batch
        scenes = scene_batch(args.scene_index, args.battles)
    else:
        scenes = []
        for i in range(args.battles):
            mine, theirs = SCENES[i % len(SCENES)]
            size = 9 + (i % 6)
            scenes.append(dict(seed=9_980_000 + i, dummy=False,
                               attacker=[dict(monster=m, count=size) for m in theirs],
                               defender=[dict(monster=m, count=size) for m in mine],
                               group="three"))
    write_json(args.scene_file, scenes)

    obs_buf, mask_buf, act_buf = [], [], []
    agree = total = wins = 0
    searched = 0

    with engine(args.scene_file, args.side, reward_version="melee_v2") as arena:
        for g in range(args.battles):
            state, _ = arena.reset()
            while state and not state["battle_over"]:
                valid = state["valid_actions"]
                if not valid:
                    break

                obs = encode_observation(state)
                mask = action_masks(state)
                lg = policy_logits(model, state)

                if len(valid) >= 2:
                    k = min(args.topk, len(valid))
                    cand = torch.topk(lg, k).indices.tolist()
                    token = arena.snapshot()
                    scores = []
                    for idx in cand:
                        try:
                            scores.append(rollout_scalar(arena, valid[idx], token, model, args.max_steps, args.side))
                        except Exception:
                            scores.append(-1.0)
                    best = int(np.argmax(scores))
                    pick = cand[best] if scores[best] > 0 else cand[0]
                    searched += 1
                    if best == 0:
                        agree += 1
                else:
                    pick = int(lg.argmax())

                total += 1
                obs_buf.append(obs)
                mask_buf.append(mask)
                act_buf.append(pick)

                state, _, done, _, _ = arena.commit(valid[pick], token) if len(valid) >= 2 else arena.step(valid[pick])
                if done:
                    break

            if state and state.get("winner_side") == args.side:
                wins += 1

    obs_arr = np.asarray(obs_buf, dtype=np.float32)
    mask_arr = np.asarray(mask_buf, dtype=np.float32)
    act_arr = np.asarray(act_buf, dtype=np.int64)
    episode = np.zeros(len(act_arr), dtype=np.int32)
    step = np.arange(len(act_arr), dtype=np.int32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, obs=obs_arr, mask=mask_arr, action=act_arr,
                        episode=episode, step=step, side=np.zeros(len(act_arr), dtype=np.int32))

    print("局数 %d  胜率 %d/%d = %.3f" % (args.battles, wins, args.battles, wins / args.battles))
    print("样本 %d  决策 %d  搜索执行 %d" % (len(act_arr), total, searched))
    print("搜索与模型 Top-1 一致 %d (%.1f%%)" % (agree, 100 * agree / max(1, searched)))
    print("已保存 %s" % args.out)


if __name__ == "__main__":
    main()
