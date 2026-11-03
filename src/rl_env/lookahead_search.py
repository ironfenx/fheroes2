"""Full-battle lookahead: for each candidate, play the rest of the game out and score the win.

Every earlier attempt optimised a proxy.  Payoff injection priced one action's damage.  The
counterfactual predictor learned one-step HP swings and, when used to re-rank, made things much
worse (0.675 -> 0.350) because short-term damage is not the objective.

This does not use a proxy.  For each of the policy's top-K candidates it probes the action, then
continues with the policy itself until the battle ends, and scores the actual result.  That is a
1-ply search with a policy rollout -- the cheapest form of search that optimises the real
objective rather than a stand-in.

Cost: ~K * remaining_steps * 3.8 ms per decision.  The branch machinery is already verified
reproducible (see verify_branch_sim.py), so branches do not leak into each other.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

from large_candidate_policy import build_large_model
from train_curriculum import engine, write_json
from vt2_observation import encode_observation, action_masks

AGENT_SIDE = "defender"

SCENES = [([4, 2, 15], [6, 3, 30]),
          ([6, 2, 31], [4, 3, 32]),
          ([48, 13, 15], [51, 14, 30]),
          ([22, 24, 40], [23, 25, 59]),
          ([41, 44, 20], [42, 45, 43])]


def argmax_action(model, state):
    valid = state["valid_actions"]
    obs = torch.as_tensor(encode_observation(state), dtype=torch.float32).unsqueeze(0)
    mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
    with torch.no_grad():
        logits = model.policy.get_distribution(obs).distribution.logits
        logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)
    return min(int(logits.argmax()), len(valid) - 1)


def rollout_win(arena, action, token, model, max_steps):
    """Probe `action`, then let the policy finish. Returns 1 / 0.5 / 0."""
    state = arena.probe(action, token)
    steps = 0
    while state and not state["battle_over"] and state.get("valid_actions") and steps < max_steps:
        pick = argmax_action(model, state)
        state, _, done, _, _ = arena.step(state["valid_actions"][pick])
        steps += 1
        if done:
            break
    if not state:
        return 0.0
    winner = state.get("winner_side")
    # 只用纯胜负。加入「剩余血量」作为并列时的判别项会让胜率从 0.860 掉到 0.830，
    # 因为模型会为了「赢得更漂亮」而选保守动作——这与 F 分析中「模型已过度保守」一致。
    return 1.0 if winner == AGENT_SIDE else (0.5 if winner == "draw" else 0.0)


def play(model, scenes_path, battles, topk, max_steps, use_search, side="defender"):
    wins = steps_total = 0
    searched = 0
    with engine(scenes_path, side, reward_version="melee_v2") as arena:
        for _ in range(battles):
            state, _ = arena.reset()
            while state and not state["battle_over"]:
                valid = state["valid_actions"]
                if not valid:
                    break
                if use_search and len(valid) > 1:
                    obs = torch.as_tensor(encode_observation(state), dtype=torch.float32).unsqueeze(0)
                    mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
                    with torch.no_grad():
                        logits = model.policy.get_distribution(obs).distribution.logits
                        logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)
                    k = min(topk, len(valid))
                    cand = torch.topk(logits[0, :len(valid)], k).indices.tolist()
                    token = arena.snapshot()
                    scores = []
                    for idx in cand:
                        try:
                            scores.append(rollout_win(arena, valid[idx], token, model, max_steps))
                        except Exception:
                            scores.append(-1.0)
                    best = int(np.argmax(scores))
                    # 全部分支都不赢时，退回策略原本的选择，避免被一次异常分支带偏
                    pick = cand[best] if scores[best] > 0 else int(logits.argmax())
                    state, _, done, _, _ = arena.commit(valid[pick], token)
                    searched += 1
                else:
                    pick = argmax_action(model, state)
                    state, _, done, _, _ = arena.step(valid[pick])
                steps_total += 1
                if done:
                    break
            wins += int(state and state.get("winner_side") == AGENT_SIDE)
    return wins / battles, steps_total / battles, searched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--battles", type=int, default=40)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=100,
                    help="hard cap on rollout length. 100 is far above the longest observed battle (~10 steps), so truncation never affects a normal game; it only stops runaway loops")
    ap.add_argument("--side", default="defender", choices=("defender","attacker"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    global AGENT_SIDE
    AGENT_SIDE = args.side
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
        scenes.append(dict(seed=9_400_000 + i, dummy=False,
                           attacker=[dict(monster=int(m), count=size) for m in theirs],
                           defender=[dict(monster=int(m), count=size) for m in mine],
                           group="three"))
    path = Path("lookahead_scenes.json")
    write_json(path, scenes)

    import time
    t0 = time.perf_counter()
    wr, st, n = play(model, path, args.battles, args.topk, args.max_steps, use_search=False, side=args.side)
    base_sec = time.perf_counter() - t0
    print("基线（无搜索）  胜率 %.3f  步数 %.1f  用时 %.0fs" % (wr, st, base_sec), flush=True)

    t0 = time.perf_counter()
    wr2, st2, n2 = play(model, path, args.battles, args.topk, args.max_steps, use_search=True, side=args.side)
    search_sec = time.perf_counter() - t0
    print("整局前瞻 K=%d  胜率 %.3f  步数 %.1f  搜索 %d 次  用时 %.0fs  慢 %.1fx"
          % (args.topk, wr2, st2, n2, search_sec, search_sec / max(1e-9, base_sec)), flush=True)
    print("变化 %+.3f" % (wr2 - wr), flush=True)


if __name__ == "__main__":
    main()
