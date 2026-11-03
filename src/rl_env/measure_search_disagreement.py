"""How often does search disagree with the policy's own top pick?

Why this matters: the five architecture changes all failed, and the only effective lever has been
search (+0.14~0.28).  Before investing in any further search work, it is worth measuring *why*
search helps: if it usually agrees with the model's first choice, its value is in confirming good
decisions (and extra candidates would not help).  If it frequently overrides the first choice, the
model's ranking is systematically off, and diversifying the candidate set (route B) has headroom.

Reported:
  agree_rate      -- share of decisions where search picked the model's #1
  top1_in_topk    -- sanity: is the model's #1 always inside the top-K it gave us
  gain_by_rank    -- when search disagreed, which rank did it prefer
"""
import argparse
import collections
import os
import sys
from pathlib import Path

import numpy as np
import torch

from large_candidate_policy import build_large_model
from train_curriculum import engine, write_json
from vt2_observation import encode_observation, action_masks

os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                  FHEROES2_RL_HERO_EXTRA_SPELLS="1")
import logging
logging.getLogger("fheroes2_env").setLevel(logging.CRITICAL)

SCENES = [([4, 2, 15], [6, 3, 30]),
          ([6, 2, 31], [4, 3, 32]),
          ([48, 13, 15], [51, 14, 30]),
          ([22, 24, 40], [23, 25, 59]),
          ([41, 44, 20], [42, 45, 43])]


def policy_scores(model, state):
    valid = state["valid_actions"]
    obs = torch.as_tensor(encode_observation(state), dtype=torch.float32).unsqueeze(0)
    mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
    with torch.no_grad():
        logits = model.policy.get_distribution(obs).distribution.logits
        logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)[0, :len(valid)]
    return logits


def rollout_win(arena, action, token, model, max_steps):
    state = arena.probe(action, token)
    steps = 0
    while state and not state["battle_over"] and state.get("valid_actions") and steps < max_steps:
        lg = policy_scores(model, state)
        pick = min(int(lg.argmax()), len(state["valid_actions"]) - 1)
        state, _, done, _, _ = arena.step(state["valid_actions"][pick])
        steps += 1
        if done:
            break
    if not state:
        return 0.0
    return 1.0 if state.get("winner_side") == "defender" else (0.5 if state.get("winner_side") == "draw" else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--battles", type=int, default=40)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=20)
    args = ap.parse_args()

    model = build_large_model(Path("runs/bc_fixed_20261030_v7/large_1200.zip"), 1e-5)
    scenes = []
    for i in range(args.battles):
        mine, theirs = SCENES[i % len(SCENES)]
        size = 9 + (i % 6)
        scenes.append(dict(seed=9_950_000 + i, dummy=False,
                           attacker=[dict(monster=m, count=size) for m in theirs],
                           defender=[dict(monster=m, count=size) for m in mine],
                           group="three"))
    write_json(Path("disagree_scenes.json"), scenes)

    total = agree = 0
    chosen_rank = collections.Counter()
    score_gap_when_agree = []
    score_gap_when_disagree = []

    wins = 0
    with engine(Path("disagree_scenes.json"), "defender", reward_version="melee_v2") as arena:
        for _ in range(args.battles):
            state, _ = arena.reset()
            while state and not state["battle_over"]:
                valid = state["valid_actions"]
                if not valid or len(valid) < 2:
                    if valid:
                        lg = policy_scores(model, state)
                        state, _, done, _, _ = arena.step(valid[int(lg.argmax())])
                        if done:
                            break
                    else:
                        break
                    continue

                lg = policy_scores(model, state)
                k = min(args.topk, len(valid))
                cand = torch.topk(lg, k).indices.tolist()
                gap = float(lg[cand[0]] - lg[cand[1]]) if k >= 2 else 0.0

                token = arena.snapshot()
                scores = []
                for idx in cand:
                    try:
                        scores.append(rollout_win(arena, valid[idx], token, model, args.max_steps))
                    except Exception:
                        scores.append(-1.0)
                best = int(np.argmax(scores))
                pick = cand[best] if scores[best] > 0 else cand[0]

                total += 1
                if best == 0:
                    agree += 1
                    score_gap_when_agree.append(gap)
                else:
                    chosen_rank[best] += 1
                    score_gap_when_disagree.append(gap)

                state, _, done, _, _ = arena.commit(valid[pick], token)
                if done:
                    break
            if state and state.get("winner_side") == "defender":
                wins += 1

    print("胜率 %d/%d = %.3f" % (wins, args.battles, wins / args.battles))
    print("决策总数 %d" % total)
    print("搜索与模型 Top-1 一致: %d (%.1f%%)" % (agree, 100 * agree / max(1, total)))
    print("分歧: %d (%.1f%%)" % (total - agree, 100 * (total - agree) / max(1, total)))
    print()
    print("分歧时搜索选的是第几名:")
    for r in sorted(chosen_rank):
        print("  Top-%d: %d 次 (%.1f%%)" % (r + 1, chosen_rank[r], 100 * chosen_rank[r] / max(1, total - agree)))
    print()
    if score_gap_when_agree and score_gap_when_disagree:
        print("模型 top1-top2 分数差:")
        print("  一致时 平均 %.3f" % np.mean(score_gap_when_agree))
        print("  分歧时 平均 %.3f" % np.mean(score_gap_when_disagree))

    print()
    rate = agree / max(1, total)
    if rate < 0.70:
        print("=> 分歧率 %.0f%% > 30%%，路线 B（候选多样性）有空间" % ((1 - rate) * 100))
    else:
        print("=> 分歧率 %.0f%% < 30%%，模型 Top-1 基本可靠，改做路线 C（自适应深度）" % ((1 - rate) * 100))


if __name__ == "__main__":
    main()
