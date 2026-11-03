"""Trace every decision where search overrides the policy, in full detail.

Goal (user's question): the model's top-1 is right 97.5% of the time, and only 9 of 358 decisions
get overridden -- yet those 9 flip 8 of 40 games.  What exactly is the model getting wrong at
those points?  Understanding the failure pattern is a prerequisite for making the error rate go
down.

For every disagreement we dump:
  - board summary (hp totals, alive counts, whose turn)
  - the model's top-k with scores and score margins
  - what each candidate's rollout scored (win/loss/draw) and how long it ran
  - which candidate search picked, and what the policy's margin was

Then it prints the game outcome, so a reader can see whether the override saved the game.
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
from large_candidate_policy import build_large_model            # noqa: E402
from train_curriculum import engine, write_json                  # noqa: E402
from vt2_observation import (encode_observation, action_masks,    # noqa: E402
                             GLOBAL_OFFSET, GLOBAL_NAMES)

logging.getLogger("fheroes2_env").setLevel(logging.CRITICAL)
os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                  FHEROES2_RL_HERO_EXTRA_SPELLS="1")

G = GLOBAL_OFFSET
IDX = {n: G + i for i, n in enumerate(GLOBAL_NAMES)}

SCENES = [([4, 2, 15], [6, 3, 30]),
          ([6, 2, 31], [4, 3, 32]),
          ([48, 13, 15], [51, 14, 30]),
          ([22, 24, 40], [23, 25, 59]),
          ([41, 44, 20], [42, 45, 43])]


def describe(state):
    units = state["units"]
    mine = [u for u in units if u["side"] == "defender" and u.get("count", 0) > 0]
    theirs = [u for u in units if u["side"] == "attacker" and u.get("count", 0) > 0]
    return ("我方 %d 个(%d血) vs 敌方 %d 个(%d血)"
            % (len(mine), sum(u["hp_total"] for u in mine),
               len(theirs), sum(u["hp_total"] for u in theirs)))


def act_str(a):
    t = a["type"]
    if t == "MOVE":
        return "移动→格%s" % a.get("target_cell")
    if t == "ATTACK":
        return "攻击→单位%s" % a.get("target_uid")
    if t == "SPELLCAST":
        return "施法%s→格%s" % (a.get("spell_id"), a.get("target_cell"))
    return t


def policy_logits(model, state):
    valid = state["valid_actions"]
    obs = torch.as_tensor(encode_observation(state), dtype=torch.float32).unsqueeze(0)
    mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
    with torch.no_grad():
        lg = model.policy.get_distribution(obs).distribution.logits
        lg = lg.masked_fill(~mask.unsqueeze(0), -1e9)[0, :len(valid)]
    return lg


def rollout(arena, action, token, model, max_steps):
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
        return 0.0, steps
    w = state.get("winner_side")
    return (1.0 if w == "defender" else (0.5 if w == "draw" else 0.0)), steps


def main():
    battles = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    topk = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    max_steps = int(sys.argv[3]) if len(sys.argv) > 3 else 100

    model = build_large_model(Path("runs/bc_fixed_20261030_v7/large_1200.zip"), 1e-5)
    scenes = []
    for i in range(battles):
        mine, theirs = SCENES[i % len(SCENES)]
        size = 9 + (i % 6)
        scenes.append(dict(seed=9_970_000 + i, dummy=False,
                           attacker=[dict(monster=m, count=size) for m in theirs],
                           defender=[dict(monster=m, count=size) for m in mine],
                           group="three"))
    write_json(Path("trace_scenes.json"), scenes)

    total = agree = 0
    rows = []
    wins_search = wins_base = 0

    with engine(Path("trace_scenes.json"), "defender", reward_version="melee_v2") as arena:
        for g in range(battles):
            state, _ = arena.reset()
            game_log = []
            while state and not state["battle_over"]:
                valid = state["valid_actions"]
                if not valid:
                    break
                if len(valid) < 2:
                    lg = policy_logits(model, state)
                    state, _, done, _, _ = arena.step(valid[int(lg.argmax())])
                    if done:
                        break
                    continue

                lg = policy_logits(model, state)
                k = min(topk, len(valid))
                cand = torch.topk(lg, k).indices.tolist()
                margin = float(lg[cand[0]] - lg[cand[1]]) if k >= 2 else 99.0

                token = arena.snapshot()
                scores = []
                for idx in cand:
                    sc, st = rollout(arena, valid[idx], token, model, max_steps)
                    scores.append((sc, st))
                best = int(np.argmax([s[0] for s in scores]))
                pick_idx = cand[best] if scores[best][0] > 0 else cand[0]

                total += 1
                if best == 0:
                    agree += 1
                else:
                    rows.append(dict(
                        game=g, decision=len(game_log), board=describe(state),
                        margin=round(margin, 2),
                        cands=[dict(rank=r + 1, act=act_str(valid[cand[r]]),
                                    score=round(float(lg[cand[r]]), 2),
                                    rollout=scores[r][0], steps=scores[r][1])
                               for r in range(k)],
                        picked=best + 1))

                game_log.append(act_str(valid[pick_idx]))
                state, _, done, _, _ = arena.commit(valid[pick_idx], token)
                if done:
                    break

            if state and state.get("winner_side") == "defender":
                wins_search += 1

    print("=== 搜索版：%d/%d = %.3f ===" % (wins_search, battles, wins_search / battles))
    print("决策 %d，一致 %d (%.1f%%)，分歧 %d (%.1f%%)"
          % (total, agree, 100 * agree / total, total - agree, 100 * (total - agree) / total))
    print()

    print("=== 分歧点明细（共 %d 个）===" % len(rows))
    for r in rows:
        print("\n[局%d 第%d步] %s" % (r["game"], r["decision"] + 1, r["board"]))
        print("  模型 top1-top2 分数差: %.2f" % r["margin"])
        for c in r["cands"]:
            mark = " ←搜索选" if c["rank"] == r["picked"] else ""
            print("    #%d %-18s 分数%7.2f  rollout=%.1f (%d步)%s"
                  % (c["rank"], c["act"], c["score"], c["rollout"], c["steps"], mark))

    # 汇总：分歧点的共同特征
    if rows:
        print("\n=== 分歧点统计 ===")
        print("平均分数差: %.2f" % np.mean([r["margin"] for r in rows]))
        print("搜索选中排名的分布:", dict(collections.Counter(r["picked"] for r in rows)))
        # rollout 步数分布
        steps_all = [c["steps"] for r in rows for c in r["cands"]]
        print("rollout 平均步数: %.1f（最大 %d）" % (np.mean(steps_all), max(steps_all)))
        # 有多少分歧点是「模型 Top-1 的 rollout 全输」
        top1_lose = sum(1 for r in rows if r["cands"][0]["rollout"] == 0.0)
        print("模型 Top-1 的 rollout 判输的比例: %d/%d" % (top1_lose, len(rows)))

    Path("runs/disagreement_trace.json").write_text(
        json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
