"""Measure how badly a checkpoint's critic predicts real discounted returns.

Behaviour cloning only optimises the action scorer, but the scorer and the critic share
`context_net`, so the shared representation drifts toward "which action looks right" and the
value head silently collapses (std 7.64 -> 0.60 after BC on the same 300 states).  PPO then
computes advantages from a value function that can only output +-1.8 while real returns reach
+-12.7, which is why every fine-tune we tried degraded the policy.

This script quantifies the gap on fresh battles so the critic warm-up has a measurable target.
"""
import argparse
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


def discounted(rewards, gamma=0.99):
    out, running = [], 0.0
    for r in reversed(rewards):
        running = r + gamma * running
        out.append(running)
    return list(reversed(out))


def rollout(model, scenes_path, side, battles, seed_base):
    """Play with the policy's own actions and record (obs, value, discounted return)."""
    obs_list, val_list, ret_list = [], [], []
    with engine(scenes_path, side, reward_version="melee_v2") as arena:
        for _ in range(battles):
            state, _ = arena.reset()
            rows, rewards = [], []
            while state and not state["battle_over"]:
                obs = encode_observation(state)
                valid = state["valid_actions"]
                if not valid:
                    break
                with torch.no_grad():
                    mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
                    logits = model.policy.get_distribution(
                        torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    ).distribution.logits.masked_fill(~mask.unsqueeze(0), -1e9)
                    value = float(model.policy(
                        torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[1].squeeze())
                action = int(logits.argmax())
                state, reward, done, _, _ = arena.step(valid[action])
                rows.append((obs, value))
                rewards.append(float(reward))
                if done:
                    break
            if not rows:
                continue
            returns = discounted(rewards)
            for (obs, value), ret in zip(rows, returns):
                obs_list.append(obs)
                val_list.append(value)
                ret_list.append(ret)
    return (np.asarray(obs_list, dtype=np.float32),
            np.asarray(val_list, dtype=np.float32),
            np.asarray(ret_list, dtype=np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--battles", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(8)
    model = build_large_model(args.checkpoint, 1e-5)
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                      FHEROES2_RL_HERO_EXTRA_SPELLS="1")

    scenes = []
    for i in range(args.battles):
        mine, theirs = SCENES[i % len(SCENES)]
        size = 8 + (i % 7)
        scenes.append(dict(seed=8_500_000 + i, dummy=False,
                           attacker=[dict(monster=int(m), count=size) for m in theirs],
                           defender=[dict(monster=int(m), count=size) for m in mine],
                           group="three"))
    path = Path("critic_probe_scenes.json")
    write_json(path, scenes)

    obs, val, ret = rollout(model, path, "defender", args.battles, 0)
    if len(obs) == 0:
        raise SystemExit("no decisions collected")
    err = val - ret
    result = dict(
        battles=args.battles, decisions=int(len(obs)),
        value_mean=float(val.mean()), value_std=float(val.std()),
        value_min=float(val.min()), value_max=float(val.max()),
        return_mean=float(ret.mean()), return_std=float(ret.std()),
        return_min=float(ret.min()), return_max=float(ret.max()),
        mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err ** 2).mean())),
        # 判定标准：价值标准差与回报标准差之比，1.0 为理想
        std_ratio=float(val.std() / max(1e-6, ret.std())),
        bias=float(err.mean()),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    import json
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for k, v in result.items():
        print("%-12s %s" % (k, v))
    np.savez(args.out.with_suffix(".npz"), obs=obs, value=val, ret=ret)


if __name__ == "__main__":
    main()
