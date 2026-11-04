"""Ablate the enemy_threat board channel to see whether the policy actually uses it.

The engine's archer protection works by asking "can this enemy reach that cell next turn".
`analyzeReachability` already computes exactly that and stores it in the `enemy_threat` board
channel, so the observation contains the information.  If zeroing that channel does not hurt
the policy, the network never learned to read it -- which would explain why the archer pairing
stays at 0.60 while the engine reaches 1.00.

Channels in BOARD_NAMES: blocked, friendly_occupancy, enemy_occupancy, reachable, enemy_threat,
moat, defense_condition, gate_passable  -> index 4.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from large_candidate_policy import build_large_model
from train_curriculum import engine, write_json
from vt2_observation import (encode_observation, action_masks,
                            BOARD_OFFSET, RELATION_OFFSET)

CHANNELS = ["blocked", "friendly_occupancy", "enemy_occupancy", "reachable",
            "enemy_threat", "moat", "defense_condition", "gate_passable"]
SCENES = [([4, 2, 15], [6, 3, 30]),
          ([6, 2, 31], [4, 3, 32]),
          ([48, 13, 15], [51, 14, 30]),
          ([22, 24, 40], [23, 25, 59]),
          ([41, 44, 20], [42, 45, 43])]


def zero_channel(obs, channel_index):
    """Return a copy of the observation with one board channel zeroed."""
    out = obs.clone() if isinstance(obs, torch.Tensor) else obs.copy()
    plane = 99
    start = BOARD_OFFSET + channel_index * plane
    out[..., start:start + plane] = 0.0
    return out


def play(model, scenes_path, battles, channel=None):
    wins = 0
    with engine(scenes_path, "defender", reward_version="melee_v2") as arena:
        for _ in range(battles):
            state, _ = arena.reset()
            while state and not state["battle_over"]:
                valid = state["valid_actions"]
                if not valid:
                    break
                obs = torch.as_tensor(encode_observation(state), dtype=torch.float32).unsqueeze(0)
                if channel is not None:
                    obs = zero_channel(obs, channel)
                mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
                with torch.no_grad():
                    logits = model.policy.get_distribution(obs).distribution.logits
                    logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)
                pick = int(logits.argmax())
                state, _, done, _, _ = arena.step(valid[min(pick, len(valid) - 1)])
                if done:
                    break
            wins += int(state and state.get("winner_side") == "defender")
    return wins / battles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--battles", type=int, default=40)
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
        scenes.append(dict(seed=8_800_000 + i, dummy=False,
                           attacker=[dict(monster=int(m), count=size) for m in theirs],
                           defender=[dict(monster=int(m), count=size) for m in mine],
                           group="three"))
    path = Path("ablate_scenes.json")
    write_json(path, scenes)

    base = play(model, path, args.battles, None)
    print("基准（原始观测）        %.3f" % base, flush=True)
    for idx, name in enumerate(CHANNELS):
        wr = play(model, path, args.battles, idx)
        print("置零 %-20s %.3f  变化 %+.3f" % (name, wr, wr - base), flush=True)


if __name__ == "__main__":
    main()
