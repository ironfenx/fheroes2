"""Test whether the threat signal is merely too weak, or genuinely too coarse.

Zeroing `enemy_threat` costs the policy 0.25 win rate, so it clearly reads the channel.  The
open question is why it still trails the engine on the archer pairing.  Two hypotheses:

  H1 (too weak)  -- the 0/1 signal is drowned out by the other 98 board values.  Scaling it up
                    at inference time should help.
  H2 (too coarse) -- a boolean cannot express "three stacks can reach this cell, and the bone
                    dragon hits for 400".  Scaling will do nothing; the channel needs a
                    magnitude, which requires a C++ change.

Scaling the input is not the training distribution, so a collapse is itself informative: it
means the encoder is reading the raw value rather than learning a scale-invariant feature.
"""
import argparse
import os
from pathlib import Path

import torch

from large_candidate_policy import build_large_model
from train_curriculum import engine, write_json
from vt2_observation import encode_observation, action_masks, BOARD_OFFSET

THREAT_CHANNEL = 4        # BOARD_NAMES: blocked, friendly_occupancy, enemy_occupancy, reachable, enemy_threat
PLANE = 99
SCENES = [([4, 2, 15], [6, 3, 30]),
          ([6, 2, 31], [4, 3, 32]),
          ([48, 13, 15], [51, 14, 30]),
          ([22, 24, 40], [23, 25, 59]),
          ([41, 44, 20], [42, 45, 43])]


def scale_channel(obs, scale):
    if scale == 1.0:
        return obs
    out = obs.clone()
    start = BOARD_OFFSET + THREAT_CHANNEL * PLANE
    out[..., start:start + PLANE] *= scale
    return out


def play(model, scenes_path, battles, scale):
    wins = 0
    steps_total = 0
    with engine(scenes_path, "defender", reward_version="melee_v2") as arena:
        for _ in range(battles):
            state, _ = arena.reset()
            while state and not state["battle_over"]:
                valid = state["valid_actions"]
                if not valid:
                    break
                obs = torch.as_tensor(encode_observation(state), dtype=torch.float32).unsqueeze(0)
                obs = scale_channel(obs, scale)
                mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
                with torch.no_grad():
                    logits = model.policy.get_distribution(obs).distribution.logits
                    logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)
                pick = int(logits.argmax())
                state, _, done, _, _ = arena.step(valid[min(pick, len(valid) - 1)])
                steps_total += 1
                if done:
                    break
            wins += int(state and state.get("winner_side") == "defender")
    return wins / battles, steps_total / battles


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
        scenes.append(dict(seed=8_900_000 + i, dummy=False,
                           attacker=[dict(monster=int(m), count=size) for m in theirs],
                           defender=[dict(monster=int(m), count=size) for m in mine],
                           group="three"))
    path = Path("threat_scale_scenes.json")
    write_json(path, scenes)

    for scale in (1.0, 2.0, 4.0, 8.0):
        wr, steps = play(model, path, args.battles, scale)
        print("enemy_threat ×%-4.0f  胜率 %.3f  平均步数 %.1f" % (scale, wr, steps), flush=True)


if __name__ == "__main__":
    main()
