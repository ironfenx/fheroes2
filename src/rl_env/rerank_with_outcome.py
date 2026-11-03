"""Use the counterfactual outcome predictor to re-rank the policy's top-K actions.

The predictor reaches Spearman +0.357 within a board -- it knows which actions are better --
but only 0.18 top-1 accuracy, so it must not choose the action by itself.  Instead it acts as a
tie-breaker: the policy proposes K candidates, the predictor scores their expected HP swing, and
the combined score picks among them.

This mirrors what the engine does (enumerate candidates, price each, take the best), except the
pricing comes from a learned model rather than a closed-form damage call.

beta controls how much the predictor overrides the policy.  If the predictor is right but
calibrated differently, a moderate beta should exceed both the policy alone (0.510) and the
hand-built payoff injection (+0.03).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

from large_candidate_policy import build_large_model
from train_curriculum import engine, write_json
from train_outcome_cf import OutcomeNet
from vt2_observation import encode_observation, action_masks, GLOBAL_OFFSET, GLOBAL_NAMES

HP_OWN = GLOBAL_OFFSET + GLOBAL_NAMES.index("friendly_hp")
HP_ENEMY = GLOBAL_OFFSET + GLOBAL_NAMES.index("enemy_hp")

SCENES = [([4, 2, 15], [6, 3, 30]),
          ([6, 2, 31], [4, 3, 32]),
          ([48, 13, 15], [51, 14, 30]),
          ([22, 24, 40], [23, 25, 59]),
          ([41, 44, 20], [42, 45, 43])]


def rerank(model, predictor, obs_np, valid, alpha, topk):
    """Blend policy logits with the predictor's expected enemy damage."""
    obs = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits = model.policy.get_distribution(obs).distribution.logits[0, :len(valid)]
    k = min(topk, len(valid))
    idx = torch.topk(logits, k).indices.tolist()

    onehot = np.zeros((k, 256), dtype=np.float32)
    for j, i in enumerate(idx):
        onehot[j, min(i, 255)] = 1.0
    X = np.concatenate([np.repeat(obs_np[None, :], k, axis=0), onehot], axis=1)
    with torch.no_grad():
        pred = predictor(torch.as_tensor(X)).numpy()
    # 收益 = 敌方掉血 - 1.25 × 我方掉血（与 melee_v2 的权重一致）
    gain = pred[:, 1] - 1.25 * pred[:, 0]
    spread = float(gain.std()) + 1e-9
    base = np.array([float(logits[i]) for i in idx])
    blended = base + alpha * (gain - gain.mean()) / spread * base.std()
    return idx[int(np.argmax(blended))]


def play(model, predictor, scenes_path, battles, alpha, topk):
    wins = steps = 0
    with engine(scenes_path, "defender", reward_version="melee_v2") as arena:
        for _ in range(battles):
            state, _ = arena.reset()
            while state and not state["battle_over"]:
                valid = state["valid_actions"]
                if not valid:
                    break
                obs_np = encode_observation(state)
                if alpha > 0 and len(valid) > 1:
                    pick = rerank(model, predictor, obs_np, valid, alpha, topk)
                else:
                    o = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
                    m = torch.as_tensor(action_masks(state), dtype=torch.bool)
                    with torch.no_grad():
                        lg = model.policy.get_distribution(o).distribution.logits
                        lg = lg.masked_fill(~m.unsqueeze(0), -1e9)
                    pick = int(lg.argmax())
                state, _, done, _, _ = arena.step(valid[min(pick, len(valid) - 1)])
                steps += 1
                if done:
                    break
            wins += int(state and state.get("winner_side") == "defender")
    return wins / battles, steps / battles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--predictor", type=Path, required=True)
    ap.add_argument("--battles", type=int, default=80)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()
    torch.set_num_threads(8)
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                      FHEROES2_RL_HERO_EXTRA_SPELLS="1")

    from stable_baselines3.common.save_util import load_from_zip_file
    _, params, _ = load_from_zip_file(args.checkpoint, device="cpu")
    has_attn = any("action_attn" in k for k in params["policy"])
    model = build_large_model(args.checkpoint, 1e-5, action_attention=has_attn)
    predictor = OutcomeNet(9768 + 256)
    predictor.load_state_dict(torch.load(args.predictor))
    predictor.eval()

    scenes = []
    for i in range(args.battles):
        mine, theirs = SCENES[i % len(SCENES)]
        size = 9 + (i % 6)
        scenes.append(dict(seed=9_200_000 + i, dummy=False,
                           attacker=[dict(monster=int(m), count=size) for m in theirs],
                           defender=[dict(monster=int(m), count=size) for m in mine],
                           group="three"))
    path = Path("rerank_scenes.json")
    write_json(path, scenes)

    for alpha in (0.0, 0.3, 0.6, 1.0, 1.5):
        wr, st = play(model, predictor, path, args.battles, alpha, args.topk)
        print("alpha %-4.1f  胜率 %.3f  平均步数 %.1f" % (alpha, wr, st), flush=True)


if __name__ == "__main__":
    main()
