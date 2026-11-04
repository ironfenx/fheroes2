"""Inject an explicit cost/benefit term into the policy's logits and see if it helps.

The policy matches the engine on 76% of decisions and, when it moves, picks a *safer* cell on
average (threat 1.24 vs 1.45).  Yet it survives only 7.7 steps against the engine's 12.3 while
dealing nearly the same damage (403 vs 439).  So the gap is not timidity or firepower: it is
that a "safe now" cell becomes a trap two turns later, and the network has no term that prices
that in.

The engine does price it, via `expected_damage` / `expected_retaliation` / `target_threat`,
which the bridge already exports.  This script turns them into a per-action payoff and adds
`alpha * payoff` to the logits at inference time -- no retraining, so it isolates the question:
does explicit cost/benefit information help at all?

Payoff is standardised per state so alpha is comparable across decisions.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from large_candidate_policy import build_large_model
from train_curriculum import engine, write_json
from vt2_observation import encode_observation, action_masks

PAIR = ([4, 2, 15], [6, 3, 30])


def build_payoff(state, relations):
    """Per-action payoff from the engine's own damage model (higher is better)."""
    by_uid = {r["uid"]: r for r in relations if r.get("relation_present")}
    threat = {c["index"]: c.get("enemy_threat_count", 0) for c in state.get("board_cells", [])}
    out = []
    for a in state["valid_actions"]:
        t = a.get("type")
        if t == "ATTACK":
            r = by_uid.get(a.get("target_uid"))
            if not r:
                out.append(0.0)
                continue
            dmg = r.get("expected_damage", 0)
            ret = r.get("expected_retaliation", 0)
            # 攻击的净收益：造成的伤害减去 1.25 倍还击（与 melee_v2 的权重一致）
            out.append(float(dmg) - 1.25 * float(ret))
        elif t == "MOVE":
            cell = a.get("target_cell")
            cells = threat.get(cell, 0) if cell is not None else 0
            # 移动的收益用「目标格威胁数」做代理：站到受威胁格是负收益
            out.append(-40.0 * float(cells))
        elif t == "SPELLCAST":
            # 法术暂时不参与，避免用错字段引入噪声
            out.append(0.0)
        else:
            out.append(0.0)
    return np.asarray(out, dtype=np.float32)


def play(model, scenes_path, battles, alpha):
    wins = 0
    steps = 0
    with engine(scenes_path, "defender", reward_version="melee_v2") as arena:
        for _ in range(battles):
            state, _ = arena.reset()
            while state and not state["battle_over"]:
                valid = state["valid_actions"]
                if not valid:
                    break
                obs = torch.as_tensor(encode_observation(state), dtype=torch.float32).unsqueeze(0)
                mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
                with torch.no_grad():
                    logits = model.policy.get_distribution(obs).distribution.logits
                    logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)
                if alpha:
                    payoff = build_payoff(state, state.get("unit_relations", []))
                    if payoff.size == len(valid) and payoff.std() > 1e-6:
                        # 按局面标准化，让 alpha 在不同局势间可比
                        payoff = (payoff - payoff.mean()) / (payoff.std() + 1e-6)
                        scores = logits[0, :len(valid)] + alpha * torch.as_tensor(payoff)
                        pick = int(scores.argmax())
                    else:
                        pick = int(logits.argmax())
                else:
                    pick = int(logits.argmax())
                state, _, done, _, _ = arena.step(valid[min(pick, len(valid) - 1)])
                steps += 1
                if done:
                    break
            wins += int(state and state.get("winner_side") == "defender")
    return wins / battles, steps / battles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--battles", type=int, default=60)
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
        mine, theirs = PAIR
        size = 9 + (i % 6)
        scenes.append(dict(seed=8_970_000 + i, dummy=False,
                           attacker=[dict(monster=int(m), count=size) for m in theirs],
                           defender=[dict(monster=int(m), count=size) for m in mine],
                           group="three"))
    path = Path("payoff_scenes.json")
    write_json(path, scenes)

    for alpha in (0.0, 15.0):
        wr, st = play(model, path, args.battles, alpha)
        print("alpha %-4.1f  胜率 %.3f  平均步数 %.1f" % (alpha, wr, st), flush=True)


if __name__ == "__main__":
    main()
