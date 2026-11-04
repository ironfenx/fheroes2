"""Compare the policy's choice against the engine's, decision by decision.

Replaying each side separately diverges after the first disagreement, so instead we let the
engine play and ask the model what it would have done on the exact same state.  The engine also
reports `ai_action_reason`, which tells us *why* it picked something -- that is the piece our
reward signal never sees and the most likely source of the 0.60 vs 1.00 gap on the archer
pairing.

Focus pairing: 长枪+弓手+狼 vs 剑士+弓手2+狼骑 (SHAPES[0]), the only one where we trail.
"""
import argparse
import collections
import json
import os
from pathlib import Path

import numpy as np
import torch

from large_candidate_policy import build_large_model
from train_curriculum import engine, write_json
from vt2_observation import encode_observation, action_masks

PAIR = ([4, 2, 15], [6, 3, 30])   # 长枪+弓手+狼  vs  剑士+弓手2+狼骑


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--battles", type=int, default=40)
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
        mine, theirs = PAIR
        size = 9 + (i % 6)
        scenes.append(dict(seed=8_950_000 + i, dummy=False,
                           attacker=[dict(monster=int(m), count=size) for m in theirs],
                           defender=[dict(monster=int(m), count=size) for m in mine],
                           group="three"))
    scene_file = Path("decision_cmp_scenes.json")
    write_json(scene_file, scenes)

    rows = []
    agree = total = 0
    reasons = collections.Counter()
    reason_mismatch = collections.Counter()
    type_agree = 0
    dist_when_wrong = []

    with engine(scene_file, "rule", diagnostics=True) as arena:
        for ep in range(args.battles):
            state, _ = arena.reset()
            step = 0
            while state and not state["battle_over"]:
                idx = state["ai_action_index"]
                if idx >= 0:
                    obs = torch.as_tensor(encode_observation(state), dtype=torch.float32).unsqueeze(0)
                    mask = torch.as_tensor(action_masks(state), dtype=torch.bool)
                    with torch.no_grad():
                        logits = model.policy.get_distribution(obs).distribution.logits
                        logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)
                    mine = int(logits.argmax())
                    reason = state.get("ai_action_reason", "?")
                    reasons[reason] += 1
                    total += 1
                    if mine == idx:
                        agree += 1
                    else:
                        reason_mismatch[reason] += 1
                        a_engine = state["valid_actions"][idx]
                        a_mine = state["valid_actions"][min(mine, len(state["valid_actions"]) - 1)]
                        if a_engine.get("type") == a_mine.get("type"):
                            type_agree += 1
                        # 用棋盘自带的威胁数比较两个选择：模型是不是挑了更危险的格子
                        threat = {c["index"]: c.get("enemy_threat_count", 0)
                                  for c in state.get("board_cells", [])}
                        ec, mc = a_engine.get("target_cell"), a_mine.get("target_cell")
                        rows.append(dict(
                            ep=ep, step=step, reason=reason,
                            engine_type=a_engine.get("type"), mine_type=a_mine.get("type"),
                            engine_cell=ec, mine_cell=mc,
                            engine_threat=threat.get(ec) if ec is not None else None,
                            mine_threat=threat.get(mc) if mc is not None else None,
                            engine_target=a_engine.get("target_uid"),
                            mine_target=a_mine.get("target_uid"),
                            turn=state.get("turn_number"),
                        ))
                state, _, done, _, _ = arena.step()
                step += 1
                if done:
                    break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(
        battles=args.battles, decisions=total, agreement=agree / max(1, total),
        type_agreement_when_wrong=type_agree / max(1, total - agree),
        reasons=dict(reasons), reasons_when_wrong=dict(reason_mismatch),
        examples=rows), indent=2, ensure_ascii=False), encoding="utf-8")

    print("决策数 %d  完全一致 %.3f" % (total, agree / max(1, total)))
    print("分歧中\"动作类型仍相同\"占比 %.3f" % (type_agree / max(1, total - agree)))
    print("\n引擎理由分布（全部）:")
    for r, c in reasons.most_common(12):
        miss = reason_mismatch.get(r, 0)
        print("  %-38s %4d 次   分歧 %3d (%.0f%%)" % (r, c, miss, 100 * miss / c))


if __name__ == "__main__":
    main()
