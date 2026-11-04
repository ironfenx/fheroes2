"""Warm up the critic of a behaviour-cloned checkpoint without touching the policy.

Diagnosis: after BC the value head predicts +-1.5 while real discounted returns span +-14
(MAE 11.2, worse than always guessing the mean).  The policy and the critic share
`context_net`, so cross-entropy on the scorer dragged the shared representation away from
anything the critic can read.

This script freezes every parameter except `critic`, replays battles with the frozen policy,
and regresses the value head onto realised returns.  The policy is never updated, so a bad
warm-up cannot damage the 0.300 checkpoint.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from probe_critic import SCENES, discounted, rollout
from large_candidate_policy import build_large_model
from train_curriculum import write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--battles", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--keep-head", action="store_true",
                    help="train the existing narrow critic instead of widening it (stays loadable)")
    args = ap.parse_args()

    torch.set_num_threads(8)
    import os
    os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                      FHEROES2_RL_HERO_EXTRA_SPELLS="1")

    model = build_large_model(args.checkpoint, 1e-5)

    scenes = []
    for i in range(args.battles):
        mine, theirs = SCENES[i % len(SCENES)]
        size = 8 + (i % 7)
        scenes.append(dict(seed=8_600_000 + i, dummy=False,
                           attacker=[dict(monster=int(m), count=size) for m in theirs],
                           defender=[dict(monster=int(m), count=size) for m in mine],
                           group="three"))
    path = Path("critic_warmup_scenes.json")
    write_json(path, scenes)

    print("收集回报中（%d 局）..." % args.battles, flush=True)
    obs, _, ret = rollout(model, path, "defender", args.battles, 0)
    print("样本 %d 条，回报 std %.2f" % (len(obs), ret.std()), flush=True)
    if len(obs) < 100:
        raise SystemExit("too few decisions")

    # Freeze everything, then re-enable only the critic.  The shared context stays exactly as
    # BC left it, so the policy's action scores are untouched by construction.
    for p in model.policy.parameters():
        p.requires_grad_(False)
    critic = model.policy.mlp_extractor.critic
    for p in critic.parameters():
        p.requires_grad_(True)

    # The pretrained head is a narrow 256->64->1 stack whose output range already saturated at
    # +-1.5.  Replace it with a wider head trained from scratch: copying the old weights is not
    # shape-compatible (64 vs 256 hidden) and the old head has nothing useful to transfer.
    if args.keep_head:
        # Keep the original depth so the checkpoint stays loadable by build_large_model,
        # which rebuilds the default narrow critic before copying weights.
        wide = critic
    else:
        wide = torch.nn.Sequential(
            torch.nn.Linear(1024, 256), torch.nn.ReLU(),
            torch.nn.Linear(256, 128), torch.nn.ReLU(),
            torch.nn.Linear(128, 64),   # SB3 applies value_net Linear(64,1) afterwards
        )
        model.policy.mlp_extractor.critic = wide
    for p_ in wide.parameters():
        p_.requires_grad_(True)
    opt = torch.optim.Adam(wide.parameters(), lr=args.lr)

    X = torch.as_tensor(obs, dtype=torch.float32)
    Y = torch.as_tensor(ret, dtype=torch.float32)
    n = len(X)
    history = []
    for epoch in range(args.epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            # policy 前向返回 (actions, values, logp)，values 正是 critic 的输出
            _, v, _ = model.policy(X[idx])
            loss = F.mse_loss(v.squeeze(-1), Y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wide.parameters(), 1.0)
            opt.step()
            total += float(loss) * len(idx)
        mse = total / n
        with torch.no_grad():
            _, v_all, _ = model.policy(X)
        v = v_all.squeeze(-1).numpy()
        ratio = float(v.std() / max(1e-6, ret.std()))
        mae = float(np.abs(v - ret).mean())
        history.append(dict(epoch=epoch + 1, mse=mse, std=float(v.std()),
                            std_ratio=ratio, mae=mae))
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print("epoch %2d  mse %.3f  std %.2f  ratio %.3f  mae %.2f"
                  % (epoch + 1, mse, v.std(), ratio, mae), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.out))
    args.out.with_suffix(".json").write_text(
        json.dumps(dict(source=str(args.checkpoint), battles=args.battles,
                        samples=int(n), history=history), indent=2), encoding="utf-8")
    last = history[-1]
    print("保存 %s  ratio %.3f  mae %.2f" % (args.out, last["std_ratio"], last["mae"]), flush=True)


if __name__ == "__main__":
    main()
