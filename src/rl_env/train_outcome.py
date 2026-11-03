"""Train a standalone outcome predictor: given state + chosen action, how much HP moves.

Why this exists: the engine prices every candidate move by actually calling the damage formula
(`retaliationEstimate`, `CalculateDamageUnit`).  Our policy cannot -- it maps a state straight
to scores, so a move that is safe now but doomed in two turns looks identical to a genuinely
safe one.  Evidence: the policy picks *safer* cells than the engine (threat 1.24 vs 1.45) yet
survives 7.7 steps against 12.3, with almost identical damage output.

Rather than bolt a custom loss onto SB3's PPO (fragile), this trains a separate small network
that predicts (own HP delta, enemy HP delta) for a (state, action) pair.  If it predicts well,
step 2 can use it to score top-K candidates at inference time -- which is exactly the engine's
"enumerate then evaluate" loop, just learned instead of hard-coded.

Baseline for the error is "always predict zero change", so a useful model must beat that.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vt2_observation import GLOBAL_OFFSET, GLOBAL_NAMES

HP_OWN = GLOBAL_OFFSET + GLOBAL_NAMES.index("friendly_hp")
HP_ENEMY = GLOBAL_OFFSET + GLOBAL_NAMES.index("enemy_hp")


def build_pairs(path):
    """(state_t, action_t) -> HP change, as an explicit function of the chosen action.

    The action matters: the same board with ATTACK versus SKIP produces completely different
    outcomes.  Without it the network can only learn the average drift and is useless for
    ranking candidates at inference time.  The action is appended as a one-hot so the model can
    condition on it.
    """
    d = np.load(path)
    obs, ep, st, act = d["obs"], d["episode"], d["step"], d["action"]
    same = (ep[:-1] == ep[1:]) & (st[1:] == st[:-1] + 1)
    idx = np.flatnonzero(same)
    onehot = np.zeros((len(idx), 256), dtype=np.float32)
    onehot[np.arange(len(idx)), np.clip(act[idx], 0, 255)] = 1.0
    X = np.concatenate([obs[idx], onehot], axis=1)
    y = np.stack([obs[idx + 1, HP_OWN] - obs[idx, HP_OWN],
                  obs[idx + 1, HP_ENEMY] - obs[idx, HP_ENEMY]], axis=1).astype(np.float32)
    return X, y


class OutcomeNet(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, 512), torch.nn.ReLU(),
            torch.nn.Linear(512, 256), torch.nn.ReLU(),
            torch.nn.Linear(256, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    torch.set_num_threads(8)

    print("构建配对...", flush=True)
    X, y = build_pairs(args.data)
    n = len(X)
    print("配对 %d 条" % n, flush=True)
    print("标签统计: 我方Δhp 均值 %.5f std %.5f | 敌方Δhp 均值 %.5f std %.5f"
          % (y[:, 0].mean(), y[:, 0].std(), y[:, 1].mean(), y[:, 1].std()), flush=True)

    # 基线：永远预测 0
    base_mae = float(np.abs(y).mean())
    print("基线 MAE（预测 0） %.5f" % base_mae, flush=True)

    order = np.random.default_rng(7).permutation(n)
    cut = int(n * 0.9)
    tr, va = order[:cut], order[cut:]
    Xtr = torch.as_tensor(X[tr]); ytr = torch.as_tensor(y[tr])
    Xva = torch.as_tensor(X[va]); yva = torch.as_tensor(y[va])

    model = OutcomeNet(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = 1e9
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        total = 0.0
        for i in range(0, len(Xtr), args.batch):
            b = perm[i:i + args.batch]
            pred = model(Xtr[b])
            loss = F.mse_loss(pred, ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss) * len(b)
        model.eval()
        with torch.no_grad():
            pred = model(Xva)
        mae = float((pred - yva).abs().mean())
        if mae < best:
            best = mae
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.out)
        if (epoch + 1) % 5 == 0:
            print("epoch %2d  train_mse %.6f  验证 MAE %.5f  (基线 %.5f, 降低 %.1f%%)"
                  % (epoch + 1, total / len(Xtr), mae, base_mae, 100 * (1 - mae / base_mae)),
                  flush=True)

    args.out.with_suffix(".json").write_text(json.dumps(dict(
        pairs=n, baseline_mae=base_mae, best_mae=best,
        improvement=1 - best / base_mae,
        label_std=[float(y[:, 0].std()), float(y[:, 1].std())]), indent=2), encoding="utf-8")
    print("保存 %s  最佳 MAE %.5f（比基线好 %.1f%%）"
          % (args.out, best, 100 * (1 - best / base_mae)), flush=True)


if __name__ == "__main__":
    main()
