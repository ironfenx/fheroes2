"""Train and evaluate an action-conditional outcome predictor on counterfactual data.

The previous predictor (train_outcome.py) reached MAE 0.013 -- better than the "predict zero"
baseline -- yet was useless, because per-action spread was 0.0004 against a label std of 0.08.
It had learned the average drift, not the action's effect.

This version fixes both sides of that problem:
  data  -- counterfactual samples where the same board was probed with several actions
  metric -- not MAE but *ranking*: can the model tell which of several actions on the same
            board is best?  MAE rewards predicting the mean; ranking is what inference needs.

Reported metrics:
  spearman  -- mean per-board Spearman correlation between predicted and actual enemy damage
  top1      -- fraction of boards where the predicted-best action really was best
  spread    -- predicted std within a board, relative to actual std within a board
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class OutcomeNet(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, 768), torch.nn.ReLU(),
            torch.nn.Linear(768, 384), torch.nn.ReLU(),
            torch.nn.Linear(384, 96), torch.nn.ReLU(),
            torch.nn.Linear(96, 2),
        )

    def forward(self, x):
        return self.net(x)


def rankdata(x):
    """Average ranks, enough for Spearman without pulling in scipy."""
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x))
    # 处理并列：同一值取平均秩
    vals, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    if len(vals) < len(x):
        sums = np.zeros(len(vals))
        np.add.at(sums, inv, ranks)
        ranks = (sums / counts)[inv]
    return ranks


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra -= ra.mean(); rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def group_indices(obs):
    """Group sample indices by identical board (first 300 bytes are a cheap stable key)."""
    buckets = {}
    for i in range(len(obs)):
        buckets.setdefault(obs[i].tobytes()[:300], []).append(i)
    return [v for v in buckets.values() if len(v) >= 3]


def evaluate(model, X, y, groups):
    model.eval()
    with torch.no_grad():
        pred = model(X).numpy()
    rho, top1, spread_ratio = [], [], []
    for g in groups:
        p, t = pred[g, 1], y[g, 1]     # 用敌方掉血作为「收益」
        if t.std() < 1e-6:
            continue
        rho.append(spearman(p, t))
        if abs(p.std()) > 1e-9:
            top1.append(int(np.argmax(p) == np.argmax(t)))
        spread_ratio.append(p.std() / t.std())
    return dict(spearman=float(np.mean(rho)) if rho else 0.0,
                top1=float(np.mean(top1)) if top1 else 0.0,
                spread_ratio=float(np.mean(spread_ratio)) if spread_ratio else 0.0,
                groups=len(rho))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    torch.set_num_threads(8)

    d = np.load(args.data)
    obs, act = d["obs"], d["action"]
    y = np.stack([d["delta_own"], d["delta_enemy"]], axis=1).astype(np.float32)
    n = len(obs)
    print("样本 %d  局面 %d" % (n, len(group_indices(obs))), flush=True)

    onehot = np.zeros((n, 256), dtype=np.float32)
    onehot[np.arange(n), np.clip(act, 0, 255)] = 1.0
    X = np.concatenate([obs, onehot], axis=1)

    # 按局面切分，避免同一局面同时出现在训练和验证里（否则排序指标会被高估）
    groups = group_indices(obs)
    rng = np.random.default_rng(11)
    rng.shuffle(groups)
    cut = int(len(groups) * 0.85)
    tr_idx = np.concatenate(groups[:cut])
    va_idx = np.concatenate(groups[cut:])
    print("训练 %d 条 / 验证 %d 条（按局面切分）" % (len(tr_idx), len(va_idx)), flush=True)

    Xtr = torch.as_tensor(X[tr_idx]); ytr = torch.as_tensor(y[tr_idx])
    Xva = torch.as_tensor(X[va_idx]); yva_np = y[va_idx]
    # 把全局索引映射到验证集内的局部下标，避免 O(n^2) 的重复查找
    pos = {int(gi): j for j, gi in enumerate(va_idx.tolist())}
    va_groups = [[pos[int(gi)] for gi in g if int(gi) in pos] for g in groups[cut:]]
    va_groups = [g for g in va_groups if len(g) >= 3]

    model = OutcomeNet(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    base_mae = float(np.abs(yva_np).mean())
    print("基线 MAE（预测 0） %.5f" % base_mae, flush=True)

    best = -2.0
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        total = 0.0
        for i in range(0, len(Xtr), args.batch):
            b = perm[i:i + args.batch]
            loss = F.mse_loss(model(Xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss) * len(b)
        met = evaluate(model, Xva, yva_np, va_groups)
        if met["spearman"] > best and met["groups"] > 0:
            best = met["spearman"]
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.out)
        if (epoch + 1) % 5 == 0:
            print("epoch %2d  mse %.6f  spearman %+.3f  top1 %.2f  spread %.2f"
                  % (epoch + 1, total / len(Xtr), met["spearman"], met["top1"], met["spread_ratio"]),
                  flush=True)

    args.out.with_suffix(".json").write_text(json.dumps(
        dict(samples=int(n), groups=len(groups), best_spearman=best,
             baseline_mae=base_mae, final=met), indent=2), encoding="utf-8")
    print("\n保存 %s  最佳 spearman %+.3f" % (args.out, best), flush=True)
    print("判据：spearman > 0.3 才有实用价值；top1 > 0.4 才算能选对", flush=True)


if __name__ == "__main__":
    main()
