"""Behaviour cloning: teach the 7.6M policy to pick the engine's action.

The policy already scores every candidate action, so imitation is a single cross-entropy
over the masked logits.  Run this against a checkpoint from PPO so the network keeps
whatever it learned about the game, then measure how often it now agrees with the expert.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mixed_expert_net import build_model

ROOT = Path(__file__).resolve().parent


def load_expert(path):
    d = np.load(path)
    # Materialise everything: fancy indexing a memmap-backed npz re-reads the file on every
    # batch, which dominated the run (58 min without finishing one epoch on 500k rows).
    return {k: np.array(d[k]) for k in d.files}


def split(data, holdout=0.02, seed=7):
    """Return index arrays, not copies.

    Fancy-indexing a 14 GB observation array made a second full copy and pushed the process
    into swap (24 GB RSS, CPU idle).  Handing back indices keeps one backing array.
    """
    n = len(data["action"])
    order = np.random.default_rng(seed).permutation(n)
    cut = int(n * (1 - holdout))
    return order[:cut], order[cut:]


def batches(n, size, device, seed=0):
    order = np.random.default_rng(seed).permutation(n)
    for i in range(0, n, size):
        yield order[i:i + size]


def accuracy(model, data, index, device):
    """Accuracy over the rows selected by *index* (an index array into *data*)."""
    correct = total = 0
    with torch.no_grad():
        for idx in batches(len(index), 512, device, seed=99):
            rows = index[idx]
            obs = torch.as_tensor(data["obs"][rows], dtype=torch.float32, device=device)
            mask = torch.as_tensor(data["mask"][rows], dtype=torch.bool, device=device)
            act = torch.as_tensor(data["action"][rows], dtype=torch.long, device=device)
            logits = model.policy.get_distribution(obs).distribution.logits
            logits = logits.masked_fill(~mask, -1e9)
            correct += int((logits.argmax(dim=1) == act).sum())
            total += len(idx)
    return correct / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=None,
                    help="checkpoint to start from; omit to train from scratch")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    torch.set_num_threads(8)
    device = torch.device("cpu")

    data = load_expert(args.data)
    train, val = split(data)
    print("训练 %d 条, 验证 %d 条" % (len(train), len(val)), flush=True)

    if args.base is not None:
        model, _, _ = build_model(args.base, args.lr, seed_head_b_from_a=False,
                                  architecture="large_candidate_v1")
    else:
        model, _, _ = build_model(args.base or ROOT / "ppo_fheroes2_baseline_v018.zip",
                                  args.lr, seed_head_b_from_a=False,
                                  architecture="large_candidate_v1")

    opt = torch.optim.Adam(model.policy.parameters(), lr=args.lr, eps=1e-5)
    before = accuracy(model, data, val, device)
    print("训练前验证准确率 %.4f" % before, flush=True)

    history = []
    for epoch in range(args.epochs):
        model.policy.set_training_mode(True)
        total_loss = 0.0
        seen = 0
        for idx in batches(len(train), args.batch, device, seed=epoch):
            obs = torch.as_tensor(data["obs"][train[idx]], dtype=torch.float32, device=device)
            mask = torch.as_tensor(data["mask"][train[idx]], dtype=torch.bool, device=device)
            act = torch.as_tensor(data["action"][train[idx]], dtype=torch.long, device=device)
            logits = model.policy.get_distribution(obs).distribution.logits
            # Every expert action is a legal candidate, so masking keeps the target in range.
            logits = logits.masked_fill(~mask, -1e9)
            loss = F.cross_entropy(logits, act)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 0.5)
            opt.step()
            total_loss += float(loss) * len(idx)
            seen += len(idx)
        acc = accuracy(model, data, val, device)
        history.append(dict(epoch=epoch + 1, loss=total_loss / seen, val_acc=acc))
        print("epoch %d  loss %.4f  验证准确率 %.4f" % (epoch + 1, total_loss / seen, acc),
              flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.out))
    report = dict(base=str(args.base), data=str(args.data), before=before,
                  after=history[-1]["val_acc"], history=history)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("保存 %s（准确率 %.4f -> %.4f）" % (args.out, before, history[-1]["val_acc"]))


if __name__ == "__main__":
    main()
