"""Read-only PPO ablation of equal-swordsman transition subsets."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.logger import configure

from audit_grouped_ppo_update import (make_buffer, probabilities, recover_groups,
                                      trace_epochs)
from train_curriculum import BattleBatchMaskablePPO


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_subset(checkpoint, seed, name, selected, observations, masks, actions, forwards, flat):
    if len(selected) < 2:
        return None
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = BattleBatchMaskablePPO.load(checkpoint, device="cpu", seed=seed,
                                        learning_rate=1e-4, ent_coef=.005,
                                        max_grad_norm=.5, vf_coef=.5)
    model.set_logger(configure(None, []))
    model.logger.dump = lambda *unused_args, **unused_kwargs: None
    before = probabilities(model, observations, masks)
    buffer = make_buffer(model, flat, selected, before)
    trace = trace_epochs(model, buffer, observations, masks, forwards)
    model.rollout_buffer, model._current_progress_remaining = buffer, 1.
    model.train()
    after = probabilities(model, observations, masks)
    return dict(name=name, samples=len(selected), actions={str(key): value for key, value in Counter(actions[selected]).items()},
                raw_advantage=float(flat["advantages"][selected].mean()),
                trace=trace, optimizer_steps=model.n_epochs * int(np.ceil(len(selected) / model.batch_size)),
                forward_delta=trace[-1]["forward_move"] - trace[0]["forward_move"],
                mean_kl=float((before * (np.log(before.clip(1e-30)) - np.log(after.clip(1e-30)))).sum(1).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.run_dir}")
    root = Path(__file__).resolve().parent
    checkpoint = root / "ppo_fheroes2_baseline_v002.zip"
    sources = (("stage1_20261017_ppo_credit_source_v1", (131, 132)),
               ("stage1_20261018_contact_signal_source_v1", (141, 142)))
    args.run_dir.mkdir(parents=True)
    torch.set_num_threads(1)
    inputs = [checkpoint, Path(__file__), root / "audit_grouped_ppo_update.py",
              root / "candidate_policy.py", root / "train_curriculum.py"]
    result = dict(status="complete", engine_started=False, model_saved=False,
                  optimizer_steps=0, batches=[])
    for source, seeds in sources:
        for seed in seeds:
            directory = root / "runs" / source / f"seed{seed}"
            files = ("batch.npz", "transitions.jsonl", "training_attacker_0_round0.json",
                     "training_defender_0_round0.json")
            inputs.extend(directory / file for file in files)
            with np.load(directory / "batch.npz") as archive:
                data = {key: archive[key].copy() for key in archive.files}
            rows = [json.loads(line) for line in (directory / "transitions.jsonl").read_text(encoding="utf-8").splitlines()]
            groups, forwards, _, observations, masks, actions = recover_groups(data, rows, directory)
            equal = np.flatnonzero(groups == "equal/swordsman")
            scope = forwards[equal].any(1)
            sides = np.array([row["side"] for row in rows])[equal]
            flat = dict(observations=observations, masks=masks, actions=actions,
                        rewards=data["rewards"].reshape(-1), values=data["values"].reshape(-1),
                        returns=data["returns"].reshape(-1), advantages=data["advantages"].reshape(-1),
                        starts=data["starts"].reshape(-1))
            positions = np.arange(len(equal))
            variants = (("all", positions), ("precontact", positions[scope]),
                        ("contact", positions[~scope]),
                        ("attacker", positions[sides == "attacker"]),
                        ("defender", positions[sides == "defender"]))
            result["batches"].append(dict(source=source, seed=seed,
                subsets=[run_subset(checkpoint, seed * 10 + index, name, selected,
                                    observations[equal], masks[equal], actions[equal], forwards[equal],
                                    {key: value[equal] for key, value in flat.items()})
                         for index, (name, selected) in enumerate(variants)]))
    hashes = {str(path): sha256(path) for path in inputs}
    assert sha256(checkpoint) == hashes[str(checkpoint)]
    result["inputs_sha256"] = hashes
    result["inputs_unchanged"] = True
    (args.run_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 等量剑士 PPO 子集干扰诊断", "", "所有更新为独立内存复放，指标均在同一等量剑士接敌前状态集合上测量。", "",
             "| seed | 子集 | 样本 | 推进概率变化 |", "|---:|---|---:|---:|"]
    for batch in result["batches"]:
        for subset in batch["subsets"]:
            lines.append(f"| {batch['seed']} | {subset['name']} | {subset['samples']} | {subset['forward_delta']:+.5f} |")
    (args.run_dir / "分析结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Read-only subset audit complete: {args.run_dir}")


if __name__ == "__main__":
    main()
