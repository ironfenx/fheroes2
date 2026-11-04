"""Read-only local PPO direction audit for equal-swordsman approach moves."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from audit_grouped_ppo_update import action_type, recover_groups
from train_curriculum import BattleBatchMaskablePPO
from vt2_observation import ACTION_OFFSET


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def gradients(loss, parameters):
    values = torch.autograd.grad(loss, parameters, allow_unused=True, retain_graph=True)
    return torch.cat([(value if value is not None else torch.zeros_like(parameter)).flatten()
                      for value, parameter in zip(values, parameters)]).detach()


def one_state(model, observation, mask, action, advantage, batch_mean, batch_std, forward):
    """Return first-order descent directions without changing model weights."""
    parameters = [parameter for name, parameter in model.policy.named_parameters()
                  if name.startswith(("mlp_extractor.context_net.", "mlp_extractor.scorer."))]
    observation = torch.as_tensor(observation[None])
    mask = np.asarray(mask, dtype=bool)[None]
    distribution = model.policy.get_distribution(observation, action_masks=mask).distribution
    probabilities = distribution.probs[0]
    selected = int(action)
    forward = torch.as_tensor(forward, dtype=probabilities.dtype)
    forward_mass = (probabilities * forward).sum()
    selected_log_probability = torch.log(probabilities[selected])
    normalized = float((advantage - batch_mean) / (batch_std + 1e-8))
    actor_loss = -normalized * selected_log_probability
    forward_gradient = gradients(forward_mass, parameters)
    selected_gradient = gradients(selected_log_probability, parameters)
    loss_gradient = gradients(actor_loss, parameters)
    # Negative values mean an infinitesimal gradient-descent PPO actor step
    # decreases the corresponding metric at this exact state.
    return dict(
        action=selected,
        raw_advantage=float(advantage),
        normalized_advantage=normalized,
        selected_probability=float(probabilities[selected]),
        forward_probability=float(forward_mass),
        forward_direction=float(-torch.dot(forward_gradient, loss_gradient)),
        selected_direction=float(-torch.dot(selected_gradient, loss_gradient)),
    )


def summarize(rows):
    if not rows:
        return dict(samples=0)
    directions = np.asarray([row["forward_direction"] for row in rows])
    selected = np.asarray([row["selected_direction"] for row in rows])
    normalized = np.asarray([row["normalized_advantage"] for row in rows])
    return dict(
        samples=len(rows),
        forward_direction_mean=float(directions.mean()),
        forward_direction_negative_share=float((directions < 0).mean()),
        selected_direction_mean=float(selected.mean()),
        selected_direction_negative_share=float((selected < 0).mean()),
        normalized_advantage_mean=float(normalized.mean()),
        raw_advantage_mean=float(np.mean([row["raw_advantage"] for row in rows])),
    )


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
    result = dict(status="complete", engine_started=False, model_saved=False, batches=[])
    inputs = [Path(__file__), checkpoint, root / "audit_grouped_ppo_update.py",
              root / "candidate_policy.py", root / "train_curriculum.py"]
    for source, seeds in sources:
        for seed in seeds:
            directory = root / "runs" / source / f"seed{seed}"
            inputs.extend(directory / name for name in ("batch.npz", "transitions.jsonl",
                                                        "training_attacker_0_round0.json", "training_defender_0_round0.json"))
            with np.load(directory / "batch.npz") as archive:
                data = {key: archive[key].copy() for key in archive.files}
            records = [json.loads(line) for line in (directory / "transitions.jsonl").read_text(encoding="utf-8").splitlines()]
            groups, forwards, categories, observations, masks, actions = recover_groups(data, records, directory)
            selected = np.flatnonzero((groups == "equal/swordsman") & forwards.any(1) & (categories == "forward_move"))
            # PPO standardizes advantages per mini-batch.  This reports the
            # complete archived batch normalization to isolate the action/feature geometry;
            # it is intentionally not a claim about shuffled mini-batch noise.
            advantages = data["advantages"].reshape(-1)
            batch_mean, batch_std = float(advantages.mean()), float(advantages.std(ddof=1))
            model = BattleBatchMaskablePPO.load(checkpoint, device="cpu", seed=seed,
                                                learning_rate=1e-4, ent_coef=.005)
            rows = [one_state(model, observations[index], masks[index], actions[index], advantages[index],
                              batch_mean, batch_std, forwards[index]) for index in selected]
            result["batches"].append(dict(source=source, seed=seed,
                full_batch_advantage_mean=batch_mean, full_batch_advantage_std=batch_std,
                sampled_forward_moves=summarize(rows), rows=rows))
    result["inputs_sha256"] = {str(path): sha256(path) for path in inputs}
    result["inputs_unchanged"] = True
    (args.run_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# PPO 单状态前进方向审计", "", "每行只用一个已采样的前进 MOVE，权重从未更新。`forward_direction < 0` 表示该状态的 PPO actor 一阶下降方向会降低该状态全部前进 MOVE 的概率质量。", "",
             "| seed | 前进样本 | 前进方向均值 | 前进方向为负占比 | 采样动作方向为负占比 | 原始优势均值 | 归一化优势均值 |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for batch in result["batches"]:
        values = batch["sampled_forward_moves"]
        lines.append("| {seed} | {samples} | {direction:+.6f} | {negative:.1%} | {selected:.1%} | {raw:+.4f} | {normalized:+.4f} |".format(
            seed=batch["seed"], samples=values["samples"], direction=values["forward_direction_mean"],
            negative=values["forward_direction_negative_share"], selected=values["selected_direction_negative_share"],
            raw=values["raw_advantage_mean"], normalized=values["normalized_advantage_mean"]))
    (args.run_dir / "分析结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Read-only local direction audit complete: {args.run_dir}")


if __name__ == "__main__":
    main()
