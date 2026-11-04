"""Read-only PPO replay: update one archived scenario group at a time."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.logger import configure

from audit_ppo_drift import movement_progress
from audit_ppo_update import probabilities
from train_curriculum import BattleBatchMaskablePPO
from vt2_observation import ACTION_OFFSET, GLOBAL_OFFSET


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def action_type(feature):
    return "MOVE" if feature[2] else "ATTACK" if feature[3] else "SKIP"


def mean(values):
    return float(np.mean(values)) if len(values) else None


def category(chosen, types, progress):
    if types[chosen] != "MOVE":
        return types[chosen].lower()
    if progress is None:
        return "move_unreachable"
    return "forward_move" if progress[chosen] > 0 else "other_move"


def derivative(loss, parameters):
    partial = torch.autograd.grad(loss, parameters, allow_unused=True)
    return torch.cat([(item if item is not None else torch.zeros_like(parameter)).detach().flatten()
                      for item, parameter in zip(partial, parameters)])


def forward_gradient(model, observations, masks, forward):
    """Gradient of mean forward-MOVE mass on this group's own approach states."""
    parameters = [parameter for name, parameter in model.policy.named_parameters()
                  if name.startswith(("mlp_extractor.context_net.", "mlp_extractor.scorer."))]
    indices = np.flatnonzero(forward.any(1))
    total = torch.zeros(sum(parameter.numel() for parameter in parameters))
    mass = 0.0
    for start in range(0, len(indices), 64):
        selected = indices[start:start + 64]
        probabilities_ = model.policy.get_distribution(torch.as_tensor(observations[selected]),
                                                        action_masks=masks[selected]).distribution.probs
        selected_forward = torch.as_tensor(forward[selected], dtype=probabilities_.dtype)
        mass += float((probabilities_ * selected_forward).sum().detach()) / len(indices)
        total += derivative((probabilities_ * selected_forward).sum() / len(indices), parameters)
    return indices, mass, total, parameters


def local_directions(model, observations, masks, actions, advantages, categories, forward):
    """Split the initial group-normalized surrogate by the sampled action kind."""
    scope, _, metric_gradient, parameters = forward_gradient(model, observations, masks, forward)
    normalized = (advantages - advantages.mean()) / (advantages.std(ddof=1) + 1e-8)
    result = {}
    for label in ("forward_move", "other_move", "skip", "attack", "move_unreachable"):
        selected = np.flatnonzero(categories == label)
        if not len(selected):
            continue
        total = torch.zeros_like(metric_gradient)
        for start in range(0, len(selected), 64):
            indices = selected[start:start + 64]
            _, log_probability, _ = model.policy.evaluate_actions(torch.as_tensor(observations[indices]),
                torch.as_tensor(actions[indices]).long(), action_masks=masks[indices])
            total += derivative(-(log_probability * torch.as_tensor(normalized[indices])).sum() / len(observations), parameters)
        result[label] = dict(samples=len(selected), raw_advantage=mean(advantages[selected]),
                             normalized_advantage=mean(normalized[selected]),
                             forward_mass_direction=float(-torch.dot(metric_gradient, total)))
    return scope, result


def probability_summary(model, observations, masks, forward):
    """Probability mass on the fixed pre-contact state subset."""
    selected = np.flatnonzero(forward.any(1))
    probabilities_ = probabilities(model, observations[selected], masks[selected])
    features = observations[selected, ACTION_OFFSET:].reshape(-1, 256, 16)
    move = features[:, :, 2] > 0
    return dict(
        forward_move=float((probabilities_ * forward[selected]).sum(1).mean()),
        other_move=float((probabilities_ * (move & ~forward[selected])).sum(1).mean()),
        skip=float(probabilities_[:, 0].mean()),
        attack=float((probabilities_ * (features[:, :, 3] > 0)).sum(1).mean()),
    )


def trace_epochs(model, buffer, observations, masks, forward):
    """Record the standard PPO update after each complete epoch, in memory."""
    trace = [probability_summary(model, observations, masks, forward)]
    original_get = buffer.get

    def traced_get(batch_size=None):
        for item in original_get(batch_size):
            yield item
        trace.append(probability_summary(model, observations, masks, forward))

    buffer.get = traced_get
    return trace


def make_buffer(model, flat, selected, old_probabilities):
    """Build a one-environment buffer from a group; its optimizer update stays in RAM."""
    count = len(selected)
    buffer = MaskableRolloutBuffer(count, model.observation_space, model.action_space,
                                  device="cpu", n_envs=1, gamma=model.gamma, gae_lambda=model.gae_lambda)
    for name in ("observations", "actions", "rewards", "values", "returns", "advantages"):
        values = flat[name][selected]
        setattr(buffer, name, values[:, None, ...])
    buffer.episode_starts = flat["starts"][selected, None]
    buffer.action_masks = flat["masks"][selected, None, :]
    buffer.log_probs = np.log(old_probabilities[selected, flat["actions"][selected]].clip(1e-30))[:, None]
    buffer.full, buffer.pos = True, count
    return buffer


def recover_groups(data, rows, directory):
    """Recover the original training scene group for every time-major transition."""
    steps, envs = data["observations"].shape[:2]
    assert envs == 2
    banks = [json.loads((directory / f"training_{side}_0_round0.json").read_text(encoding="utf-8"))
             for side in ("attacker", "defender")]
    episodes = [0] * envs
    groups, forwards, categories = [], [], []
    observations = data["observations"].reshape(-1, data["observations"].shape[-1])
    masks = data["masks"].reshape(-1, 256).astype(bool)
    actions = data["actions"].reshape(-1).astype(int)
    for index, (observation, mask, chosen, row) in enumerate(zip(observations, masks, actions, rows)):
        env = row["env"]
        assert index == row["t"] * envs + env and mask[chosen]
        scene = banks[env][episodes[env] % len(banks[env])]
        units = observation[:GLOBAL_OFFSET].reshape(40, 96)
        monster_ids = np.rint(units[units[:, 1] > 0, 4] * 72).astype(int) - 1
        assert (monster_ids == scene["attacker"][0]["monster"]).all()
        features = observation[ACTION_OFFSET:].reshape(256, 16)
        count = int(mask.sum())
        assert mask[:count].all() and not mask[count:].any() and np.array_equal(features[:, 0] > 0, mask)
        types = [action_type(feature) for feature in features[:count]]
        progress = movement_progress(observation, [dict(type=kind) for kind in types])
        forward = np.zeros(256, dtype=bool)
        if not any(kind == "ATTACK" for kind in types) and progress is not None:
            forward[:count] = progress > 0
        groups.append(scene["group"])
        forwards.append(forward)
        categories.append(category(chosen, types, progress))
        episodes[env] += int(row["done"])
    assert len(rows) == len(observations)
    return np.array(groups), np.array(forwards), np.array(categories), observations, masks, actions


def markdown(result):
    lines = ["# 场景组内 PPO 更新诊断", "", "只读复放已归档的 on-policy batch。每次更新均在独立内存模型中进行，未启动引擎、采样、保存或采用模型。", "",
             "| 批次 | 场景组 | 样本 | 推进概率变化 | 推进样本局部方向 | 其他 MOVE 局部方向 |", "|---|---|---:|---:|---:|---:|"]
    for batch in result["batches"]:
        for group in batch["groups"]:
            directions = group["initial_directions"]
            lines.append("| {seed} | {name} | {samples} | {delta:+.5f} | {forward} | {other} |".format(
                seed=batch["seed"], name=group["group"], samples=group["samples"],
                delta=group["forward_after"] - group["forward_before"],
                forward="{:+.5f}".format(directions["forward_move"]["forward_mass_direction"])
                if "forward_move" in directions else "无样本",
                other="{:+.5f}".format(directions["other_move"]["forward_mass_direction"])
                if "other_move" in directions else "无样本"))
    lines += ["", "局部方向是冻结网络、该场景组内部标准化优势下的欧氏一阶近似；实际变化是完整项目 PPO `train()` 的一次内存复放。两者都不等于动作的因果价值或真实胜率。"]
    lines += ["", "## 逐 epoch 推进概率", "", "下表只列等量剑士。每个数值是接敌前状态中全部向前 MOVE 的概率质量；第 0 列是更新前。"]
    for batch in result["batches"]:
        for group in batch["groups"]:
            if group["group"] == "equal/swordsman":
                values = " | ".join(f"{row['forward_move']:.5f}" for row in group["epoch_trace"])
                lines.append(f"- seed {batch['seed']}：{values}")
    return "\n".join(lines) + "\n"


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
    inputs = [checkpoint, Path(__file__), root / "audit_ppo_drift.py", root / "audit_ppo_update.py",
              root / "candidate_policy.py", root / "train_curriculum.py", root / "vt2_observation.py"]
    for name, seeds in sources:
        directory = root / "runs" / name
        inputs.append(directory / "manifest.json")
        for seed in seeds:
            inputs.extend(directory / f"seed{seed}" / filename for filename in
                          ("batch.npz", "transitions.jsonl", "training_attacker_0_round0.json", "training_defender_0_round0.json"))
    hashes = {str(path): sha256(path) for path in inputs}
    result = dict(status="complete", engine_started=False, model_saved=False, optimizer_steps=0,
                  inputs_sha256=hashes, batches=[],
                  limitation="Separate scenario-group in-memory updates on archived data. Grouping changes advantage normalization and minibatch composition; this is a mechanism diagnostic, not a live curriculum result.")
    for source, seeds in sources:
        for seed in seeds:
            directory = root / "runs" / source / f"seed{seed}"
            with np.load(directory / "batch.npz") as archive:
                data = {name: archive[name].copy() for name in archive.files}
            rows = [json.loads(line) for line in (directory / "transitions.jsonl").read_text(encoding="utf-8").splitlines()]
            groups, forwards, categories, observations, masks, actions = recover_groups(data, rows, directory)
            flat = dict(observations=observations, masks=masks, actions=actions,
                        rewards=data["rewards"].reshape(-1), values=data["values"].reshape(-1),
                        returns=data["returns"].reshape(-1), advantages=data["advantages"].reshape(-1),
                        starts=data["starts"].reshape(-1))
            output_groups = []
            for group_index, group_name in enumerate(sorted(set(groups))):
                selected = np.flatnonzero(groups == group_name)
                scope = selected[forwards[selected].any(1)]
                if len(scope) < 2:
                    continue
                # Reloading makes every group start from identical source weights and Adam state.
                torch.manual_seed(seed * 100 + group_index)
                np.random.seed(seed * 100 + group_index)
                model = BattleBatchMaskablePPO.load(checkpoint, device="cpu", seed=seed,
                    learning_rate=1e-4, ent_coef=.005, max_grad_norm=.5, vf_coef=.5)
                model.set_logger(configure(None, []))
                model.logger.dump = lambda *unused_args, **unused_kwargs: None
                before = probabilities(model, observations, masks)
                _, directions = local_directions(model, observations[selected], masks[selected], actions[selected],
                                                  flat["advantages"][selected], categories[selected], forwards[selected])
                buffer = make_buffer(model, flat, selected, before)
                epoch_trace = trace_epochs(model, buffer, observations, masks, forwards)
                model.rollout_buffer, model._current_progress_remaining = buffer, 1.
                model.train()
                after = probabilities(model, observations, masks)
                p, q, forward = before[scope], after[scope], forwards[scope]
                output_groups.append(dict(group=group_name, samples=len(selected), forward_scope_samples=len(scope),
                    categories=dict(Counter(categories[selected])), initial_directions=directions,
                    forward_before=float((p * forward).sum(1).mean()), forward_after=float((q * forward).sum(1).mean()),
                    skip_before=float(p[:, 0].mean()), skip_after=float(q[:, 0].mean()),
                    epoch_trace=epoch_trace,
                    mean_kl=float((p * (np.log(p.clip(1e-30)) - np.log(q.clip(1e-30)))).sum(1).mean()),
                    argmax_changed=int((p.argmax(1) != q.argmax(1)).sum()), n_epochs=model.n_epochs, batch_size=model.batch_size,
                    optimizer_steps=model.n_epochs * int(np.ceil(len(selected) / model.batch_size))))
            result["batches"].append(dict(source=source, seed=seed, samples=len(rows), groups=output_groups))
    assert hashes == {str(path): sha256(path) for path in inputs}
    assert sha256(checkpoint) == hashes[str(checkpoint)]
    result["inputs_unchanged"] = True
    (args.run_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.run_dir / "分析结果.md").write_text(markdown(result), encoding="utf-8")
    print(f"Read-only grouped PPO audit complete: {args.run_dir}")


if __name__ == "__main__":
    assert category(0, ["SKIP"], None) == "skip"
    assert category(0, ["MOVE"], np.array([1.])) == "forward_move"
    assert category(0, ["MOVE"], np.array([0.])) == "other_move"
    main()
