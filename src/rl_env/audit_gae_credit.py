"""Read-only comparison of GAE choices on archived on-policy PPO batches."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.logger import configure

from audit_ppo_drift import movement_progress
from train_curriculum import BattleBatchMaskablePPO
from vt2_observation import ACTION_OFFSET


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gae(rewards, values, starts, last_values, dones, gamma, gae_lambda):
    """Match SB3's time-major terminal barriers exactly."""
    advantages = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1])
    for step in reversed(range(len(rewards))):
        nonterminal = 1.0 - (dones if step == len(rewards) - 1 else starts[step + 1])
        next_values = last_values if step == len(rewards) - 1 else values[step + 1]
        carry = rewards[step] + gamma * next_values * nonterminal - values[step] + gamma * gae_lambda * nonterminal * carry
        advantages[step] = carry
    return advantages


def action_type(feature):
    return "MOVE" if feature[2] else "ATTACK" if feature[3] else "SKIP"


def contact_distance(rows, envs):
    """Number of the acting side's approach turns until its next attack state."""
    result = [None] * len(rows)
    by_episode = defaultdict(list)
    episode = [0] * envs
    for index, row in enumerate(rows):
        env = row["env"]
        by_episode[env, episode[env]].append(index)
        episode[env] += int(row["done"])
    for indices in by_episode.values():
        distance = None
        for index in reversed(indices):
            if rows[index]["phase"] == "contact":
                distance = 0
            elif distance is not None:
                distance += 1
                result[index] = distance
    return result


def mean(values):
    return float(np.mean(values)) if len(values) else None


def group_stats(indices, advantages, normalized, rows):
    selected = np.asarray(indices, dtype=int)
    outcomes = [rows[index]["outcome"] for index in selected]
    return dict(samples=len(selected), raw_advantage=mean(advantages[selected]),
                normalized_advantage=mean(normalized[selected]),
                raw_positive=mean(advantages[selected] > 0),
                normalized_positive=mean(normalized[selected] > 0),
                completed_samples=sum(outcome != "unfinished" for outcome in outcomes),
                wins=outcomes.count("win"), losses=outcomes.count("loss"))


def gradients(model, observations, masks, actions, normalized, forward_masks, group_indices):
    parameters = [parameter for name, parameter in model.policy.named_parameters()
                  if name.startswith(("mlp_extractor.context_net.", "mlp_extractor.scorer."))]
    assert parameters

    def derivative(loss):
        partial = torch.autograd.grad(loss, parameters, allow_unused=True)
        return torch.cat([(item if item is not None else torch.zeros_like(parameter)).detach().flatten()
                          for item, parameter in zip(partial, parameters)])

    scope = np.flatnonzero(forward_masks.any(1))
    assert len(scope)
    forward_gradient, forward_mass = None, 0.0
    for start in range(0, len(scope), 64):
        indices = scope[start:start + 64]
        probabilities = model.policy.get_distribution(torch.as_tensor(observations[indices]),
                                                      action_masks=masks[indices]).distribution.probs
        forward = torch.as_tensor(forward_masks[indices], dtype=probabilities.dtype)
        forward_mass += float((probabilities * forward).sum().detach()) / len(scope)
        item = derivative((probabilities * forward).sum() / len(scope))
        forward_gradient = item if forward_gradient is None else forward_gradient + item
    result = dict(forward_scope_samples=len(scope), forward_mass=forward_mass,
                  forward_gradient_norm=float(forward_gradient.norm()), groups={})
    for label, indices in group_indices.items():
        if not len(indices):
            continue
        total = torch.zeros_like(forward_gradient)
        for start in range(0, len(indices), 64):
            chosen = np.asarray(indices[start:start + 64], dtype=int)
            _, log_probability, _ = model.policy.evaluate_actions(
                torch.as_tensor(observations[chosen]), torch.as_tensor(actions[chosen]).long(), action_masks=masks[chosen])
            total += derivative(-(log_probability * torch.as_tensor(normalized[chosen])).sum() / len(observations))
        result["groups"][label] = dict(gradient_norm=float(total.norm()),
                                       forward_mass_change_per_unit_gradient_descent=float(-torch.dot(forward_gradient, total)))
    return result


def update_once(checkpoint, seed, data, observations, masks, actions, forward_masks):
    """Replay one candidate PPO update in RAM only, then discard its weights."""
    model = BattleBatchMaskablePPO.load(checkpoint, device="cpu", seed=seed,
                                        learning_rate=1e-4, ent_coef=.005,
                                        gamma=1., gae_lambda=1., normalize_advantage=False)
    model.set_logger(configure(None, []))
    model.logger.dump = lambda *args, **kwargs: None
    with torch.no_grad():
        before = np.concatenate([model.policy.get_distribution(torch.as_tensor(observations[start:start + 64]),
                                                                 action_masks=masks[start:start + 64]).distribution.probs.cpu().numpy()
                                 for start in range(0, len(observations), 64)])
    steps, envs = data["observations"].shape[:2]
    buffer = MaskableRolloutBuffer(steps, model.observation_space, model.action_space,
                                   device="cpu", n_envs=envs, gamma=1., gae_lambda=1.)
    for name in ("observations", "actions", "rewards", "values", "returns", "advantages"):
        setattr(buffer, name, data[name].copy())
    buffer.episode_starts, buffer.action_masks = data["starts"].copy(), data["masks"].copy()
    buffer.log_probs = np.log(before[np.arange(len(actions)), actions].clip(1e-30)).reshape(steps, envs)
    buffer.full, buffer.pos = True, steps
    model.rollout_buffer, model._current_progress_remaining = buffer, 1.
    model.train()
    with torch.no_grad():
        after = np.concatenate([model.policy.get_distribution(torch.as_tensor(observations[start:start + 64]),
                                                                action_masks=masks[start:start + 64]).distribution.probs.cpu().numpy()
                                for start in range(0, len(observations), 64)])
    scope = forward_masks.any(1)
    selected = forward_masks[scope]
    return dict(forward_before=float((before[scope] * selected).sum(1).mean()),
                forward_after=float((after[scope] * selected).sum(1).mean()),
                forward_delta=float(((after - before)[scope] * selected).sum(1).mean()),
                skip_before=float(before[scope, 0].mean()), skip_after=float(after[scope, 0].mean()),
                mean_kl=float((before[scope] * (np.log(before[scope].clip(1e-30)) - np.log(after[scope].clip(1e-30)))).sum(1).mean()),
                weights_discarded=True)


def markdown(result):
    lines = ["# GAE 接敌前移动信用诊断", "", "仅复算已归档的真实 on-policy 批次；未启动引擎、采样、优化或保存模型。", "",
             "| 批次 | GAE 配置 | 推进 MOVE 原始优势 | 推进 MOVE 标准化优势 | 对推进概率的局部方向 |",
             "|---|---|---:|---:|---:|"]
    for batch in result["batches"]:
        for config in batch["configs"]:
            stats = config["groups"].get("forward_move", {})
            direction = config["gradient"]["groups"]["all"]["forward_mass_change_per_unit_gradient_descent"]
            lines.append("| {seed} | {name} | {raw:.4f} | {normalized:.4f} | {direction:.5f} |".format(
                seed=batch["seed"], name=config["name"], raw=stats.get("raw_advantage", float("nan")),
                normalized=stats.get("normalized_advantage", float("nan")), direction=direction))
    lines += ["", "正值代表在冻结网络的欧氏无穷小梯度下降近似下，推进 MOVE 概率上升；它不是实际 Adam、多 epoch、裁剪 PPO 更新，也不代表跨状态动作组的因果价值。",
              "`lambda=1` 对未完成批次仍使用同一价值 bootstrap；只有完整终局回合才等同于完整战斗返回。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    checkpoint = root / "ppo_fheroes2_baseline_v002.zip"
    sources = (("stage1_20261017_ppo_credit_source_v1", (131, 132)),
               ("stage1_20261018_contact_signal_source_v1", (141, 142)))
    if args.run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.run_dir}")
    args.run_dir.mkdir(parents=True)
    torch.set_num_threads(1)
    inputs = [checkpoint, Path(__file__)]
    for name, seeds in sources:
        directory = root / "runs" / name
        inputs.append(directory / "manifest.json")
        for seed in seeds:
            inputs.extend((directory / f"seed{seed}" / "batch.npz", directory / f"seed{seed}" / "transitions.jsonl"))
    hashes = {str(path): sha256(path) for path in inputs}
    model = BattleBatchMaskablePPO.load(checkpoint, device="cpu", ent_coef=.005)
    before = {key: value.clone() for key, value in model.policy.state_dict().items()}
    result = dict(status="complete", optimizer_steps=0, engine_started=False, model_saved=False,
                  inputs_sha256=hashes, batches=[],
                  limitation="Same archived state distribution and frozen values. This measures GAE and initial surrogate geometry, not causal action values or live win rates.")
    for source, seeds in sources:
        manifest = json.loads((root / "runs" / source / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "complete" and manifest["sha256"] == hashes[str(checkpoint)]
        for seed in seeds:
            directory = root / "runs" / source / f"seed{seed}"
            with np.load(directory / "batch.npz") as archive:
                data = {key: archive[key].copy() for key in archive.files}
            observations = data["observations"].reshape(-1, data["observations"].shape[-1])
            masks = data["masks"].reshape(-1, 256).astype(bool)
            actions = data["actions"].reshape(-1).astype(int)
            rows = [json.loads(line) for line in (directory / "transitions.jsonl").read_text(encoding="utf-8").splitlines()]
            assert len(observations) == len(rows)
            original = gae(data["rewards"], data["values"], data["starts"], data["last_values"], data["dones"], .99, .95)
            np.testing.assert_allclose(original, data["advantages"], atol=2e-5, rtol=2e-5)
            distance = contact_distance(rows, data["observations"].shape[1])
            groups, forward_masks = defaultdict(list), np.zeros_like(masks)
            for index, (observation, mask, chosen, row) in enumerate(zip(observations, masks, actions, rows)):
                features = observation[ACTION_OFFSET:].reshape(256, 16)
                count = int(mask.sum())
                assert mask[:count].all() and not mask[count:].any() and mask[chosen]
                types = [action_type(feature) for feature in features[:count]]
                progress = movement_progress(observation, [dict(type=kind) for kind in types])
                groups["all"].append(index)
                if row["phase"] == "approach":
                    if progress is not None:
                        forward_masks[index, :count] = progress > 0
                    selected = types[chosen]
                    label = "skip" if selected == "SKIP" else "forward_move" if selected == "MOVE" and progress is not None and progress[chosen] > 0 else "other_move"
                    groups[label].append(index)
                    if label == "forward_move" and distance[index] is not None:
                        groups[f"forward_move_contact_in_{min(distance[index], 4)}"].append(index)
            configs = []
            for name, gamma, gae_lambda, normalize_advantage in (("original_gamma0.99_lambda0.95", .99, .95, True),
                                                                   ("gamma0.99_lambda1", .99, 1., True),
                                                                   ("gamma1_lambda1", 1., 1., True),
                                                                   ("gamma1_lambda1_no_normalization", 1., 1., False)):
                advantages = gae(data["rewards"], data["values"], data["starts"], data["last_values"], data["dones"], gamma, gae_lambda).reshape(-1)
                normalized = (advantages - advantages.mean()) / (advantages.std(ddof=1) + 1e-8)
                item = dict(name=name, gamma=gamma, gae_lambda=gae_lambda, normalize_advantage=normalize_advantage,
                                    groups={label: group_stats(indices, advantages, normalized, rows) for label, indices in groups.items()},
                                    gradient=gradients(model, observations, masks, actions,
                                                       normalized if normalize_advantage else advantages, forward_masks, groups))
                if not normalize_advantage:
                    replay = dict(data)
                    replay["advantages"] = advantages.reshape(data["advantages"].shape)
                    replay["returns"] = data["values"] + replay["advantages"]
                    item["one_update_in_memory"] = update_once(checkpoint, seed, replay, observations, masks, actions, forward_masks)
                configs.append(item)
            result["batches"].append(dict(source=source, seed=seed, samples=len(rows), configs=configs))
    assert all(torch.equal(value, model.policy.state_dict()[key]) for key, value in before.items())
    assert hashes == {str(path): sha256(path) for path in inputs}
    result["inputs_unchanged"] = True
    result["in_memory_weights_unchanged"] = True
    (args.run_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.run_dir / "分析结果.md").write_text(markdown(result), encoding="utf-8")
    print(f"Read-only GAE audit complete: {args.run_dir}")


if __name__ == "__main__":
    np.testing.assert_allclose(gae(np.array([[1.], [10.], [-5.]]), np.zeros((3, 1)),
                                   np.array([[1.], [0.], [1.]]), np.array([123.]), np.array([True]), 1., 1.),
                               np.array([[11.], [10.], [-5.]]))
    main()
