"""Train one student side with MAESTRO opponent and scene replay."""
import argparse
import copy
import json
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import obs_as_tensor

from duel_runner import load_model
from vt2_observation import action_masks, encode_observation


class SceneGenerator:
    def __init__(self, source, seed):
        self.source = source
        self.seed = seed
        self.index = 0
        self.rng = np.random.default_rng(seed)

    def next(self):
        if self.source == "random":
            from random_scenes import make_scenes

            scene = make_scenes(1, seed=self.seed + self.index)[0]
            scene["seed"] = 9_800_000 + self.index
        else:
            from train_large_policy import SHAPES

            mine, theirs = SHAPES[int(self.rng.integers(len(SHAPES)))]
            size = int(self.rng.integers(8, 15))
            scene = dict(
                seed=9_100_000 + self.index,
                dummy=False,
                attacker=[dict(monster=int(monster), count=size) for monster in theirs],
                defender=[dict(monster=int(monster), count=size) for monster in mine],
                group="three",
            )
        self.index += 1
        return scene


def scene_key(scene):
    return json.dumps(scene, sort_keys=True, separators=(",", ":"))


def update_buffer(buffers, opponent_id, scene, terminal_utility, values, student_version, step,
                  capacity):
    key = scene_key(scene)
    entries = buffers[opponent_id]
    entry = entries.get(key)
    action = "updated" if entry is not None else "inserted"
    rmax = max(entry["Rmax"], terminal_utility) if entry is not None else terminal_utility
    regret = float(np.mean([rmax - value for value in values]))
    if entry is None:
        entry = dict(
            scene=copy.deepcopy(scene),
            scene_key=key,
            Rmax=float(rmax),
            regret=regret,
            first_scored_step=step,
            last_replay_step=None,
            scored_student_version=student_version,
            valid_games=1,
        )
        entries[key] = entry
    else:
        entry.update(Rmax=float(rmax), regret=regret,
                     scored_student_version=student_version,
                     valid_games=entry["valid_games"] + 1)
    if len(entries) > capacity:
        evicted_key = min(entries, key=lambda item: (entries[item]["regret"],
                                                     entries[item]["first_scored_step"]))
        del entries[evicted_key]
        action = "evicted"
    return action, entry


def choose_opponent(buffers, opponent_ids, explore_lambda, rng):
    if rng.random() < explore_lambda:
        return rng.choice(opponent_ids)
    scored = [(max(entry["regret"] for entry in buffers[opponent_id].values()), opponent_id)
              for opponent_id in opponent_ids if buffers[opponent_id]]
    if not scored:
        return rng.choice(opponent_ids)
    highest = max(score for score, _ in scored)
    return rng.choice([opponent_id for score, opponent_id in scored if score == highest])


def ranked_probabilities(entries, field, reverse):
    ordered = sorted(entries, key=lambda entry: (entry[field], entry["first_scored_step"]),
                     reverse=reverse)
    weights = 1.0 / np.arange(1, len(ordered) + 1, dtype=np.float64)
    return ordered, weights / weights.sum()


def choose_scene(entries, step, staleness_weight, rng):
    records = list(entries.values())
    regret_ranked, regret_probs = ranked_probabilities(records, "regret", True)
    for entry in records:
        last_scored_step = (entry["last_replay_step"] if entry["last_replay_step"] is not None
                            else entry["first_scored_step"])
        entry["staleness"] = step - last_scored_step
    stale_ranked, stale_probs = ranked_probabilities(records, "staleness", True)
    probability_by_key = {entry["scene_key"]: float(probability) * (1 - staleness_weight)
                          for entry, probability in zip(regret_ranked, regret_probs)}
    for entry, probability in zip(stale_ranked, stale_probs):
        probability_by_key[entry["scene_key"]] += float(probability) * staleness_weight
    probabilities = np.asarray([probability_by_key[entry["scene_key"]] for entry in records])
    return rng.choice(records, p=probabilities / probabilities.sum())


def frozen_action(model, state):
    mask = action_masks(state)
    actions = state.get("valid_actions", [])
    if not actions or not mask.any():
        raise ValueError("opponent state has no legal action")
    prediction = model.predict(encode_observation(state), action_masks=mask, deterministic=True)[0]
    index = int(np.asarray(prediction).reshape(-1)[0])
    if index < 0 or index >= len(actions) or not mask[index]:
        raise ValueError(f"opponent selected invalid action index {index}")
    return actions[index]


def sample_student_action(model, state):
    model.policy.set_training_mode(False)
    mask = action_masks(state)
    if not mask.any():
        raise ValueError("student state has no legal action")
    observation = encode_observation(state)
    with torch.no_grad():
        action, value, log_prob = model.policy(
            obs_as_tensor(observation[None, :], model.device),
            action_masks=mask[None, :],
        )
    index = int(action.reshape(-1)[0].cpu())
    if not mask[index]:
        raise ValueError(f"student selected invalid action index {index}")
    return index, dict(observation=observation, action=index, value=float(value.reshape(-1)[0]),
                       log_prob=log_prob.reshape(-1)[0].detach().cpu(), mask=mask)


def ppo_update(model, trajectory, terminal_utility):
    if terminal_utility is None or not trajectory:
        return False
    buffer_class = model.rollout_buffer_class or MaskableRolloutBuffer
    buffer = buffer_class(len(trajectory), model.observation_space, model.action_space,
                          device=model.device, n_envs=1, gamma=model.gamma,
                          gae_lambda=model.gae_lambda, **model.rollout_buffer_kwargs)
    buffer.reset()
    for index, row in enumerate(trajectory):
        buffer.add(
            row["observation"][None, :],
            np.asarray([row["action"]]),
            np.asarray([terminal_utility if index == len(trajectory) - 1 else 0.0], dtype=np.float32),
            np.asarray([index == 0], dtype=bool),
            torch.as_tensor([row["value"]], device=model.device),
            row["log_prob"].reshape(1),
            action_masks=row["mask"][None, :],
        )
    buffer.compute_returns_and_advantage(torch.zeros(1, device=model.device), np.asarray([True]))
    previous_buffer = model.rollout_buffer
    previous_batch_size = model.batch_size
    previous_normalize_advantage = model.normalize_advantage
    try:
        model.set_logger(configure(None, []))
        model.rollout_buffer = buffer
        model._current_progress_remaining = 1.0
        model.num_timesteps += len(trajectory)
        if len(trajectory) == 1:
            model.batch_size = 1
            model.normalize_advantage = False
            MaskablePPO.train(model)
        else:
            model.train()
    finally:
        model.rollout_buffer = previous_buffer
        model.batch_size = previous_batch_size
        model.normalize_advantage = previous_normalize_advantage
    return True


def apply_episode_update(model, branch, trajectory, terminal_utility):
    if branch != "replay":
        return False
    return ppo_update(model, trajectory, terminal_utility)


def play_battle(scene_file, scene, student, opponent, student_side, max_steps=2000):
    from train_curriculum import engine

    trajectory = []
    state = None
    steps = 0
    terminal_utility = None
    error = None
    with engine(scene_file, agent_side="both", reward_version="melee_v2") as base:
        base.agent_side = student_side
        base.self_play = True
        base.strict_opponent = True
        base.set_inference_fn(lambda observation: frozen_action(opponent, observation))
        base.return_terminal_on_reset = True
        try:
            state, _ = base.reset()
            while not state.get("battle_over", False) and steps < max_steps:
                selected, row = sample_student_action(student, state)
                action = state["valid_actions"][selected]
                trajectory.append(row)
                steps += 1
                state, _, terminated, truncated, info = base.step(action)
                if truncated or info.get("protocol_error") or info.get("invalid_action"):
                    error = "truncated_or_protocol_error"
                    break
                feedback = info.get("last_action_feedback", {})
                if feedback.get("status") in ("fallback", "rejected"):
                    error = "rejected_action"
                    break
                if terminated != bool(state.get("battle_over", False)):
                    error = "termination_mismatch"
                    break
            if error is None and not state.get("battle_over", False):
                error = "step_limit"
            if error is None and trajectory:
                winner = state.get("winner_side")
                if winner == "draw":
                    terminal_utility = 0.0
                elif winner in ("attacker", "defender"):
                    terminal_utility = 1.0 if winner == student_side else -1.0
                else:
                    error = "invalid_winner"
            elif error is None:
                error = "no_student_decisions"
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
            base._close_client()
    mean_value = float(np.mean([row["value"] for row in trajectory])) if trajectory else None
    return dict(terminal_utility=terminal_utility, mean_value=mean_value,
                steps=steps, trajectory=trajectory, error=error)


def configure_profile(profile):
    if profile == "hero":
        os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                          FHEROES2_RL_HERO_MANA="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    else:
        for variable in ("FHEROES2_RL_HERO", "FHEROES2_RL_HERO_POWER",
                         "FHEROES2_RL_HERO_MANA", "FHEROES2_RL_HERO_EXTRA_SPELLS"):
            os.environ.pop(variable, None)
    os.environ.pop("FHEROES2_RL_HERO_ALL_SPELLS", None)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--opponents", type=Path, nargs="+", required=True)
    parser.add_argument("--side", choices=("attacker", "defender"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--replay-prob", type=float, default=0.8)
    parser.add_argument("--opp-explore-lambda", type=float, default=0.2)
    parser.add_argument("--staleness-weight", type=float, default=0.3)
    parser.add_argument("--buffer-size", type=int, default=32)
    parser.add_argument("--scene-source", choices=("three", "random"), default="three")
    parser.add_argument("--snapshot-every", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", choices=("hero", "no-hero"), default="hero")
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.buffer_size < 1 or args.snapshot_every < 0:
        parser.error("episodes and buffer size must be positive and snapshot interval nonnegative")
    if not 0 <= args.replay_prob <= 1 or not 0 <= args.opp_explore_lambda <= 1:
        parser.error("replay and opponent exploration probabilities must be in [0, 1]")
    if not 0 <= args.staleness_weight <= 1:
        parser.error("staleness weight must be in [0, 1]")
    if not args.resume.is_file() or any(not path.is_file() for path in args.opponents):
        parser.error("resume and opponent checkpoints must exist")
    return args


def main(argv=None):
    args = parse_args(argv)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    for name in ("curriculum.jsonl", "summary.json", "final_model.zip"):
        if (args.run_dir / name).exists():
            raise FileExistsError(args.run_dir / name)
    configure_profile(args.profile)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    student = load_model(args.resume)
    models = {}
    buffers = {}
    for index, path in enumerate(args.opponents, 1):
        opponent_id = f"opp{index}:{path.stem}"
        model = load_model(path)
        for candidate in (student, model):
            if tuple(candidate.observation_space.shape) != (9768,) or candidate.action_space.n != 256:
                raise ValueError("MAESTRO requires VT2 9768/256 checkpoints")
        model.policy.set_training_mode(False)
        models[opponent_id] = model
        buffers[opponent_id] = {}

    parameters_before = [parameter.detach().clone() for parameter in student.policy.parameters()]
    rng = random.Random(args.seed)
    chooser = np.random.default_rng(args.seed)
    generator = SceneGenerator(args.scene_source, args.seed)
    scene_file = args.run_dir / "current_scene.json"
    curriculum_path = args.run_dir / "curriculum.jsonl"
    replay_updates = 0
    student_version = 0
    total_steps = 0
    valid_episodes = 0
    episode = 0
    branch_counts = Counter()
    opponent_counts = Counter()
    next_snapshot = 1
    minimum_episodes = max(args.episodes, len(models))

    def run_episode(opponent_id, branch, replay_entry=None):
        nonlocal episode, student_version, total_steps, valid_episodes, replay_updates, next_snapshot
        scene = copy.deepcopy(replay_entry["scene"] if replay_entry else generator.next())
        write_json(scene_file, [scene])
        student_for_episode = student_version
        result = play_battle(scene_file, scene, student, models[opponent_id], args.side)
        terminal_utility = result["terminal_utility"]
        valid = terminal_utility is not None
        current = buffers[opponent_id].get(scene_key(scene))
        rmax = current["Rmax"] if current else None
        regret = current["regret"] if current else None
        buffer_action = "ignored"
        updated_student = False
        scoring_step = total_steps + result["steps"]

        if valid:
            valid_episodes += 1
            buffer_action, entry = update_buffer(
                buffers, opponent_id, scene, terminal_utility,
                [row["value"] for row in result["trajectory"]], student_for_episode,
                scoring_step, args.buffer_size)
            rmax = entry["Rmax"] if entry else terminal_utility
            regret = entry["regret"] if entry else None
            if branch == "replay":
                if scene_key(scene) in buffers[opponent_id]:
                    entry["last_replay_step"] = scoring_step
                updated_student = apply_episode_update(student, branch, result["trajectory"],
                                                       terminal_utility)
                if updated_student:
                    replay_updates += 1
                    student_version += 1
                    if args.snapshot_every and replay_updates % args.snapshot_every == 0:
                        snapshot = args.run_dir / f"student_snapshot_{next_snapshot:04d}.zip"
                        student.save(str(snapshot))
                        snapshot_id = f"snapshot{next_snapshot}:{snapshot.stem}"
                        frozen = load_model(snapshot)
                        frozen.policy.set_training_mode(False)
                        models[snapshot_id] = frozen
                        buffers[snapshot_id] = {}
                        next_snapshot += 1

        total_steps += result["steps"]
        episode += 1
        branch_counts[branch] += 1
        opponent_counts[opponent_id] += 1
        row = dict(episode=episode, student_version=student_for_episode, side=args.side,
                   opponent_id=opponent_id, branch=branch,
                   scene_key=scene_key(scene), terminal_utility=terminal_utility,
                   rmax=rmax, mean_value=result["mean_value"], regret=regret,
                   updated_student=bool(updated_student), buffer_action=buffer_action,
                   steps=result["steps"])
        with curriculum_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return valid

    for opponent_id in list(models):
        while not buffers[opponent_id]:
            run_episode(opponent_id, "probe")

    while episode < minimum_episodes:
        opponent_id = choose_opponent(buffers, list(models), args.opp_explore_lambda, rng)
        if not buffers[opponent_id] or rng.random() >= args.replay_prob:
            run_episode(opponent_id, "probe")
            continue
        entry = choose_scene(buffers[opponent_id], total_steps, args.staleness_weight, chooser)
        run_episode(opponent_id, "replay", entry)

    student.save(str(args.run_dir / "final_model.zip"))
    weights_changed = any(not torch.equal(before, after.detach())
                          for before, after in zip(parameters_before, student.policy.parameters()))
    summary = dict(
        episodes=episode,
        requested_episodes=args.episodes,
        valid_episodes=valid_episodes,
        invalid_episodes=episode - valid_episodes,
        probe_episodes=branch_counts["probe"],
        replay_episodes=branch_counts["replay"],
        replay_updates=replay_updates,
        student_version=student_version,
        opponent_draws=dict(opponent_counts),
        buffer_highest_regret={opponent_id: max((entry["regret"] for entry in entries.values()),
                                               default=None)
                               for opponent_id, entries in buffers.items()},
        buffer_entries={opponent_id: len(entries) for opponent_id, entries in buffers.items()},
        student_weights_changed=weights_changed,
    )
    write_json(args.run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
