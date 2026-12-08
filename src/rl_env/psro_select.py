"""Evaluate candidate strategy pools with fixed-benchmark PSRO screening."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from duel_runner import load_model, play_battle, resolve_device


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def solve_zero_sum(payoffs, iterations=20000):
    """Fictitious play for beta's maximizing rows and rho's minimizing columns."""
    payoffs = np.asarray(payoffs, dtype=np.float64)
    if payoffs.ndim != 2 or not payoffs.size or not np.isfinite(payoffs).all():
        raise ValueError("payoffs must be a finite non-empty matrix")
    row_counts = np.zeros(payoffs.shape[0], dtype=np.float64)
    column_counts = np.zeros(payoffs.shape[1], dtype=np.float64)
    row = column = 0
    for _ in range(iterations):
        row_counts[row] += 1
        column_counts[column] += 1
        row = int(np.argmax(payoffs @ (column_counts / column_counts.sum())))
        column = int(np.argmin((row_counts / row_counts.sum()) @ payoffs))
    mixture = column_counts / column_counts.sum()
    return mixture, float(np.max(payoffs @ mixture))


def exp3_update(weights, arm, loss, gamma):
    weights = np.asarray(weights, dtype=np.float64)
    probabilities = (1.0 - gamma) * weights / weights.sum() + gamma / len(weights)
    weights[arm] *= math.exp(-gamma * loss / (len(weights) * probabilities[arm]))
    weights /= weights.sum()
    return weights


def regularized_score(raw_pe, probability, delta, clamp_negative_delta=True):
    if clamp_negative_delta:
        delta = max(0.0, delta)
    return float(raw_pe + (1.0 - probability) * delta)


def select_candidate(scores, base_candidate_index):
    best_score = min(scores)
    tied = [index for index, score in enumerate(scores) if score == best_score]
    return base_candidate_index if base_candidate_index in tied else min(tied)


def configure_profile(profile):
    if profile == "hero":
        os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20",
                          FHEROES2_RL_HERO_MANA="20", FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    else:
        for variable in ("FHEROES2_RL_HERO", "FHEROES2_RL_HERO_POWER",
                         "FHEROES2_RL_HERO_MANA", "FHEROES2_RL_HERO_EXTRA_SPELLS"):
            os.environ.pop(variable, None)
    os.environ.pop("FHEROES2_RL_HERO_ALL_SPELLS", None)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-pool", type=Path, nargs="+", required=True)
    parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    parser.add_argument("--base-candidate-index", type=int, default=0)
    parser.add_argument("--eval-side", choices=("attacker", "defender"), required=True)
    parser.add_argument("--attackers", type=Path, nargs="+")
    parser.add_argument("--rm-br-episodes", type=int, default=0)
    parser.add_argument("--br-learning-rate", type=float)
    parser.add_argument("--no-clamp-negative-delta", dest="clamp_negative_delta",
                        action="store_false")
    parser.add_argument("--rm-steps", type=int, default=50)
    parser.add_argument("--battles-per-pair", type=int, default=12)
    parser.add_argument("--seed-start", type=int, default=9_960_000)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--profile", choices=("hero", "no-hero"), default="hero")
    args = parser.parse_args(argv)
    if args.rm_br_episodes < 0 or args.rm_steps < 1 or args.battles_per_pair < 1:
        parser.error("RM-BR episodes must be nonnegative and RM steps/battles must be positive")
    if not 0 <= args.base_candidate_index < len(args.candidates):
        parser.error("base candidate index is outside the candidate list")
    if args.seed_start < 0 or args.seed_start + args.battles_per_pair > 2**32:
        parser.error("battle seeds must fit in an unsigned 32-bit integer")
    checkpoints = args.old_pool + args.candidates + (args.attackers or [])
    if any(not path.is_file() for path in checkpoints):
        parser.error("all checkpoint paths must exist")
    return args


def _match_metadata(attacker_id, defender_id, path_by_id, hashes):
    attacker_path, defender_path = path_by_id[attacker_id], path_by_id[defender_id]
    return dict(match_id=f"{attacker_id}-vs-{defender_id}",
                attacker_path=str(attacker_path), attacker_sha256=hashes[attacker_id],
                defender_path=str(defender_path), defender_sha256=hashes[defender_id])


def _row_from_outcome(stage, attacker_id, defender_id, path_by_id, result,
                      utility, effective, anomalous):
    return dict(stage=stage, attacker_strategy=attacker_id, defender_strategy=defender_id,
                attacker_path=str(path_by_id[attacker_id]),
                defender_path=str(path_by_id[defender_id]),
                attacker_utility=result.get("attacker_utility"),
                defender_utility=result.get("defender_utility"),
                utility=utility, effective_battles=effective, anomalous_battles=anomalous)


def main(argv=None):
    args = parse_args(argv)
    device = resolve_device(args.device)
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if any((run_dir / name).exists() for name in
           ("candidate_scores.csv", "mixtures.json", "payoff_matrix.csv",
            "round_manifest.json")):
        raise FileExistsError(f"PSRO results already exist in {run_dir}")
    configure_profile(args.profile)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed_start)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed_start)
    rng = np.random.default_rng(args.seed_start)

    old_paths = [path.resolve() for path in args.old_pool]
    candidate_paths = [path.resolve() for path in args.candidates]
    beta_paths = [path.resolve() for path in (args.attackers or args.old_pool)]
    path_by_id = {f"old_{index}": path for index, path in enumerate(old_paths)}
    path_by_id.update({f"candidate_{index}": path
                       for index, path in enumerate(candidate_paths)})
    beta_ids = []
    for index, path in enumerate(beta_paths):
        existing = next((key for key, value in path_by_id.items() if value == path), None)
        if existing is None:
            existing = f"attacker_{index}"
            path_by_id[existing] = path
        beta_ids.append(existing)
    target_ids = [f"old_{index}" for index in range(len(old_paths))]
    candidate_ids = [f"candidate_{index}" for index in range(len(candidate_paths))]
    strategy_ids = list(path_by_id)
    hashes = {key: sha256(path) for key, path in path_by_id.items()}
    models_by_path = {}
    for path in path_by_id.values():
        key = str(path)
        if key not in models_by_path:
            model = load_model(path, device=device)
            if tuple(model.observation_space.shape) != (9768,) or model.action_space.n != 256:
                raise ValueError(f"unsupported checkpoint schema: {path}")
            model.policy.set_training_mode(False)
            models_by_path[key] = model
    models = {key: models_by_path[str(path)] for key, path in path_by_id.items()}

    from train_large_policy import batch

    scenes = batch(800, args.battles_per_pair)
    for index, scene in enumerate(scenes):
        scene["seed"] = args.seed_start + index
    scene_file = run_dir / "scenarios.json"
    scene_file.write_text(json.dumps(scenes, ensure_ascii=False), encoding="utf-8")
    payoff_rows = []
    payoff_by_pair = {}
    counts = dict(effective=0, anomalous=0)
    from train_curriculum import engine, write_json
    beta_on_attacker = args.eval_side == "defender"

    def record(result, stage, attacker_id, defender_id, utility):
        valid = utility is not None
        counts["effective" if valid else "anomalous"] += 1
        payoff_rows.append(_row_from_outcome(stage, attacker_id, defender_id, path_by_id,
                                             result, utility, int(valid), int(not valid)))
        return utility

    def play_in_arena(arena, attacker_id, defender_id, scene, stage):
        arena.scenario_bank = [scene]
        result = play_battle(arena, models[attacker_id], models[defender_id], scene,
                             _match_metadata(attacker_id, defender_id, path_by_id, hashes),
                             True, 2000)
        utility = (result["attacker_utility"] if beta_on_attacker
                   else result["defender_utility"])
        record(result, stage, attacker_id, defender_id, utility)
        return utility

    # One fixed D_eval matrix is reused for the old equilibrium and every trial pool.
    with engine(scene_file, agent_side="both", reward_version="melee_v2") as arena:
        arena.strict_opponent = True
        arena.return_terminal_on_reset = True
        for attacker_id in strategy_ids:
            for defender_id in strategy_ids:
                values = [play_in_arena(arena, attacker_id, defender_id, scene, "cross-play")
                          for scene in scenes]
                valid = [value for value in values if value is not None]
                payoff_by_pair[(attacker_id, defender_id)] = (
                    float(np.mean(valid)) if valid else None)

    if counts["anomalous"]:
        raise RuntimeError(f"cross-play produced {counts['anomalous']} anomalous battles")

    def matrix_for(beta_group, target_group):
        matrix = np.empty((len(beta_group), len(target_group)), dtype=np.float64)
        for i, beta_id in enumerate(beta_group):
            for j, target_id in enumerate(target_group):
                pair = ((beta_id, target_id) if beta_on_attacker
                        else (target_id, beta_id))
                value = payoff_by_pair.get(pair)
                if value is None:
                    raise RuntimeError(f"missing payoff for {pair}")
                matrix[i, j] = value if beta_on_attacker else -value
        return matrix

    old_beta_ids = [f"old_{index}" for index in range(len(old_paths))]
    old_matrix = matrix_for(old_beta_ids, target_ids)
    rho_r, old_baseline = solve_zero_sum(old_matrix)
    fixed_beta_ids = beta_ids
    trial_target_ids = target_ids + candidate_ids
    trial_records = []
    mixtures = {"rho_r": {key: float(probability)
                          for key, probability in zip(target_ids, rho_r)}, "rho_k": []}
    eta_gamma = min(0.25, math.sqrt(len(trial_target_ids) / args.rm_steps))
    effective_rm_steps = 0

    if args.rm_br_episodes:
        from train_maestro import ppo_update, play_battle as train_battle, set_learning_rate

    for candidate_index, candidate_id in enumerate(candidate_ids):
        arms = target_ids + [candidate_id]
        payoff_matrix = matrix_for(fixed_beta_ids, arms)
        weights = np.ones(len(arms), dtype=np.float64)
        exp3_probabilities = np.full(len(arms), 1.0 / len(arms))
        beta_model = (load_model(args.attackers[0].resolve() if args.attackers else old_paths[0],
                                 device=device) if args.rm_br_episodes else None)
        if beta_model is not None:
            if args.br_learning_rate is not None:
                set_learning_rate(beta_model, args.br_learning_rate)
            beta_model.policy.set_training_mode(False)
        beta_id = f"beta_candidate_{candidate_index}"
        if beta_model is not None:
            beta_source = args.attackers[0].resolve() if args.attackers else old_paths[0]
            path_by_id[beta_id] = beta_source
            hashes[beta_id] = sha256(beta_source)
            models[beta_id] = beta_model
        trained_battles = 0
        trained_errors = 0
        scene_index = 0
        training_scene_file = run_dir / f"rm_scene_{candidate_index}.json"

        def beta_values(current_probabilities):
            return payoff_matrix @ current_probabilities

        def record_training(result, target_id):
            nonlocal trained_battles, trained_errors
            terminal_utility = result["terminal_utility"]
            valid = terminal_utility is not None
            trained_battles += int(valid)
            trained_errors += int(not valid)
            beta_reward = terminal_utility
            if beta_reward is not None:
                attacker_utility = beta_reward if beta_on_attacker else -beta_reward
                defender_utility = -attacker_utility
            else:
                attacker_utility = defender_utility = None
            attacker_id = beta_id if beta_on_attacker else target_id
            defender_id = target_id if beta_on_attacker else beta_id
            path_by_id.setdefault(beta_id, Path("<online-ppo>"))
            payoff_rows.append(dict(stage="rm-br-training", attacker_strategy=attacker_id,
                                    defender_strategy=defender_id,
                                    attacker_path=str(path_by_id[attacker_id]),
                                    defender_path=str(path_by_id[defender_id]),
                                    attacker_utility=attacker_utility,
                                    defender_utility=defender_utility,
                                    utility=beta_reward, effective_battles=int(valid),
                                    anomalous_battles=int(not valid)))
            counts["effective" if valid else "anomalous"] += 1

        for iteration in range(args.rm_steps):
            probabilities = ((1.0 - eta_gamma) * weights / weights.sum()
                             + eta_gamma / len(arms))
            arm_index = int(rng.choice(len(arms), p=probabilities))
            target_id = arms[arm_index]
            scene = scenes[iteration % len(scenes)]
            if beta_model is not None and iteration < args.rm_br_episodes:
                training_scene_file.write_text(json.dumps([scene], ensure_ascii=False),
                                               encoding="utf-8")
                result = train_battle(training_scene_file, scene, beta_model,
                                      models[target_id],
                                      "attacker" if beta_on_attacker else "defender")
                record_training(result, target_id)
                if result["terminal_utility"] is not None:
                    ppo_update(beta_model, result["trajectory"], result["terminal_utility"])
                utility = result["terminal_utility"]
            elif beta_model is not None:
                attacker_id = beta_id if beta_on_attacker else target_id
                defender_id = target_id if beta_on_attacker else beta_id
                with engine(scene_file, agent_side="both", reward_version="melee_v2") as arena:
                    arena.strict_opponent = True
                    arena.return_terminal_on_reset = True
                    result = play_battle(
                        arena, models[attacker_id], models[defender_id], scene,
                        _match_metadata(attacker_id, defender_id, path_by_id, hashes), True, 2000)
                attacker_utility = result["attacker_utility"]
                utility = attacker_utility if beta_on_attacker else -attacker_utility
                record(result, f"exp3-{candidate_index}", attacker_id, defender_id, utility)
            else:
                beta_values_now = beta_values(probabilities)
                beta_index = int(np.argmax(beta_values_now))
                beta_id_now = fixed_beta_ids[beta_index]
                attacker_id = beta_id_now if beta_on_attacker else target_id
                defender_id = target_id if beta_on_attacker else beta_id_now
                with engine(scene_file, agent_side="both", reward_version="melee_v2") as arena:
                    arena.strict_opponent = True
                    arena.return_terminal_on_reset = True
                    result = play_battle(
                        arena, models[attacker_id], models[defender_id], scene,
                        _match_metadata(attacker_id, defender_id, path_by_id, hashes), True, 2000)
                attacker_utility = result["attacker_utility"]
                utility = attacker_utility if beta_on_attacker else -attacker_utility
                record(result, f"exp3-{candidate_index}", attacker_id, defender_id, utility)
            if utility is None:
                continue
            loss = min(1.0, max(0.0, (utility + 1.0) / 2.0))
            weights = exp3_update(weights, arm_index, loss, eta_gamma)
            effective_rm_steps += 1

        exp3_probabilities = ((1.0 - eta_gamma) * weights / weights.sum()
                              + eta_gamma / len(arms))

        if beta_model is not None:
            while trained_battles < args.rm_br_episodes:
                scene = scenes[scene_index % len(scenes)]
                scene_index += 1
                arm_index = int(rng.choice(len(arms), p=exp3_probabilities))
                target_id = arms[arm_index]
                training_scene_file.write_text(json.dumps([scene], ensure_ascii=False),
                                               encoding="utf-8")
                result = train_battle(training_scene_file, scene, beta_model,
                                      models[target_id],
                                      "attacker" if beta_on_attacker else "defender")
                record_training(result, target_id)
                if result["terminal_utility"] is not None:
                    ppo_update(beta_model, result["trajectory"], result["terminal_utility"])
                    weights = exp3_update(
                        weights, arm_index,
                        min(1.0, max(0.0, (result["terminal_utility"] + 1.0) / 2.0)),
                        eta_gamma)
                    exp3_probabilities = ((1.0 - eta_gamma) * weights / weights.sum()
                                          + eta_gamma / len(arms))
                    effective_rm_steps += 1
                if trained_errors + trained_battles >= args.rm_br_episodes * 2:
                    break
            if trained_battles != args.rm_br_episodes:
                raise RuntimeError(f"RM-BR training reached {trained_battles}/"
                                   f"{args.rm_br_episodes} valid episodes")
            trained_values = np.empty(len(trial_target_ids), dtype=np.float64)
            with engine(scene_file, agent_side="both", reward_version="melee_v2") as arena:
                arena.strict_opponent = True
                arena.return_terminal_on_reset = True
                for target_index, target_id in enumerate(trial_target_ids):
                    values = []
                    for scene in scenes:
                        attacker_id = beta_id if beta_on_attacker else target_id
                        defender_id = target_id if beta_on_attacker else beta_id
                        arena.scenario_bank = [scene]
                        result = play_battle(
                            arena, models[attacker_id], models[defender_id], scene,
                            dict(match_id=f"{beta_id}-vs-{target_id}",
                                 attacker_path=str(path_by_id[attacker_id]),
                                 attacker_sha256=(hashes.get(attacker_id) or "online"),
                                 defender_path=str(path_by_id[defender_id]),
                                 defender_sha256=(hashes.get(defender_id) or "online")), True, 2000)
                        attacker_utility = result["attacker_utility"]
                        utility = (attacker_utility if beta_on_attacker else -attacker_utility)
                        values.append(record(result, "rm-br-evaluation", attacker_id,
                                             defender_id, utility))
                    valid = [value for value in values if value is not None]
                    if len(valid) != len(scenes):
                        raise RuntimeError(f"RM-BR evaluation failed for {beta_id} vs {target_id}")
                    trained_values[target_index] = float(np.mean(valid))
            payoff_for_rm = np.vstack((payoff_matrix, trained_values[:len(arms)]))
        else:
            payoff_for_rm = payoff_matrix

        if beta_model is not None:
            raw = float(trained_values[:len(arms)] @ exp3_probabilities)
            old_value = float(trained_values[:len(target_ids)] @ rho_r)
        else:
            beta_values_final = payoff_for_rm @ exp3_probabilities
            selected_beta_index = int(np.argmax(beta_values_final))
            raw = float(beta_values_final[selected_beta_index])
            beta_target_row = payoff_for_rm[selected_beta_index]
            old_value = float(beta_target_row[:len(target_ids)] @ rho_r)

        candidate_probability = float(exp3_probabilities[-1])
        delta = old_baseline - old_value
        score = regularized_score(raw, candidate_probability, delta, args.clamp_negative_delta)
        trial_records.append(dict(candidate_index=candidate_index,
                                  candidate_path=str(candidate_paths[candidate_index]),
                                  candidate_sha256=sha256(candidate_paths[candidate_index]),
                                  raw_pe=raw, p_k=candidate_probability,
                                  old_baseline=old_baseline, delta_k=delta,
                                  reg_score=score, negative_delta=delta < 0))
        mixtures["rho_k"].append(dict(candidate_index=candidate_index,
                                      rho={key: float(probability)
                                           for key, probability in zip(arms,
                                                                      exp3_probabilities)}))

        if beta_model is not None:
            del models[beta_id]
            training_scene_file.unlink(missing_ok=True)
            del beta_model
            if device == "cuda":
                torch.cuda.empty_cache()

    selected_index = select_candidate([row["reg_score"] for row in trial_records],
                                      args.base_candidate_index)
    trial_records[selected_index]["selected"] = True
    for index, row in enumerate(trial_records):
        row.setdefault("selected", index == selected_index)

    matrix_fields = ("stage", "attacker_strategy", "defender_strategy", "attacker_path",
                     "defender_path", "attacker_utility", "defender_utility", "utility",
                     "effective_battles", "anomalous_battles")
    with (run_dir / "payoff_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=matrix_fields)
        writer.writeheader()
        writer.writerows(payoff_rows)
    score_fields = ("candidate_index", "candidate_path", "candidate_sha256", "raw_pe",
                    "p_k", "old_baseline", "delta_k", "reg_score", "negative_delta",
                    "selected")
    with (run_dir / "candidate_scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=score_fields)
        writer.writeheader()
        writer.writerows(trial_records)
    write_json(run_dir / "mixtures.json", mixtures)
    manifest = dict(
        parameters=dict(old_pool=[str(path) for path in old_paths],
                        candidates=[str(path) for path in candidate_paths],
                        attackers=[str(path) for path in beta_paths],
                        base_candidate_index=args.base_candidate_index,
                        eval_side=args.eval_side, rm_br_episodes=args.rm_br_episodes,
                        rm_steps=args.rm_steps, battles_per_pair=args.battles_per_pair,
                        seed_start=args.seed_start, device=device, profile=args.profile),
        device=device, profile=args.profile,
        beta_side="attacker" if beta_on_attacker else "defender",
        effective_battles=counts["effective"], anomalous_battles=counts["anomalous"],
        effective_rm_steps=effective_rm_steps,
        old_baseline=old_baseline,
        selected_candidate_index=selected_index,
        selected_candidate_path=str(candidate_paths[selected_index]),
        selected_candidate_sha256=sha256(candidate_paths[selected_index]))
    write_json(run_dir / "round_manifest.json", manifest)
    scene_file.unlink()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
