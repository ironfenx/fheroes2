"""Run deterministic or sampled frozen-policy cross-play battles."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from vt2_observation import VT2ProtocolError, action_masks, encode_observation


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(path):
    from stable_baselines3.common.save_util import load_from_zip_file

    from large_candidate_policy import LargeCandidatePolicy, build_large_model
    from spatial_candidate_policy import SpatialLargeCandidatePolicy, build_spatial_model
    from train_ppo import BattleBatchMaskablePPO

    data, parameters, _ = load_from_zip_file(path, device="cpu")
    policy_class = data.get("policy_class")
    if policy_class in (LargeCandidatePolicy, SpatialLargeCandidatePolicy):
        action_attention = any("action_attn" in name for name in parameters["policy"])
        builder = build_spatial_model if policy_class is SpatialLargeCandidatePolicy else build_large_model
        return builder(path, action_attention=action_attention)
    return BattleBatchMaskablePPO.load(path, device="cpu")


def outcome_utilities(winner_side, terminal_status):
    if terminal_status in ("truncated", "protocol_error"):
        return None, None
    if winner_side == "draw":
        return 0, 0
    if winner_side == "attacker":
        return 1, -1
    if winner_side == "defender":
        return -1, 1
    return None, None


def make_summary(rows, deterministic, profile):
    def summarize(group):
        valid = [row for row in group if row["attacker_utility"] is not None]
        return {
            "battles": len(group),
            "effective_battles": len(valid),
            "attacker_valid_battles": len(valid),
            "defender_valid_battles": len(valid),
            "truncated_battles": sum(row["terminal_status"] == "truncated" for row in group),
            "protocol_error_battles": sum(row["protocol_error"] for row in group),
            "attacker_wins": sum(row["winner_side"] == "attacker" for row in valid),
            "defender_wins": sum(row["winner_side"] == "defender" for row in valid),
            "draws": sum(row["winner_side"] == "draw" for row in valid),
            "attacker_average_utility": float(np.mean([row["attacker_utility"] for row in valid])) if valid else None,
            "defender_average_utility": float(np.mean([row["defender_utility"] for row in valid])) if valid else None,
        }

    result = summarize(rows)
    result.update(deterministic=deterministic, profile=profile, by_family={})
    for family in sorted({row["family"] for row in rows}):
        result["by_family"][family] = summarize([row for row in rows if row["family"] == family])
    return result


def play_battle(arena, attacker_model, defender_model, scene, metadata, deterministic, max_steps):
    family = str(scene.get("family", scene.get("group", "unknown")))
    row = {
        "match_id": metadata["match_id"],
        "battle_seed": int(scene["seed"]),
        "scene_id": str(scene.get("scene_id", f"{family}-{scene['seed']}")),
        "family": family,
        "attacker_path": metadata["attacker_path"],
        "attacker_sha256": metadata["attacker_sha256"],
        "defender_path": metadata["defender_path"],
        "defender_sha256": metadata["defender_sha256"],
        "winner_side": None,
        "attacker_utility": None,
        "defender_utility": None,
        "terminal_status": "protocol_error",
        "attacker_steps": 0,
        "defender_steps": 0,
        "total_steps": 0,
        "protocol_error": False,
        "deterministic": deterministic,
    }
    try:
        state, _ = arena.reset()
        terminal = bool(state.get("battle_over", False))
        for _ in range(max_steps):
            if terminal:
                break
            side = arena._get_current_side(state)
            if side not in ("attacker", "defender"):
                raise VT2ProtocolError(f"unknown acting side {side!r}")
            actions = state.get("valid_actions", [])
            if not isinstance(actions, list) or not actions:
                raise VT2ProtocolError("non-terminal state has no valid_actions")

            mask = action_masks(state)
            if not mask.any():
                raise VT2ProtocolError("non-terminal state has no valid masked action")
            model = attacker_model if side == "attacker" else defender_model
            observation = encode_observation(state)
            prediction = model.predict(observation, action_masks=mask, deterministic=deterministic)[0]
            selected = int(np.asarray(prediction).reshape(-1)[0])
            if selected < 0 or selected >= len(actions) or not mask[selected]:
                raise VT2ProtocolError(f"policy selected invalid action index {selected}")
            action = actions[selected]
            if not isinstance(action, dict) or not action:
                raise VT2ProtocolError(f"valid_actions[{selected}] is not an action dict")

            row[f"{side}_steps"] += 1
            row["total_steps"] += 1
            state, _, terminated, truncated, info = arena.step(action)
            if info.get("protocol_error") or info.get("invalid_action"):
                raise VT2ProtocolError(f"arena step reported a protocol error: {info}")
            feedback = info.get("last_action_feedback", {})
            if isinstance(feedback, dict) and feedback.get("status") in ("fallback", "rejected"):
                raise VT2ProtocolError(f"engine rejected valid action: {feedback}")
            if truncated:
                row["terminal_status"] = "truncated"
                arena._close_client()
                return row
            if terminated != bool(state.get("battle_over", False)):
                raise VT2ProtocolError("arena termination flag disagrees with battle_over")
            terminal = terminated

        if not terminal:
            row["terminal_status"] = "truncated"
            arena._close_client()
            return row

        winner = state.get("winner_side")
        if winner not in ("attacker", "defender", "draw"):
            raise VT2ProtocolError(f"terminal state has invalid winner_side {winner!r}")
        row["winner_side"] = winner
        row["terminal_status"] = str(state.get("termination_reason") or "army_defeated")
        row["attacker_utility"], row["defender_utility"] = outcome_utilities(winner, row["terminal_status"])
    except Exception as error:
        row["terminal_status"] = "protocol_error"
        row["protocol_error"] = True
        row["error"] = f"{type(error).__name__}: {error}"
        arena._close_client()
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attacker", type=Path, required=True)
    parser.add_argument("--defender", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--battles", type=int, default=12)
    parser.add_argument("--seed-start", type=int, default=9_900_000)
    parser.add_argument("--max-steps", type=int, default=200)
    decoding = parser.add_mutually_exclusive_group()
    decoding.add_argument("--deterministic", dest="deterministic", action="store_true")
    decoding.add_argument("--stochastic", dest="deterministic", action="store_false")
    parser.set_defaults(deterministic=True)
    parser.add_argument("--profile", choices=("hero", "no-hero"), default="hero")
    parser.add_argument("--no-hero", dest="profile", action="store_const", const="no-hero")
    args = parser.parse_args(argv)
    if args.battles < 1 or args.max_steps < 1:
        parser.error("--battles and --max-steps must be positive")
    if args.seed_start < 0 or args.seed_start + args.battles > 2**32:
        parser.error("battle seeds must fit in an unsigned 32-bit integer")

    attacker_path, defender_path = args.attacker.resolve(), args.defender.resolve()
    if not attacker_path.is_file() or not defender_path.is_file():
        parser.error("both checkpoint paths must exist")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    if args.profile == "hero":
        os.environ.update(FHEROES2_RL_HERO="1", FHEROES2_RL_HERO_POWER="20", FHEROES2_RL_HERO_MANA="20",
                          FHEROES2_RL_HERO_EXTRA_SPELLS="1")
    else:
        for variable in ("FHEROES2_RL_HERO", "FHEROES2_RL_HERO_POWER", "FHEROES2_RL_HERO_MANA",
                         "FHEROES2_RL_HERO_EXTRA_SPELLS"):
            os.environ.pop(variable, None)
    os.environ.pop("FHEROES2_RL_HERO_ALL_SPELLS", None)

    from train_curriculum import engine, write_json
    from train_large_policy import batch

    torch.set_num_threads(1)
    attacker_model, defender_model = load_model(attacker_path), load_model(defender_path)
    for model in (attacker_model, defender_model):
        if tuple(model.observation_space.shape) != (9768,) or model.action_space.n != 256:
            raise ValueError("duel runner requires VT2 9768/256 checkpoints")
        model.policy.set_training_mode(False)

    scenes = batch(800, args.battles)
    for index, scene in enumerate(scenes):
        scene["seed"] = args.seed_start + index
    scene_file = run_dir / "scenarios.json"
    write_json(scene_file, scenes)
    torch.manual_seed(args.seed_start)

    metadata = {
        "attacker_path": str(attacker_path),
        "attacker_sha256": sha256(attacker_path),
        "defender_path": str(defender_path),
        "defender_sha256": sha256(defender_path),
    }
    rows = []
    with engine(scene_file, agent_side="both", reward_version="melee_v2") as arena:
        arena.strict_opponent = True
        arena.return_terminal_on_reset = True
        for index, scene in enumerate(scenes):
            metadata["match_id"] = f"match-{index + 1:04d}"
            row = play_battle(arena, attacker_model, defender_model, scene, metadata,
                              args.deterministic, args.max_steps)
            rows.append(row)
            with (run_dir / "episodes.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = make_summary(rows, args.deterministic, args.profile)
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
