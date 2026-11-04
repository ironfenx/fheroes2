"""Read-only phase trace for the stage-1 swordsman baseline.

The trace records what the frozen PPO policy actually does against Rule AI;
it neither optimizes the model nor treats any Rule-AI action as a label.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from analyze_contact_choices import phase_of
from candidate_policy import hex_distance
from train_curriculum import BattleBatchMaskablePPO, heuristic_action, sha256, write_json
from train_stage1 import validation_bank
from train_curriculum import engine
from vt2_observation import ACTION_OFFSET, action_masks, encode_observation


def family_probabilities(model, observation, mask):
    with torch.no_grad():
        distribution = model.policy.get_distribution(
            torch.as_tensor(observation).unsqueeze(0),
            action_masks=torch.as_tensor(mask).unsqueeze(0),
        ).distribution.probs[0].cpu().numpy()
    features = observation[ACTION_OFFSET:].reshape(256, 16)
    return {kind: float(distribution[features[:, column] > 0].sum())
            for column, kind in enumerate(("SKIP", "MOVE", "ATTACK"), 1)}


def action_choice_stats(state, probabilities, selected_index, heuristic_index):
    """Compact, read-only comparison of PPO's ranking with engine estimates."""
    features = state["action_features"]
    attack_indices = [i for i, action in enumerate(state["valid_actions"])
                      if action["type"] == "ATTACK"]
    if not attack_indices:
        return None
    quality = np.asarray([float(features[i].get("expected_damage", 0.0))
                          - float(features[i].get("expected_retaliation", 0.0))
                          for i in attack_indices])
    policy = np.asarray([float(probabilities[i]) for i in attack_indices])
    by_index = {index: pos for pos, index in enumerate(attack_indices)}
    def describe(index):
        feature = features[index]
        position = by_index.get(index)
        if position is None:
            return None
        return dict(index=index, probability=float(probabilities[index]),
                    policy_rank=1 + int(np.count_nonzero(policy > policy[position])),
                    quality_rank=1 + int(np.count_nonzero(quality > quality[position])),
                    expected_damage=float(feature.get("expected_damage", 0.0)),
                    expected_retaliation=float(feature.get("expected_retaliation", 0.0)),
                    expected_kills=float(feature.get("expected_kills", 0.0)))
    return dict(attack_candidates=len(attack_indices), selected=describe(selected_index),
                quality_best=describe(heuristic_index),
                policy_best=describe(attack_indices[int(policy.argmax())]))


def unit_by_uid(state, uid):
    return next(unit for unit in state["units"] if unit["uid"] == uid)


def action_distance_delta(state, action):
    if action["type"] != "MOVE":
        return None
    actor = unit_by_uid(state, state["current_unit_uid"])
    enemies = [unit for unit in state["units"]
               if unit["side"] != actor["side"] and unit["hp_total"] > 0]
    if len(enemies) != 1:
        return None
    before = hex_distance(actor["head_cell"], enemies[0]["head_cell"])
    after = hex_distance(action["target_cell"], enemies[0]["head_cell"])
    return after - before


def summarize(episodes, transitions):
    outcomes = {}
    for side in ("attacker", "defender"):
        for index, episode in enumerate(row for row in episodes if row["side"] == side):
            outcomes[side, index] = episode["outcome"]
    result = {}
    for outcome in ("all", "win", "loss"):
        selected = [row for row in episodes if outcome == "all" or row["outcome"] == outcome]
        if not selected:
            continue
        rows = [row for row in transitions if outcome == "all" or outcomes[row["side"], row["episode"]] == outcome]
        phases = {phase: [row for row in rows if row["phase"] == phase]
                  for phase in ("approach", "reachable_attack", "adjacent")}
        result[outcome] = {
            "episodes": len(selected),
            "win_rate": float(np.mean([row["outcome"] == "win" for row in selected])),
            "mean_steps": float(np.mean([row["steps"] for row in selected])),
            "first_non_approach": dict(Counter(row["first_non_approach"] for row in selected)),
            "first_attack_phase": dict(Counter(row["first_attack_phase"] for row in selected)),
            "phase_actions": {
                phase: dict(samples=len(values), actions=dict(Counter(row["action"] for row in values)),
                            mean_candidates=float(np.mean([row["candidates"] for row in values])) if values else 0.,
                            heuristic_match_rate=float(np.mean([row["heuristic_match"] for row in values])) if values else 0.,
                            mean_selected_quality_rank=float(np.mean([row["choice_stats"]["selected"]["quality_rank"]
                                                                       for row in values if row["choice_stats"]
                                                                       and row["choice_stats"]["selected"]])) if any(row["choice_stats"] and row["choice_stats"]["selected"] for row in values) else None,
                            mean_quality_best_policy_rank=float(np.mean([row["choice_stats"]["quality_best"]["policy_rank"]
                                                                          for row in values if row["choice_stats"]
                                                                          and row["choice_stats"]["quality_best"]])) if any(row["choice_stats"] and row["choice_stats"]["quality_best"] for row in values) else None,
                            mean_probability={kind: float(np.mean([row["probabilities"][kind] for row in values]))
                                              for kind in ("SKIP", "MOVE", "ATTACK")} if values else {})
                for phase, values in phases.items()
            },
            "approach_move_distance_delta": dict(Counter(
                str(row["move_distance_delta"]) for row in phases["approach"]
                if row["action"] == "MOVE" and row["move_distance_delta"] is not None)),
        }
    return result


def evaluate_side(model, scenes, side):
    episodes, transitions = [], []
    scene_file = Path(f"phase_trace_{side}_scenarios.json")
    write_json(scene_file, scenes)
    try:
        with engine(scene_file, side, diagnostics=True) as base:
            for episode_index, scene in enumerate(scenes):
                state, reset_info = base.reset()
                assert not reset_info["skipped_terminal_connections"]
                first_non_approach = first_attack_phase = None
                for step in range(2000):
                    observation = encode_observation(state)
                    phase, _ = phase_of(observation)
                    mask = action_masks(state)
                    probabilities = family_probabilities(model, observation, mask)
                    with torch.no_grad():
                        full_probabilities = model.policy.get_distribution(
                            torch.as_tensor(observation).unsqueeze(0),
                            action_masks=torch.as_tensor(mask).unsqueeze(0),
                        ).distribution.probs[0].cpu().numpy()
                    index = int(model.predict(observation, action_masks=mask, deterministic=True)[0])
                    assert mask[index] and index < len(state["valid_actions"])
                    action = state["valid_actions"][index]
                    heuristic_index = heuristic_action(state)
                    assert mask[heuristic_index]
                    if first_non_approach is None and phase != "approach":
                        first_non_approach = phase
                    if first_attack_phase is None and action["type"] == "ATTACK":
                        first_attack_phase = phase
                    distance_delta = action_distance_delta(state, action)
                    next_state, _, done, truncated, info = base.step(action)
                    assert not truncated and not info["protocol_error"]
                    assert not info.get("invalid_action", False)
                    assert info["last_action_feedback"].get("status") not in ("fallback", "rejected")
                    transitions.append(dict(episode=episode_index, side=side, phase=phase,
                                            action=action["type"], probabilities=probabilities,
                                            candidates=len(state["valid_actions"]),
                                            heuristic_match=index == heuristic_index,
                                            selected_action=action,
                                            heuristic_action=state["valid_actions"][heuristic_index],
                                            choice_stats=action_choice_stats(state, full_probabilities, index, heuristic_index),
                                            move_distance_delta=distance_delta))
                    state = next_state
                    if done:
                        assert state.get("termination_reason") == "army_defeated"
                        episodes.append(dict(seed=scene["seed"], side=side, steps=step + 1,
                                             outcome="win" if info["agent_won"] else "loss",
                                             winner=info["winner_side"],
                                             first_non_approach=first_non_approach or "never",
                                             first_attack_phase=first_attack_phase or "never"))
                        break
                else:
                    raise RuntimeError(f"Evaluation timeout on {side} seed {scene['seed']}")
    finally:
        scene_file.unlink(missing_ok=True)
    return episodes, transitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--episodes-per-side", type=int, default=64)
    args = parser.parse_args()
    if args.episodes_per_side < 1:
        raise ValueError("episodes-per-side must be positive")
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    source = Path("ppo_fheroes2_baseline_v002.zip").resolve()
    source_hash = sha256(source)
    torch.set_num_threads(1)
    model = BattleBatchMaskablePPO.load(source, device="cpu")
    before = {name: value.detach().clone() for name, value in model.policy.state_dict().items()}
    manifest = {"status": "running", "diagnostic_only": True, "source": str(source),
                "source_sha256": source_hash, "weights_updated": False, "sides": {}}
    write_json(directory / "manifest.json", manifest)
    all_episodes, all_transitions = [], []
    try:
        for side in ("attacker", "defender"):
            scenes = [scene for scene in validation_bank(side, args.episodes_per_side, seed_start=17300000)
                      if scene["group"] == "equal/swordsman"]
            episodes, transitions = evaluate_side(model, scenes, side)
            all_episodes.extend(episodes)
            all_transitions.extend(transitions)
            manifest["sides"][side] = {"episodes": len(episodes), "scene_seeds": [x["seed"] for x in scenes]}
            write_json(directory / f"{side}_episodes.json", episodes)
            write_json(directory / f"{side}_transitions.jsonl", transitions)
            write_json(directory / "manifest.json", manifest)
        summary = summarize(all_episodes, all_transitions)
        write_json(directory / "summary.json", summary)
        manifest.update(status="complete", summary=summary)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["source_unchanged"] = sha256(source) == source_hash
        manifest["weights_unchanged"] = all(torch.equal(value, model.policy.state_dict()[name])
                                              for name, value in before.items())
        write_json(directory / "manifest.json", manifest)
        assert manifest["source_unchanged"] and manifest["weights_unchanged"]


if __name__ == "__main__":
    main()
