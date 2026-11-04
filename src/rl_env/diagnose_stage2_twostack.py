"""Read-only two-stack baseline against the native Rule AI.

This is deliberately an evaluation tool: it loads the frozen v002 policy and
compares it with simple legal-action baselines on exactly the same scenes.  It
does not train, label actions, or modify any model file.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from train_curriculum import BattleBatchMaskablePPO, EXE, engine, heuristic_action, sha256, write_json
from vt2_observation import action_masks, encode_observation


def scene_bank(episodes):
    """Balanced, mirrored two-stack scenes accepted by the current C++ bridge."""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    families = (
        ("two_swordsmen", ((6, 16), (6, 24))),
        ("swordsmen_peasants", ((6, 20), (1, 80))),
    )
    scenes = []
    for family_index, (name, troops) in enumerate(families):
        for i in range(episodes):
            # A scenario seed changes combat randomness, not the observation
            # or action space. Each policy and side receives this same bank.
            scenes.append(dict(seed=17400000 + family_index * 10000 + i,
                               dummy=False,
                               attacker=[dict(monster=monster, count=count) for monster, count in troops],
                               defender=[dict(monster=monster, count=count) for monster, count in troops],
                               group=name))
    return scenes


def choose_action(model, state, policy, rng):
    mask = action_masks(state)
    if policy == "heuristic":
        index = heuristic_action(state)
    elif policy == "wait_attack":
        index = heuristic_action(state) if any(a["type"] == "ATTACK" for a in state["valid_actions"]) else 0
    elif policy == "random":
        index = int(rng.choice(np.flatnonzero(mask)))
    else:
        index = int(model.predict(encode_observation(state), action_masks=mask, deterministic=True)[0])
    assert mask[index] and index < len(state["valid_actions"])
    return index


def evaluate(model, scenes, directory, policy, side):
    name = f"{policy}_{side}"
    scene_file = directory / f"{name}_scenarios.json"
    write_json(scene_file, scenes)
    rows = []
    rng = np.random.default_rng(4242)
    with engine(scene_file, side, diagnostics=True) as base:
        for episode, scene in enumerate(scenes):
            state, reset_info = base.reset()
            assert not reset_info["skipped_terminal_connections"]
            initial_observation_sha256 = hashlib.sha256(encode_observation(state).tobytes()).hexdigest()
            reward, action_types, candidate_types, target_monsters, actors = 0.0, Counter(), Counter(), Counter(), Counter()
            for step in range(2000):
                index = choose_action(model, state, policy, rng)
                action = state["valid_actions"][index]
                current = next(unit for unit in state["units"] if unit["uid"] == state["current_unit_uid"])
                actors[str(current["monster_id"])] += 1
                action_types[action["type"]] += 1
                candidate_types.update(candidate["type"] for candidate in state["valid_actions"])
                if action["type"] == "ATTACK":
                    target = next(unit for unit in state["units"] if unit["uid"] == action["target_uid"])
                    target_monsters[str(target["monster_id"])] += 1
                state, step_reward, done, truncated, info = base.step(action)
                assert not truncated and not info["protocol_error"], info
                assert not info.get("invalid_action", False), info
                assert info["last_action_feedback"].get("status") not in ("fallback", "rejected"), info
                reward += float(step_reward)
                if done:
                    break
            else:
                raise RuntimeError(f"Evaluation timeout: {name} seed={scene['seed']}")
            assert state.get("termination_reason") == "army_defeated", state.get("termination_reason")
            rows.append(dict(group=scene["group"], seed=scene["seed"], agent_side=side, policy=policy,
                             win=bool(info["agent_won"]), winner=info["winner_side"], steps=step + 1,
                             turns=state["turn_number"], reward=reward, action_types=dict(action_types),
                             candidate_types=dict(candidate_types), target_monsters=dict(target_monsters),
                             actor_monsters=dict(actors), termination_reason=state["termination_reason"],
                             initial_observation_sha256=initial_observation_sha256))
            if (episode + 1) % 16 == 0:
                print(f"{name}: {episode + 1}/{len(scenes)}", flush=True)
    write_json(directory / f"{name}_episodes.json", rows)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["policy"], row["agent_side"], row["group"])].append(row)
    result = {}
    for (policy, side, group), values in groups.items():
        actions = Counter()
        candidates = Counter()
        targets = Counter()
        actors = Counter()
        for row in values:
            actions.update(row["action_types"])
            candidates.update(row["candidate_types"])
            targets.update(row["target_monsters"])
            actors.update(row["actor_monsters"])
        key = f"{policy}/{side}/{group}"
        result[key] = dict(battles=len(values), wins=sum(row["win"] for row in values),
                           win_rate=float(np.mean([row["win"] for row in values])),
                           mean_steps=float(np.mean([row["steps"] for row in values])),
                           mean_reward=float(np.mean([row["reward"] for row in values])),
                           action_types=dict(actions), candidate_types=dict(candidates),
                           target_monsters=dict(targets), actor_monsters=dict(actors),
                           terminal_reasons=dict(Counter(row["termination_reason"] for row in values)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--episodes-per-family", type=int, default=32)
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    source = Path("ppo_fheroes2_baseline_v002.zip").resolve()
    source_hash = sha256(source)
    torch.set_num_threads(1)
    model = BattleBatchMaskablePPO.load(source, device="cpu")
    before = {name: value.detach().clone() for name, value in model.policy.state_dict().items()}
    scenes = scene_bank(args.episodes_per_family)
    manifest = dict(status="running", diagnostic_only=True, source=str(source), source_sha256=source_hash,
                    executable_sha256=sha256(EXE), scene_count=len(scenes), weights_updated=False,
                    policies=["ppo_v002", "heuristic", "wait_attack"], sides=["attacker", "defender"])
    write_json(directory / "manifest.json", manifest)
    all_rows = []
    try:
        for policy in manifest["policies"]:
            for side in manifest["sides"]:
                all_rows.extend(evaluate(model, scenes, directory, policy, side))
        summary = summarize(all_rows)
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
    assert len(scene_bank(1)) == 2
    main()
